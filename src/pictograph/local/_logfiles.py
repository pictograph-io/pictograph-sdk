"""A run's log on disk, read as the engine wrote it (pictograph-local's README, "A run's log").

``<log dir>/<run>/`` holds one gzip segment per stream (``frames-000001.json.gz``, ``events-...``, ``stats-...``),
each batch ONE gzip member followed by a member of ``"\\n"``; ``batches.jsonl``, one line a batch -
``{"stream", "segment", "offset", "bytes", "seq", "records", "at"}``, its own member's offset and length; ``index.json``
(what the run wrote) and ``run.json`` (its summary, once it ended).

A batch is read by seeking to its member and inflating exactly it (zlib, wbits 31): a reader never scans a segment.
A segment the log budget pruned is gone with its batches; a batch whose bytes cannot be read whole, or whose
envelope the cloud log would refuse, is skipped and counted (``RunFolder.unreadable``), never fatal.

``batches.jsonl`` is read as it grows (:class:`BatchIndex`): each line once, from where the last read stopped, a chunk
at a time - a week's index is a hundred megabytes and more, and a running run's grows while it is read.

What a run folder keeps of its index is columns, a stream's apiece (:class:`StreamBatches`): 33 bytes a batch where a
:class:`BatchEntry` kept was 340 - a week at 30 frames a second (1.2 million batches) is 41 MB, not 417 - each batch
made an entry only when a reader reads it. A reader takes one stream's batches and bisects them by time, never touching
the others; :meth:`RunBatches.since` gives every stream's in the order they were written.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import heapq
import json
import re
import threading
import zlib
from array import array
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import attrgetter
from typing import TYPE_CHECKING, Any, Generic, TypeGuard, TypeVar, overload

from pictograph.local._rows import STREAMS, BatchRefusedError, parse_iso, rows_of_batch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, MutableSequence
    from pathlib import Path

#: Batches kept inflated in memory, per process (a page turn reads the batches the last page did).
CACHE_BATCHES = 32

#: How much of a batch index is read at a time: never the whole file at once.
INDEX_CHUNK = 1 << 16

#: A JSON number with an exponent of three digits or more could be past a float's range: such a batch is checked for
#: an infinity (the cloud log refuses a record that holds one) before it is read.
_HUGE_EXPONENT = re.compile(rb"[eE][+]?0*[1-9]\d{2,}")

#: Each stream's name as one object, whichever line named it (a run's index holds a million lines and more).
_STREAM = {s: s for s in STREAMS}

#: A batch's time is kept as its whole microseconds since this (one number, ordered as the times are).
_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
_MICROSECOND = _dt.timedelta(microseconds=1)
#: The time kept for a batch whose ``at`` is no time: below any a datetime can say.
_NO_TIME = -(1 << 63)
#: A column holds its numbers in four bytes each while they fit (then eight, then, past 64 bits, a list).
_FOUR_BYTES = 1 << 32
#: A minute in microseconds: a time in the engines' form is its minute's text, its seconds' and its milliseconds'.
_MINUTE = 60_000_000
_SECOND_TEXT = tuple(f"{s:02d}." for s in range(60))
_MILLI_TEXT = tuple(f"{m:03d}Z" for m in range(1000))

_V = TypeVar("_V")


@dataclass(frozen=True, slots=True)
class BatchEntry:
    """One line of ``batches.jsonl``: a batch's stream, segment, byte range, sequence, record count and when it was
    written. ``line`` is its place in the file (the order batches were written in); ``when`` is ``at`` read as a
    time, once, as the line was read."""

    stream: str
    segment: str
    offset: int
    bytes: int
    seq: int
    records: int
    at: str
    line: int
    when: _dt.datetime | None = field(default=None, compare=False, repr=False)

    @property
    def at_time(self) -> _dt.datetime | None:
        return self.when if self.when is not None else parse_iso(self.at)


def _count(n: Any) -> TypeGuard[int]:
    """Whether a line's number is one: a whole number, 0 or more."""
    return isinstance(n, int) and not isinstance(n, bool) and n >= 0


def _entry(raw: Any, line: int, names: dict[str, str] | None = None) -> BatchEntry | None:
    """A parsed line as a batch, or None when it is not one. ``names``: the segment names met so far, so each is one
    object however many batches name it."""
    if not isinstance(raw, dict):
        return None
    stream, segment, at = raw.get("stream"), raw.get("segment"), raw.get("at")
    if stream not in STREAMS or not isinstance(segment, str) or not isinstance(at, str):
        return None
    offset, size, seq = raw.get("offset"), raw.get("bytes"), raw.get("seq")
    records = raw.get("records")
    if not (_count(offset) and _count(size) and _count(seq) and _count(records)):
        return None
    if "/" in segment or "\\" in segment or segment.startswith("."):
        return None
    if names is not None:
        segment = names.setdefault(segment, segment)
    return BatchEntry(
        _STREAM[str(stream)],
        segment,
        int(offset),
        int(size),
        int(seq),
        int(records),
        at,
        line,
        parse_iso(at),
    )


def entry_of(raw: bytes, line: int = 0, names: dict[str, str] | None = None) -> BatchEntry | None:
    """One line of ``batches.jsonl`` as its batch; None for a blank line, one that is not JSON or not a batch."""
    if not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    return _entry(parsed, line, names)


def index_lines(path: Path, offset: int = 0) -> Iterator[tuple[bytes, int]]:
    """Each whole line of ``path`` from byte ``offset``, with the offset just past it - read a chunk at a time, so a
    long index is never in memory whole. A line still being written (no newline yet) is left for the next read."""
    try:
        fh = path.open("rb")
    except OSError:
        return
    with fh:
        fh.seek(offset)
        at, pending = offset, b""
        while True:
            try:
                chunk = fh.read(INDEX_CHUNK)
            except OSError:
                return
            if not chunk:
                return
            data, start = pending + chunk, 0
            while (end := data.find(b"\n", start)) >= 0:
                at += end - start + 1
                yield data[start:end], at
                start = end + 1
            pending = data[start:]


class SeqSet:
    """The sequence numbers met so far, as spans of consecutive numbers: a stream's batches are numbered 1, 2, 3 ...,
    so however long the run its numbers are one span (and each gap one more) - never one entry a batch."""

    __slots__ = ("_hi", "_lo")

    def __init__(self) -> None:
        self._lo: list[int] = []
        self._hi: list[int] = []

    def add(self, n: int) -> bool:
        """Whether ``n`` is new (it is counted met)."""
        lo, hi = self._lo, self._hi
        if hi and n == hi[-1] + 1:
            hi[-1] = n  # the next of the last span: the way a stream's numbers come
            return True
        i = bisect_right(lo, n) - 1
        if i >= 0 and n <= hi[i]:
            return False
        joins_left = i >= 0 and hi[i] == n - 1
        joins_right = i + 1 < len(lo) and lo[i + 1] == n + 1
        if joins_left and joins_right:
            hi[i] = hi[i + 1]
            del lo[i + 1], hi[i + 1]
        elif joins_left:
            hi[i] = n
        elif joins_right:
            lo[i + 1] = n
        else:
            lo.insert(i + 1, n)
            hi.insert(i + 1, n)
        return True

    def spans(self) -> list[list[int]]:
        """Each span met, ``[first, last]``, in order."""
        return [[a, b] for a, b in zip(self._lo, self._hi, strict=True)]

    @classmethod
    def of(cls, spans: Any) -> SeqSet | None:
        """The set :meth:`spans` described; None when ``spans`` is not such a list (in order, apart, whole numbers)."""
        if not isinstance(spans, list):
            return None
        out = cls()
        last: int | None = None
        for span in spans:
            if not (isinstance(span, list) and len(span) == 2):
                return None
            a, b = span
            if not all(isinstance(x, int) and not isinstance(x, bool) for x in (a, b)):
                return None
            if a > b or (last is not None and a <= last + 1):
                return None
            out._lo.append(a)
            out._hi.append(b)
            last = b
        return out


class BatchIndex:
    """A run's ``batches.jsonl`` read as it grows: each whole line once, the first line of each (stream, seq) taken -
    counted and handed on - and nothing kept but the counts: batches and records by stream, their bytes, the segments
    named and the newest batch's time. A running run's next read starts where this one stopped."""

    def __init__(self, path: Path) -> None:
        self.path = path
        #: Bytes of whole lines read so far.
        self.offset = 0
        #: Batches taken so far (each line's ``line``: its place among them).
        self.taken = 0
        self.batches: dict[str, int] = {}
        self.records: dict[str, int] = {}
        self.bytes = 0
        self.segments: list[str] = []
        self.last: _dt.datetime | None = None
        self._seqs = {s: SeqSet() for s in STREAMS}
        self._names: dict[str, str] = {}
        self._segments: set[str] = set()
        self._lock = threading.Lock()

    def read(self, take: Callable[[BatchEntry], None] | None = None) -> int:
        """The lines written since the last read: each batch counted and handed to ``take``; how many there were."""
        with self._lock:
            n = 0
            for raw, end in index_lines(self.path, self.offset):
                self.offset = end
                entry = entry_of(raw, self.taken, self._names)
                if entry is None or not self._seqs[entry.stream].add(entry.seq):
                    continue
                self.taken += 1
                self.batches[entry.stream] = self.batches.get(entry.stream, 0) + 1
                self.records[entry.stream] = self.records.get(entry.stream, 0) + entry.records
                self.bytes += entry.bytes
                if entry.segment not in self._segments:
                    self._segments.add(entry.segment)
                    self.segments.append(entry.segment)
                when = entry.when
                if when is not None and (self.last is None or when > self.last):
                    self.last = when
                if take is not None:
                    take(entry)
                n += 1
            return n

    def account(self) -> dict[str, Any]:
        """What the run has logged so far: ``{batches, records}`` by stream, ``bytes`` and ``segments``."""
        with self._lock:
            return {
                "batches": dict(self.batches),
                "records": dict(self.records),
                "bytes": self.bytes,
                "segments": list(self.segments),
            }


class LruCache(Generic[_V]):
    """At most ``limit`` values by key, the least recently asked for let go first."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._lock = threading.Lock()
        self._items: OrderedDict[str, _V] = OrderedDict()

    def get(self, key: str, make: Callable[[], _V]) -> _V:
        """The value kept for ``key``, else ``make()``'s, kept."""
        with self._lock:
            found = self._items.get(key)
            if found is None:
                found = make()
                self._items[key] = found
            self._items.move_to_end(key)
            while len(self._items) > self.limit:
                self._items.popitem(last=False)
            return found

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._items

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


class _Inflated:
    """The process's cache of inflated batches, keyed by (segment path, offset, size)."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.lock = threading.Lock()
        self.items: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()

    def get(self, key: tuple[str, int, int]) -> bytes | None:
        with self.lock:
            found = self.items.get(key)
            if found is not None:
                self.items.move_to_end(key)
            return found

    def put(self, key: tuple[str, int, int], value: bytes) -> None:
        with self.lock:
            self.items[key] = value
            self.items.move_to_end(key)
            while len(self.items) > self.limit:
                self.items.popitem(last=False)


_CACHE = _Inflated(CACHE_BATCHES)


def inflate_member(raw: bytes) -> bytes | None:
    """One gzip member's bytes, inflated; None when it is not one whole member."""
    d = zlib.decompressobj(31)
    try:
        out = d.decompress(raw) + d.flush()
    except zlib.error:
        return None
    if not d.eof or d.unused_data:
        return None
    return out


def _no_constants(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def parse_envelope(text: bytes) -> dict[str, Any] | None:
    """A batch's envelope as the cloud log reads it: JSON without NaN or Infinity, and no number past a float's
    range; None when the log would refuse it."""
    try:
        envelope = json.loads(text, parse_constant=_no_constants)
    except ValueError:
        return None
    if _HUGE_EXPONENT.search(text):
        try:
            json.dumps(envelope, allow_nan=False)
        except ValueError:
            return None
    return envelope if isinstance(envelope, dict) else None


# ------------------------------------------------------------------------------------------------------- the columns


def _micros(t: _dt.datetime) -> int:
    """An aware time as its whole microseconds since 1970: ordered exactly as the times are."""
    return (t - _EPOCH) // _MICROSECOND


def _engine_at(us: int) -> str:
    """A time (whole microseconds since 1970) as the engines write a batch's ``at``: ISO 8601, UTC, to the
    millisecond (``2026-11-29T16:00:01.500Z``)."""
    return (_EPOCH + _dt.timedelta(microseconds=us)).isoformat(timespec="milliseconds")[:-6] + "Z"


def _wider(column: MutableSequence[int]) -> MutableSequence[int]:
    """A column's numbers in the next wider form: four bytes each to eight, eight to a list."""
    if isinstance(column, array) and column.typecode == "I":
        return array("Q", column)
    return list(column)


def _push(column: MutableSequence[int], n: int) -> MutableSequence[int]:
    """``column`` with ``n`` after its numbers: widened first, as often as ``n`` needs."""
    while True:
        try:
            column.append(n)
        except OverflowError:
            column = _wider(column)
        else:
            return column


class _Columns:
    """One stream's batches as the index named them, a column each: their offsets, sizes, sequence numbers, record
    counts and places in the index in four bytes each (a number that needs more widens its column), each one's
    segment as its place in the stream's list of segment names, and its time in whole microseconds. Its ``at`` is
    said again from that time when it is the engines' own form; any other text is kept as it was written, in one
    buffer. Only ever appended to, under the run folder's lock: a batch below a reader's snapshot never changes."""

    __slots__ = (
        "_minute",
        "_segment_of",
        "count",
        "line",
        "names",
        "offset",
        "records",
        "segment",
        "seq",
        "size",
        "stream",
        "text_at",
        "text_end",
        "texts",
        "time",
        "untimed",
    )

    def __init__(self, stream: str) -> None:
        self.stream = stream
        #: The batches taken: every column holds this many (the last column written is the time).
        self.count = 0
        self.names: list[str] = []
        self._segment_of: dict[str, int] = {}
        self.offset: MutableSequence[int] = array("I")
        self.size: MutableSequence[int] = array("I")
        self.seq: MutableSequence[int] = array("I")
        self.records: MutableSequence[int] = array("I")
        self.line: MutableSequence[int] = array("I")
        self.segment: MutableSequence[int] = array("I")
        self.time = array("q")
        #: The batches whose ``at`` is no time, in order.
        self.untimed = array("q")
        #: The ``at`` texts the engines' own form of their time would not say again (UTF-8, one after another), the
        #: batches they are of (in order) and where each ends.
        self.texts = bytearray()
        self.text_at = array("q")
        self.text_end = array("q")
        #: The last minute an ``at`` was made in, and its text (``2026-11-29T16:00:``): one tuple, replaced whole.
        self._minute = (0, _engine_at(0)[:17])

    def _minute_text(self, minute: int) -> str:
        """A minute's text in the engines' form (``2026-11-29T16:00:``), kept for the next time in it. The minute and
        its text are one tuple, replaced whole: a reader on another thread never pairs a minute with another's text."""
        kept = self._minute
        if kept[0] != minute:
            kept = self._minute = (minute, _engine_at(minute * _MINUTE)[:17])
        return kept[1]

    def _at_text(self, us: int) -> str:
        """:func:`_engine_at` of a time of whole milliseconds: its minute's text, then its seconds' and its
        milliseconds' (each made once) - a fifth of the time it takes to write the time out."""
        minute, rest = divmod(us, _MINUTE)
        return (
            self._minute_text(minute)
            + _SECOND_TEXT[rest // 1_000_000]
            + _MILLI_TEXT[rest // 1000 % 1000]
        )

    def add(self, entry: BatchEntry) -> None:
        """The batch a line named, taken."""
        i = self.count
        segment = self._segment_of.get(entry.segment)
        if segment is None:
            segment = self._segment_of[entry.segment] = len(self.names)
            self.names.append(entry.segment)
        if (
            entry.offset < _FOUR_BYTES
            and entry.bytes < _FOUR_BYTES
            and entry.seq < _FOUR_BYTES
            and entry.records < _FOUR_BYTES
            and entry.line < _FOUR_BYTES
            and segment < _FOUR_BYTES
        ):
            self.offset.append(entry.offset)
            self.size.append(entry.bytes)
            self.seq.append(entry.seq)
            self.records.append(entry.records)
            self.line.append(entry.line)
            self.segment.append(segment)
        else:
            self.offset = _push(self.offset, entry.offset)
            self.size = _push(self.size, entry.bytes)
            self.seq = _push(self.seq, entry.seq)
            self.records = _push(self.records, entry.records)
            self.line = _push(self.line, entry.line)
            self.segment = _push(self.segment, segment)
        when = entry.when
        if when is None:
            us = _NO_TIME
            self.untimed.append(i)
        else:
            us = (when - _EPOCH) // _MICROSECOND
        if us == _NO_TIME or us % 1000 or self._at_text(us) != entry.at:
            self.texts += entry.at.encode("utf-8", "surrogatepass")
            self.text_at.append(i)
            self.text_end.append(len(self.texts))
        self.time.append(us)
        self.count = i + 1

    def at(self, i: int, us: int) -> str:
        """Batch ``i``'s ``at`` (its time ``us``), as its line wrote it."""
        text_at = self.text_at
        if text_at:  # an engine's own lines keep none
            k = bisect_left(text_at, i)
            if k < len(text_at) and text_at[k] == i:
                start = self.text_end[k - 1] if k else 0
                return self.texts[start : self.text_end[k]].decode("utf-8", "surrogatepass")
        return self._at_text(us)

    def entry(self, i: int) -> BatchEntry:
        """Batch ``i`` as its line named it."""
        us = self.time[i]
        return BatchEntry(
            self.stream,
            self.names[self.segment[i]],
            self.offset[i],
            self.size[i],
            self.seq[i],
            self.records[i],
            self.at(i, us),
            self.line[i],
            None if us == _NO_TIME else _EPOCH + _dt.timedelta(microseconds=us),
        )


class StreamBatches(Sequence[BatchEntry]):
    """One stream's batches, from its ``lo``-th to before its ``hi``-th - as its index stood when they were taken, in
    the order they were written - each made a :class:`BatchEntry` only when it is read. A slice is batches of its
    own; nothing is copied."""

    __slots__ = ("_columns", "hi", "lo")

    def __init__(self, columns: _Columns, lo: int, hi: int) -> None:
        self._columns = columns
        self.lo = lo
        self.hi = hi

    def __repr__(self) -> str:
        return f"StreamBatches({self._columns.stream!r}, {self.lo}, {self.hi})"

    def __len__(self) -> int:
        return self.hi - self.lo

    @overload
    def __getitem__(self, i: int) -> BatchEntry: ...

    @overload
    def __getitem__(self, i: slice) -> StreamBatches: ...

    def __getitem__(self, i: int | slice) -> BatchEntry | StreamBatches:
        if isinstance(i, slice):
            start, stop, step = i.indices(len(self))
            if step != 1:
                raise ValueError("A stream's batches are sliced in the order they were written.")
            return StreamBatches(self._columns, self.lo + start, self.lo + max(start, stop))
        n = len(self)
        if not -n <= i < n:
            raise IndexError("No such batch.")
        return self._columns.entry(self.lo + (i + n if i < 0 else i))

    def __iter__(self) -> Iterator[BatchEntry]:
        entry = self._columns.entry
        for i in range(self.lo, self.hi):
            yield entry(i)

    def __reversed__(self) -> Iterator[BatchEntry]:
        entry = self._columns.entry
        for i in range(self.hi - 1, self.lo - 1, -1):
            yield entry(i)

    @property
    def timed(self) -> bool:
        """Whether every batch here has a time (its ``at`` one): only such batches are bisected by it."""
        untimed = self._columns.untimed
        k = bisect_left(untimed, self.lo)
        return k == len(untimed) or untimed[k] >= self.hi

    def bisect_left(self, t: _dt.datetime) -> int:
        """Where ``t`` goes among these batches' times, before any equal to it - :func:`bisect.bisect_left` on the
        times in the order they were written, as a list of them would answer."""
        return bisect_left(self._columns.time, _micros(t), self.lo, self.hi) - self.lo

    def bisect_right(self, t: _dt.datetime) -> int:
        """Where ``t`` goes among these batches' times, after any equal to it (:func:`bisect.bisect_right`)."""
        return bisect_right(self._columns.time, _micros(t), self.lo, self.hi) - self.lo

    def since(self, start: int) -> StreamBatches:
        """These batches from the first that is the run's ``start``-th or later (its place in the index)."""
        return self[bisect_left(self._columns.line, start, self.lo, self.hi) - self.lo :]

    def numbered(self, seq: int) -> Iterator[BatchEntry]:
        """The batches here numbered ``seq`` (each stream numbers its own, so one at most), found without making an
        entry of any other."""
        columns, start = self._columns, self.lo
        while True:
            try:
                i = columns.seq.index(seq, start, self.hi)
            except ValueError:
                return
            yield columns.entry(i)
            start = i + 1


class RunBatches:
    """A run's batches as one read of its index found them: each stream's (:meth:`stream`), and all of them in the
    order they were written (:meth:`since`)."""

    __slots__ = ("_streams",)

    def __init__(self, streams: dict[str, StreamBatches]) -> None:
        self._streams = streams

    def __len__(self) -> int:
        return sum(len(s) for s in self._streams.values())

    def stream(self, name: str) -> StreamBatches:
        """One stream's batches (``frames``, ``events`` or ``stats``)."""
        return self._streams[name]

    def since(self, start: int = 0) -> Iterator[BatchEntry]:
        """Every batch from the ``start``-th (counted from the end when below 0, as a slice is), in the order they
        were written: each stream's, merged by their places in the index."""
        if start < 0:
            start = max(0, len(self) + start)
        return heapq.merge(*(b.since(start) for b in self._streams.values()), key=_LINE)


_LINE = attrgetter("line")


class RunFolder:
    """One run's log folder (``<log dir>/<run>/``)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.unreadable = 0
        self._lock = threading.Lock()
        self._columns = {s: _Columns(s) for s in STREAMS}
        self._index = BatchIndex(path / "batches.jsonl")
        self._paths: dict[str, Path] = {}

    @property
    def id(self) -> str:
        return self.path.name

    def __repr__(self) -> str:
        return f"RunFolder({str(self.path)!r})"

    # ------------------------------------------------------------------------------------------- what it holds

    def summary(self) -> dict[str, Any] | None:
        """``run.json``: the run's summary, written as it ended (None while it runs, or for a run that never ended)."""
        return _read_json(self.path / "run.json")

    def index(self) -> dict[str, Any] | None:
        """``index.json``: what the run wrote (batches, records and bytes by stream, its segments, any pruned)."""
        return _read_json(self.path / "index.json")

    @property
    def ended(self) -> bool:
        return (self.path / "run.json").is_file()

    def snapshot(self) -> RunBatches:
        """Every batch written so far, by stream - one per (stream, seq): the first, when the index names one twice.
        Each new line of ``batches.jsonl`` is read and kept as columns; a line still being written is read the next
        time, and a line is read once, however many times this is asked. What it answers stays as it is while the
        run writes on (a snapshot); nothing is copied."""
        with self._lock:
            self._index.read(self._take)
            return RunBatches({s: StreamBatches(c, 0, c.count) for s, c in self._columns.items()})

    def _take(self, entry: BatchEntry) -> None:
        self._columns[entry.stream].add(entry)

    def batches(self, start: int = 0) -> list[BatchEntry]:
        """Every batch written so far (from the ``start``-th), in the order it was written, each made a
        :class:`BatchEntry` - as many as the run wrote: a reader of a long run takes :meth:`snapshot`'s instead."""
        return list(self.snapshot().since(start))

    def _segment(self, name: str) -> Path:
        """A segment's path, made once: a path made again for each batch read, and its text again as it is opened,
        took longer than making the batch's entry (a run's batches are read by the million)."""
        path = self._paths.get(name)
        if path is None:
            path = self._paths[name] = self.path / name
        return path

    def segment_exists(self, entry: BatchEntry) -> bool:
        return self._segment(entry.segment).is_file()

    def envelope(self, entry: BatchEntry, *, cache: bool = True) -> dict[str, Any] | None:
        """The batch's envelope, read by seeking to its own gzip member; None when its segment is gone (pruned) or
        its bytes cannot be read whole, or when the cloud log would refuse it. ``cache=False``: a reader that passes
        over every batch once (a run's analytics, its summary) leaves the page readers' batches in the cache."""
        path = self._segment(entry.segment)
        if not path.is_file():
            return None  # pruned: its batches went with it
        key = (str(path), entry.offset, entry.bytes)
        text = _CACHE.get(key) if cache else None
        if text is None:
            try:
                with path.open("rb") as fh:
                    fh.seek(entry.offset)
                    raw = fh.read(entry.bytes)
            except OSError:
                return None
            if len(raw) != entry.bytes:
                return None
            text = inflate_member(raw)
            if text is None:
                return None
            if cache:
                _CACHE.put(key, text)
        return parse_envelope(text)

    def rows(self, entry: BatchEntry, *, cache: bool = True) -> list[dict[str, Any]]:
        """The rows the cloud log stores for the batch (:func:`pictograph.local._rows.rows_of_batch`), its ``at``
        their arrival; none for a batch that cannot be read or would be refused."""
        envelope = self.envelope(entry, cache=cache)
        if envelope is None:
            self.unreadable += 1
            return []
        try:
            return rows_of_batch(envelope, entry.at)
        except BatchRefusedError:
            self.unreadable += 1
            return []

    def iter_rows(self, entries: Iterable[BatchEntry] | None = None) -> Iterator[dict[str, Any]]:
        """Every row of the run (or of ``entries``), batch by batch in the order they were written."""
        for entry in self.snapshot().since() if entries is None else entries:
            yield from self.rows(entry)


#: How much of a batch index's end :func:`recent` reads: over a minute of any run's batches (a line is some 150 bytes).
TAIL_BYTES = 64 * 1024


def recent(index: Path, window_s: float = 10.0) -> tuple[float | None, _dt.datetime | None]:
    """How a run is doing now, from the end of its ``batches.jsonl`` alone (a week's is 40 MB): its frames a second over
    the last ``window_s`` it wrote (None until two batches of frames are in it), and when its newest batch was written."""
    try:
        start = max(0, index.stat().st_size - TAIL_BYTES)
    except OSError:
        return None, None
    lines = index_lines(index, start)
    if start:
        next(lines, None)  # cut in its middle
    found = [e for raw, _end in lines if (e := entry_of(raw)) is not None]
    times = [e.when for e in found if e.when is not None]
    frames = [(e.when, e.records) for e in found if e.stream == "frames" and e.when is not None]
    if not frames:
        return None, max(times, default=None)
    last = frames[-1][0]
    near = [(when, n) for when, n in frames if (last - when).total_seconds() <= window_s]
    span = (last - near[0][0]).total_seconds()
    # a batch's frames came before it was written: the first one's are the time before the window's
    return (sum(n for _when, n in near[1:]) / span if span > 0 else None), max(times)


def _read_json(path: Path) -> dict[str, Any] | None:
    with contextlib.suppress(OSError, ValueError):
        found = json.loads(path.read_text(encoding="utf-8"))
        return found if isinstance(found, dict) else None
    return None


def began(folder: RunFolder) -> float:
    """When a run began: its summary's ``started_at`` once it ended, else when its folder was made (a run writing
    now began after every run that ended before it)."""
    summary = folder.summary() or {}
    started = summary.get("started_at")
    if isinstance(started, str):
        t = parse_iso(started)
        if t is not None:
            return t.timestamp()
    try:
        st = folder.path.stat()
    except OSError:
        return 0.0
    return float(getattr(st, "st_birthtime", st.st_ctime))


def run_folders(logs_dir: Path, *, newest_first: bool = True) -> list[RunFolder]:
    """Every run's folder under a bundle's log directory, newest first (by when it began). ``newest_first=False``: in no
    order, and no run's summary read for one."""
    if not logs_dir.is_dir():
        return []
    found: list[RunFolder] = []
    for child in logs_dir.iterdir():
        if not child.is_dir() or child.name.startswith("."):
            continue
        if not (child / "batches.jsonl").exists() and not (child / "run.json").exists():
            continue
        found.append(RunFolder(child))
    if newest_first:
        found.sort(key=lambda f: (began(f), f.id), reverse=True)
    return found


__all__ = [
    "BatchEntry",
    "BatchIndex",
    "LruCache",
    "RunBatches",
    "RunFolder",
    "SeqSet",
    "StreamBatches",
    "began",
    "entry_of",
    "index_lines",
    "inflate_member",
    "parse_envelope",
    "recent",
    "run_folders",
]
