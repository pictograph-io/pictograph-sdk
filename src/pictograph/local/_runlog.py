"""A local run's log as the app's Run log reads it: one stream a page (``RunLogPage``) and its summary
(``RunLogSummary``) - what the cloud's run and deployment log routes answer, so the app's Run log components read a
local run through the CLI's hub unchanged.

A port of core's ``utils/prt_log.py`` (and the routes' ``named_events_page``): a record is its row's columns - a
frame's or an event's summary columns, its rule values, and with ``full`` its whole Pictograph record or message -
keyset-paged on (ts, engine_run, seq, record_index) in either order, filtered as the cloud's SQL filters (a class, a
track, a Condition branch, the best confidence, a source, an event's type or trigger, one record by its identity).
``tests/unit/local/test_log_golden.py`` holds its pages to what core's own ``read_page`` makes of the ingest's rows.

The summary counts the rows the way the cloud's SQL counts them, and is kept as it is read (:class:`SummaryState`): a
running run's next summary reads only the batches written since, and nothing is kept a frame - its latency median and
90th percentile come from the fixed histogram both engines keep (:class:`LatencyHistogram`), within half a percent of
the nearest-rank value, where BigQuery's are approximate too (``APPROX_QUANTILES``).
"""

from __future__ import annotations

import base64
import binascii
import datetime as _dt
import heapq
import json
import math
import threading
import unicodedata
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any

from pictograph.local._errors import LocalInputError
from pictograph.local._isotime import fromisoformat
from pictograph.local._names import LogNames
from pictograph.local._records import as_time

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from pictograph.local._logfiles import RunFolder, StreamBatches

STREAMS = ("frames", "events", "stats")
ORDERS = ("asc", "desc")
MAX_PAGE = 200
DEFAULT_PAGE = 50

#: What a page's record carries, per stream (a row's column = the record's key); the heavy JSON - a frame's whole
#: Pictograph record, an event's whole message - only when asked (``full``).
_SUMMARY = {
    "frames": (
        "source",
        "frame",
        "pts",
        "image",
        "image_id",
        "image_index",
        "image_width",
        "image_height",
        "annotation_count",
        "classes",
        "track_ids",
        "min_confidence",
        "max_confidence",
        "latency_total_ms",
        "latency_engine_ms",
        "latency_inference_ms",
        "model_name",
        "model_task",
        "clock_suspect",
        "condition",
        "texts",
    ),
    "events": (
        "type",
        "source",
        "frame",
        "pts",
        "image",
        "image_id",
        "event_id",
        "trigger",
        "sequence",
        "annotation_count",
        "classes",
        "track_ids",
        "capture_kind",
        "capture_ok",
        "capture_detail",
        "capture_name",
        "capture_uri",
        "capture_bytes",
        "clock_suspect",
        "condition",
        "texts",
    ),
    "stats": ("type", "clock_suspect"),
}
_SUMMARY_JSON: dict[str, tuple[str, ...]] = {
    "frames": ("conditions", "calculated"),
    "events": ("rule_values", "conditions", "calculated"),
    "stats": ("sources",),
}
_REPEATED = {"classes", "track_ids", "texts"}
_FULL_JSON = {
    "frames": ("pictograph", "tag_confidences", "measures", "extra"),
    "events": ("message",),
    "stats": ("message",),
}
#: The streams whose records carry a Workflow Condition's branch: a frame and its events.
BRANCHED = ("frames", "events")

#: The batch streams whose records a table holds: the events table also takes PRT's messages the log has no table for
#: (a TensorRT plan's ``build``, on the stats stream).
_FEEDS = {"frames": ("frames",), "events": ("events", "stats"), "stats": ("stats",)}

#: Each batch is written after its records were made: its ``at`` bounds its records' times from above (to the
#: millisecond, give or take this).
_BATCH_SLACK = _dt.timedelta(seconds=2)
#: And its records were made after the batch before it was sealed - which may be written a while after it was sealed
#: (a busy disk): its predecessor's ``at`` bounds its records' times from below, give or take this.
_SEAL_SLACK = _dt.timedelta(seconds=30)


@dataclass
class Filters:
    """What a page may narrow to (each optional): a class or a track on the frame, its best confidence, the branch a
    Condition routed it down, one case of one of a graph's Conditions, a text read on it, its source, an event's type or
    trigger, one record by its identity - and, as a local page also takes them, every Nth frame and a window of time."""

    class_name: str | None = None
    track_id: str | None = None
    branch: bool | None = None
    case: tuple[str, int] | None = None  # a Condition by its name, and the case its messages count
    text: str | None = None  # held by a text read on the frame, its letters and digits compared
    min_confidence: float | None = None
    source: str | None = None
    event_type: str | None = None
    trigger: str | None = None
    identity: tuple[str, int, int] | None = None  # (engine_run, seq, record_index)
    every: int | None = None
    since: _dt.datetime | None = None
    until: _dt.datetime | None = None

    def keeps(self, stream: str, row: Mapping[str, Any]) -> bool:
        """Whether a row of ``stream``'s table passes the filters (the cloud SQL's WHERE, clause for clause)."""
        if stream == "events" and str(row.get("type") or "") == "status":
            return False  # an edge stream's state is the Live log's record, never an engine's
        if self.source is not None:
            if stream == "stats":
                sources = row.get("sources") or []
                if not any(
                    isinstance(s, dict) and _json_value(s.get("id")) == self.source for s in sources
                ):
                    return False
            elif row.get("source") != self.source:
                return False
        if stream in ("frames", "events"):
            if self.class_name is not None and self.class_name not in (row.get("classes") or []):
                return False
            if self.track_id is not None and str(self.track_id) not in (row.get("track_ids") or []):
                return False
            if self.branch is not None and row.get("condition") is not bool(self.branch):
                return False
            if (
                self.case is not None
                and (row.get("conditions") or {}).get(self.case[0]) != self.case[1]
            ):
                return False
            if self.text is not None:
                asked = plain_text(self.text)
                if not any(asked in plain_text(t) for t in row.get("texts") or []):
                    return False
        if stream == "frames" and self.min_confidence is not None:
            best = row.get("max_confidence")
            if best is None or not best >= float(self.min_confidence):
                return False
        if stream == "events":
            if self.event_type is not None and row.get("type") != self.event_type:
                return False
            if self.trigger is not None and row.get("trigger") != self.trigger:
                return False
        if self.identity is not None:
            run, seq, index = self.identity
            if (
                str(row.get("run_id")) != str(run)
                or row.get("seq") != int(seq)
                or row.get("record_index") != int(index)
            ):
                return False
        if stream == "frames" and self.every is not None:
            frame = row.get("frame")
            if (frame if isinstance(frame, int) else 0) % self.every != 0:
                return False
        if self.since is not None or self.until is not None:
            t = as_time(row.get("ts"))
            if t is None:
                return False
            if self.since is not None and t < self.since:
                return False
            if self.until is not None and t > self.until:
                return False
        return True


def plain_text(text: str) -> str:
    """A text as a search compares it: letters and digits alone, upper case, so ``ka51`` finds ``KA 51-MH``. Marks alone
    find every text."""
    upper = unicodedata.normalize("NFKC", text).upper()
    return "".join(c for c in upper if unicodedata.category(c)[0] in "LN")


def _json_value(v: Any) -> str | None:
    if v is None or isinstance(v, dict | list):
        return None
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return v
    return json.dumps(v)


def filters_for(
    *,
    class_name: str | None = None,
    track_id: str | None = None,
    branch: bool | None = None,
    text: str | None = None,
    min_confidence: float | None = None,
    source: str | None = None,
    event_type: str | None = None,
    trigger: str | None = None,
    engine_run: str | None = None,
    seq: int | None = None,
    record_index: int | None = None,
    every: int | None = None,
    since: _dt.datetime | None = None,
    until: _dt.datetime | None = None,
) -> Filters:
    """A page's filters from its query; one record is named by all three of engine_run, seq and record_index, or by
    none."""
    named = [v is not None for v in (engine_run, seq, record_index)]
    if any(named) and not all(named):
        raise LocalInputError(
            "engine_run, seq and record_index name one record together", code="invalid_identity"
        )
    identity = (str(engine_run), int(seq), int(record_index)) if all(named) else None  # type: ignore[arg-type]
    return Filters(
        class_name=class_name,
        track_id=track_id,
        branch=branch,
        text=text,
        min_confidence=min_confidence,
        source=source,
        event_type=event_type,
        trigger=trigger,
        identity=identity,
        every=every,
        since=since,
        until=until,
    )


def _ts(v: Any) -> str | None:
    """A time as RFC 3339 UTC (microseconds, Z)."""
    t = as_time(v)
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ") if t is not None else None


def encode_cursor(row: Mapping[str, Any], order: str) -> str:
    key = [_ts(row["ts"]), str(row["run_id"]), int(row["seq"]), int(row["record_index"]), order]
    return (
        base64.urlsafe_b64encode(json.dumps(key, separators=(",", ":")).encode())
        .decode()
        .rstrip("=")
    )


def decode_cursor(cursor: str, order: str) -> tuple[str, str, int, int]:
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        ts, run, seq, idx, made_for = json.loads(raw)
        fromisoformat(str(ts))
    except (ValueError, TypeError, binascii.Error) as e:
        raise LocalInputError("this cursor was not made by this log", code="invalid_cursor") from e
    if made_for != order:
        raise LocalInputError(
            f"this cursor pages the log {made_for}, not {order}", code="invalid_cursor"
        )
    return str(ts), str(run), int(seq), int(idx)


def _record(stream: str, row: Mapping[str, Any], full: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ts": _ts(row.get("ts")),
        "engine_run": row.get("run_id"),
        "seq": row.get("seq"),
        "record_index": row.get("record_index"),
    }
    for c in _SUMMARY[stream]:
        v = row.get(c)
        out[c] = list(v or ()) if c in _REPEATED else v
    for c in (*_SUMMARY_JSON[stream], *(_FULL_JSON[stream] if full else ())):
        v = row.get(c)
        out[c] = json.loads(v) if isinstance(v, str) else v
    return out


def _key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """A row's place in a page: (ts, engine_run, seq, record_index)."""
    return (
        as_time(row.get("ts")) or _dt.datetime.min.replace(tzinfo=_dt.timezone.utc),
        str(row.get("run_id") or ""),
        int(row.get("seq") or 0),
        int(row.get("record_index") or 0),
    )


def _feeding(folder: RunFolder, stream: str) -> dict[str, StreamBatches]:
    """The batch streams ``stream``'s table is fed by, each one's batches alone (as one read of the index found
    them)."""
    batches = folder.snapshot()
    return {s: batches.stream(s) for s in _FEEDS[stream]}


def _window(batches: StreamBatches, order: str, bound: _dt.datetime | None) -> StreamBatches:
    """A batch stream's batches that may hold a row on the page's side of ``bound`` (the cursor's or the window's
    time): oldest first from the first whose ``at`` reaches it, or (``desc``) up to the first whose predecessor's
    does. Found by bisecting their times; a stream with a batch whose time is none is read whole."""
    if bound is None or not batches or not batches.timed:
        return batches
    if order == "asc":
        return batches[batches.bisect_left(bound - _BATCH_SLACK) :]
    return batches[: batches.bisect_right(bound + _SEAL_SLACK) + 1]


def _rows(
    folder: RunFolder, stream: str, order: str, bound: _dt.datetime | None
) -> Iterator[dict[str, Any]]:
    """The rows of ``stream``'s table in the page order, read from the batches that may hold them."""
    reverse = order == "desc"

    def batch_rows(batches: StreamBatches) -> Iterator[dict[str, Any]]:
        for entry in reversed(batches) if reverse else batches:
            rows = [r for r in folder.rows(entry) if r.get("table") == stream]
            rows.sort(key=_key, reverse=reverse)
            yield from rows

    parts = [batch_rows(_window(es, order, bound)) for es in _feeding(folder, stream).values()]
    yield from heapq.merge(*parts, key=_key, reverse=reverse)


def _identity_rows(
    folder: RunFolder, stream: str, identity: tuple[str, int, int]
) -> list[dict[str, Any]]:
    """The one record an identity names: only its batch is read (found by its number, no other made an entry)."""
    run, seq, index = identity
    out = []
    for batches in _feeding(folder, stream).values():
        for entry in batches.numbered(int(seq)):
            for row in folder.rows(entry):
                if (
                    row.get("table") == stream
                    and str(row.get("run_id")) == str(run)
                    and row.get("record_index") == int(index)
                ):
                    out.append(row)
    return out


def read_page(
    folder: RunFolder,
    stream: str,
    *,
    limit: int = DEFAULT_PAGE,
    cursor: str | None = None,
    order: str = "asc",
    full: bool = False,
    filters: Filters | None = None,
) -> dict[str, Any]:
    """One page of a run's ``stream``: ``{stream, order, records, next_cursor}``; ``next_cursor`` None on the last
    page."""
    if stream not in STREAMS:
        raise LocalInputError(
            f"stream must be one of {', '.join(STREAMS)}, not {stream!r}", code="invalid_stream"
        )
    if order not in ORDERS:
        raise LocalInputError("order must be asc or desc", code="invalid_order")
    limit = max(1, min(int(limit), MAX_PAGE))
    f = filters or Filters()
    c_key: tuple[Any, ...] | None = None
    bound = f.since if order == "asc" else f.until
    if cursor:
        c_ts, c_run, c_seq, c_index = decode_cursor(cursor, order)
        c_key = (as_time(c_ts), c_run, c_seq, c_index)
        bound = c_key[0]
    rows: list[dict[str, Any]] = []
    source = (
        sorted(_identity_rows(folder, stream, f.identity), key=_key, reverse=order == "desc")
        if f.identity is not None
        else _rows(folder, stream, order, bound)
    )
    for row in source:
        if c_key is not None:
            key = _key(row)
            if (order == "asc" and not key > c_key) or (order == "desc" and not key < c_key):
                continue
        if not f.keeps(stream, row):
            continue
        rows.append(row)
        if len(rows) > limit:
            break
    more = len(rows) > limit
    rows = rows[:limit]
    return {
        "stream": stream,
        "order": order,
        "records": [_record(stream, r, full) for r in rows],
        "next_cursor": encode_cursor(rows[-1], order) if more and rows else None,
    }


def named_events_page(page: Mapping[str, Any], names: LogNames) -> dict[str, Any]:
    """An events page as a person reads it: its ``event_names``, and every record's ``values_text`` (its rule values
    as words; null when it has none)."""
    records = [{**r, "values_text": names.words(r)} for r in page.get("records") or []]
    return names.answered({**page, "records": records, "event_names": names.events})


def run_log_page(
    folder: RunFolder,
    *,
    stream: str,
    limit: int = DEFAULT_PAGE,
    cursor: str | None = None,
    order: str = "asc",
    full: bool = False,
    filters: Filters | None = None,
    names: LogNames | None = None,
    case: str | None = None,
) -> dict[str, Any]:
    """One page of a run's log as the app reads it: ``{stream, order, records, next_cursor, log_frames,
    event_names}`` - an events page named (each record's ``values_text`` too) - and ``conditions`` and ``calculated``,
    what its workflow's Conditions and Calculate blocks are called, where it has some. ``case``: kept to one of theirs
    (:meth:`LogNames.case`). A local run logs every frame."""
    names = names or LogNames()
    if case is not None:
        try:
            filters = replace(filters or Filters(), case=names.case(case))
        except ValueError as e:
            raise LocalInputError(str(e), code="invalid_case") from None
    page = read_page(
        folder, stream, limit=limit, cursor=cursor, order=order, full=full, filters=filters
    )
    page = {**page, "log_frames": True}
    if stream == "events":
        return named_events_page(page, names)
    return names.answered({**page, "event_names": {}})


# ------------------------------------------------------------------------------------------------------- the summary

#: A run's frame latencies are counted in a fixed histogram, never kept one value a frame (a week at 30 frames a second
#: is 18 million values, each percentile a sort of all of them). LOCKSTEP both engines' (the silicon engine's
#: ``LatencyHistogram.swift``, the CUDA engine's ``session.LatencyHistogram``): the same buckets, rank and middle, so a
#: run's percentiles read the same from its summary as from its log. Bucket i (0 to 1599) holds [0.01 x 1.01^i,
#: 0.01 x 1.01^(i + 1)) ms, bucket 0 also anything below and bucket 1599 anything above.
HISTOGRAM_BUCKETS = 1600
#: Where bucket 0 begins, in milliseconds, and how much wider each bucket is than the one before.
HISTOGRAM_LOWEST_MS = 0.01
HISTOGRAM_GROWTH = 1.01
_LOG_GROWTH = math.log(HISTOGRAM_GROWTH)


class LatencyHistogram:
    """Latencies in 1,600 counts, whatever their number. Percentile p of n values is the bucket holding the value of
    1-based rank max(1, ceil(p / 100 x n)), said as that bucket's geometric middle, 0.01 x 1.01^(i + 0.5): within half
    a percent of the value itself. The count, the least, the most and the mean are exact."""

    __slots__ = ("count", "counts", "least", "most", "total")

    def __init__(self) -> None:
        self.counts = [0] * HISTOGRAM_BUCKETS
        self.count = 0
        self.total = 0.0
        self.least: float | None = None
        self.most: float | None = None

    @staticmethod
    def lower(i: int) -> float:
        """Where bucket ``i`` begins: 0.01 x 1.01^i ms."""
        return float(HISTOGRAM_LOWEST_MS * HISTOGRAM_GROWTH**i)

    @staticmethod
    def middle(i: int) -> float:
        """Bucket ``i``'s geometric middle, what a percentile in it is said as: 0.01 x 1.01^(i + 0.5) ms."""
        return float(HISTOGRAM_LOWEST_MS * HISTOGRAM_GROWTH ** (i + 0.5))

    @classmethod
    def bucket(cls, ms: float) -> int:
        """The bucket ``ms`` falls in. A value on an edge is the bucket's it begins (the logarithm alone can land a
        hair either side of an edge)."""
        if not ms >= HISTOGRAM_LOWEST_MS:  # and NaN
            return 0
        if not math.isfinite(ms):
            return HISTOGRAM_BUCKETS - 1
        i = min(
            HISTOGRAM_BUCKETS - 1,
            max(0, math.floor(math.log(ms / HISTOGRAM_LOWEST_MS) / _LOG_GROWTH)),
        )
        while i < HISTOGRAM_BUCKETS - 1 and cls.lower(i + 1) <= ms:
            i += 1
        while i > 0 and cls.lower(i) > ms:
            i -= 1
        return i

    def add(self, ms: float) -> None:
        """One value counted (one that is no number of milliseconds - NaN, an infinity - is not a latency)."""
        if not math.isfinite(ms):
            return
        self.counts[self.bucket(ms)] += 1
        self.count += 1
        self.total += ms
        self.least = ms if self.least is None or ms < self.least else self.least
        self.most = ms if self.most is None or ms > self.most else self.most

    @property
    def mean(self) -> float | None:
        return self.total / self.count if self.count else None

    def percentile(self, p: float) -> float | None:
        """Percentile ``p`` (0 to 100): the middle of the bucket holding the value of its rank; None with no values."""
        if not self.count:
            return None
        # ceil(p / 100 x n), computed in that order: the engines' IEEE arithmetic
        rank = min(self.count, max(1, math.ceil(p / 100 * self.count)))
        seen = 0
        for i, n in enumerate(self.counts):
            seen += n
            if seen >= rank:
                return self.middle(i)
        return self.middle(HISTOGRAM_BUCKETS - 1)  # pragma: no cover - the counts sum to count


@dataclass
class SummaryState:
    """A run's summary so far, kept between calls (:func:`read_summary`): how many of its batches it has read and what
    they held - per table its count, first and last time and Condition split; its frames' latencies in a histogram,
    their engine part's sum. Its room is the histogram's, whatever the run's length: nothing is kept a frame."""

    path: str | None = None
    read: int = 0
    count: dict[str, int] = field(default_factory=dict)
    first: dict[str, _dt.datetime] = field(default_factory=dict)
    last: dict[str, _dt.datetime] = field(default_factory=dict)
    passed: dict[str, int] = field(default_factory=dict)
    failed: dict[str, int] = field(default_factory=dict)
    #: Of a graph's Conditions, by their names in its messages: the frames of each case as they count it.
    cases: dict[str, dict[int, int]] = field(default_factory=dict)
    #: The possible totals: never below the engine's own part.
    totals: LatencyHistogram = field(default_factory=LatencyHistogram)
    skewed: int = 0
    engine_total: float = 0.0
    engine_count: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def reset(self, path: str) -> None:
        """Nothing read yet, of the run at ``path`` (its lock kept: a caller may hold it)."""
        fresh = SummaryState(path=path)
        for f in fields(self):
            if f.name != "lock":
                setattr(self, f.name, getattr(fresh, f.name))

    def take(self, rows: list[dict[str, Any]]) -> None:
        """One batch's rows counted."""
        for row in rows:
            table = str(row.get("table") or "")
            if table == "events" and str(row.get("type") or "") == "status":
                continue
            t = as_time(row.get("ts"))
            self.count[table] = self.count.get(table, 0) + 1
            if t is not None:
                if table not in self.first or t < self.first[table]:
                    self.first[table] = t
                if table not in self.last or t > self.last[table]:
                    self.last[table] = t
            if table in BRANCHED:
                cond = row.get("condition")
                if cond is True:
                    self.passed[table] = self.passed.get(table, 0) + 1
                elif cond is False:
                    self.failed[table] = self.failed.get(table, 0) + 1
            if table == "frames":
                for name, case in (row.get("conditions") or {}).items():
                    seen = self.cases.setdefault(name, {})
                    seen[case] = seen.get(case, 0) + 1
                total, engine = row.get("latency_total_ms"), row.get("latency_engine_ms")
                if isinstance(total, int | float) and not isinstance(total, bool):
                    if total >= (engine if isinstance(engine, int | float) else 0):
                        self.totals.add(float(total))
                    else:
                        self.skewed += 1
                if isinstance(engine, int | float) and not isinstance(engine, bool):
                    self.engine_total += float(engine)
                    self.engine_count += 1

    def answer(self, names: LogNames | None = None) -> dict[str, Any]:
        """The summary of every batch read so far; ``names``: whose Conditions it counts the cases of."""
        streams = {
            s: {
                "count": self.count.get(s, 0),
                "first_ts": _ts(self.first.get(s)),
                "last_ts": _ts(self.last.get(s)),
                "condition": {"passed": self.passed.get(s, 0), "failed": self.failed.get(s, 0)}
                if self.passed.get(s) or self.failed.get(s)
                else None,
            }
            for s in STREAMS
        }
        latency: dict[str, Any] | None = None
        if self.totals.count or self.engine_count:
            latency = {
                "frames": self.totals.count,
                "avg_ms": _ms(self.totals.mean),
                "p50_ms": _ms(self.totals.percentile(50)),
                "p90_ms": _ms(self.totals.percentile(90)),
                "engine_avg_ms": _ms(self.engine_total / self.engine_count)
                if self.engine_count
                else None,
                "skewed": self.skewed,
            }
        conditions = [
            {
                **c,
                "cases": [
                    {
                        **one,
                        "frames": self.cases.get(c["name"], {}).get((n + 1) % len(c["cases"]), 0),
                    }
                    for n, one in enumerate(c["cases"])
                ],
            }
            for c in (names.graph["conditions"] if names is not None else [])
        ]
        return {
            "log_frames": True,
            "streams": streams,
            "latency": latency,
            **({"conditions": conditions} if conditions else {}),
        }


def _ms(v: float | None) -> float | None:
    return None if v is None else round(float(v), 1)


def read_summary(
    folder: RunFolder, state: SummaryState | None = None, names: LogNames | None = None
) -> dict[str, Any]:
    """What a run logged: every stream's count, its first and last record's time and - a stream a Workflow Condition
    routed - how many went down each branch; its frames' latency (``{frames, avg_ms, p50_ms, p90_ms, engine_avg_ms,
    skewed}``), or None when no frame carries one. ``state``: the summary so far, kept between calls - a running run's
    next summary reads only the batches written since (a state kept for another run starts again). ``names``: its
    workflow's, whose Conditions are answered with each case's ``frames`` (``conditions``)."""
    kept = state if state is not None else SummaryState()
    with kept.lock:
        if kept.path != str(folder.path):
            kept.reset(str(folder.path))
        for entry in folder.snapshot().since(kept.read):
            kept.take(folder.rows(entry, cache=False))
            kept.read += 1
        return kept.answer(names)


__all__ = [
    "BRANCHED",
    "DEFAULT_PAGE",
    "HISTOGRAM_BUCKETS",
    "MAX_PAGE",
    "STREAMS",
    "Filters",
    "LatencyHistogram",
    "SummaryState",
    "decode_cursor",
    "encode_cursor",
    "filters_for",
    "named_events_page",
    "read_page",
    "read_summary",
    "run_log_page",
]
