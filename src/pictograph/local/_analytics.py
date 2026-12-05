"""A run's analytics, read from its local log (Noah, 2026-11-29: "the local logstore should feed analytics even while
offline"): what it detected, class by class, and over time, beside the run's own numbers (its rate and latency, from
its summary). Read from the records the engine kept - the cloud log's own rows - so it needs no network and answers the
same offline as connected. The local UI's Analytics tab reads it (``GET /api/local/bundles/{kind}/{name}/analytics``).

A run's analytics are counted as its log is read, never kept a frame: a run's tally - its frames and detections, its
classes and a series of at most MAX_POINTS points - is kept between requests (the newest RUNS_KEPT runs asked for), and
the next request reads only the batches written since, from where its read of ``batches.jsonl`` stopped. The series is
cut into the smallest of BUCKETS that keeps it within MAX_POINTS; each bucket divides the next, so as the run grows its
points are merged into the next bucket, never read again.

A tally is also kept in its run's folder (KEPT_FILE) - an ended run's once it is read to its end, a running run's each
KEEP_EVERY batches - with where its read stopped, so a hub started later goes on from there: a run still being written
(or one whose ``run.json`` came before its last batches) has only its newer batches read, and a file that is not the
index the tally read (another, or a shorter one) is read again from its start.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import secrets
import threading
import time
from typing import TYPE_CHECKING, Any, TypeGuard

from pictograph.local._isotime import fromisoformat
from pictograph.local._logfiles import LruCache, SeqSet, entry_of, index_lines
from pictograph.local._rows import TABLE_OF_TYPE, check_envelope, record_columns, ts_iso

if TYPE_CHECKING:
    from pathlib import Path

    from pictograph.local._logfiles import RunFolder

#: The most points a run's series has: its bucket grows with the run's length (a week's run in ~120 buckets).
MAX_POINTS = 120
#: The buckets a series is cut into, in seconds: the smallest that keeps it within MAX_POINTS. Each divides the next,
#: so a series is merged into the next bucket as the run grows (a run past 120 days has a point a day beyond 120).
BUCKETS = (1, 2, 10, 20, 60, 120, 600, 1200, 3600, 7200, 21600, 43200, 86400)
#: The runs whose tallies this process keeps, the newest asked for (each is its classes and its series: kilobytes).
RUNS_KEPT = 16
#: A run's tally, kept in its folder.
KEPT_FILE = ".analytics.json"
#: What KEPT_FILE holds; a tally kept by another version is read again from the log.
KEPT_VERSION = 1
#: A running run's tally is kept again each time this many more of its batches were read (an hour of a camera's: the
#: engines seal a stream's batch each second), so a hub started later reads at most that many again.
KEEP_EVERY = 3600
#: A run whose batch index changed this recently is being written (the hub's LIVE_WITHIN_S).
_WRITING_WITHIN_S = 10.0


def _seconds(ts: Any) -> float | None:
    if not isinstance(ts, str) or not ts:
        return None
    try:
        t = fromisoformat(ts)
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=_dt.timezone.utc)
    return t.timestamp()


def _names(record: dict[str, Any]) -> list[str]:
    """Each annotation's class in a frame (its Pictograph JSON), else each class its row names once (its tags)."""
    doc = record.get("pictograph")
    if not isinstance(doc, dict):
        return []
    annotations = doc.get("annotations")
    if isinstance(annotations, list):
        return [str(a["name"]) for a in annotations if isinstance(a, dict) and a.get("name")]
    return [str(c) for c in record_columns(record)["classes"] if c]


def _frames(envelope: dict[str, Any], at: str) -> list[tuple[float | None, list[str]]] | None:
    """Each frame of a batch as its row's time and classes - the row the cloud log stores for it
    (:func:`pictograph.local._rows.rows_of_batch`'s own rules: the batch refused whole, a record's table, its time),
    without the rest of the row's columns - or None for a batch the cloud log would refuse."""
    if check_envelope(envelope) is not None:
        return None
    records = envelope["records"]
    if not all(
        isinstance(r, dict) and isinstance(r.get("type"), str) and r["type"] for r in records
    ):
        return None
    return [
        (_seconds(ts_iso(r, at)[0]), _names(r))
        for r in records
        if TABLE_OF_TYPE.get(r["type"], "events") == "frames"
    ]


def _span(start: float, end: float, size: int) -> int:
    """How many buckets of ``size`` seconds the times from ``start`` to ``end`` fall in."""
    return int(end // size) - int(start // size) + 1


def _bucket(start: float, end: float) -> int:
    """The bucket a series from ``start`` to ``end`` is cut into: the smallest that keeps it within MAX_POINTS."""
    for size in BUCKETS:
        if _span(start, end, size) <= MAX_POINTS:
            return size
    return BUCKETS[-1]


class _Point:
    """One bucket of a series: its frames, their detections, and each class's."""

    __slots__ = ("by_class", "detections", "frames")

    def __init__(
        self, frames: int = 0, detections: int = 0, by_class: dict[str, int] | None = None
    ):
        self.frames = frames
        self.detections = detections
        self.by_class: dict[str, int] = by_class if by_class is not None else {}

    def merge(self, other: _Point) -> None:
        self.frames += other.frames
        self.detections += other.detections
        for name, n in other.by_class.items():
            self.by_class[name] = self.by_class.get(name, 0) + n


def _count(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _time(value: Any) -> float | None:
    """A kept time (seconds since the epoch), else None."""
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


class _Tally:
    """One run's analytics so far, and where its read of the run's ``batches.jsonl`` stopped."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.loaded = False
        #: The batches this tally has read in this process (a request reads only those written since the last).
        self.read = 0
        self._clear()

    def _clear(self) -> None:
        self.ino: int | None = None
        self.offset = 0
        self.seqs = SeqSet()
        self.batches = 0
        self.frames = 0
        self.detections = 0
        self.classes: dict[str, list[int]] = {}  # name -> [detections, frames]
        self.start: float | None = None
        self.end: float | None = None
        self.level = 0  # the series' bucket: BUCKETS[level]
        self.points: dict[int, _Point] = {}  # bucket number (a time // the bucket) -> its point
        self.kept_offset = 0
        self.kept_batches = 0

    # ------------------------------------------------------------------------------------------------ counting

    def catch_up(self, folder: RunFolder) -> None:
        """Every frames batch written since the last read, counted."""
        index = folder.path / "batches.jsonl"
        try:
            st = index.stat()
        except OSError:
            return
        if self.ino is not None and (st.st_ino != self.ino or st.st_size < self.offset):
            self._clear()  # another file where the index was: read from its start
        self.ino = st.st_ino
        if st.st_size == self.offset:
            return
        for raw, end in index_lines(index, self.offset):
            self.offset = end
            entry = entry_of(raw)
            if entry is None or entry.stream != "frames" or not self.seqs.add(entry.seq):
                continue
            self.read += 1
            self.batches += 1
            envelope = folder.envelope(entry, cache=False)
            frames = _frames(envelope, entry.at) if envelope is not None else None
            if frames is None:
                # pruned, torn or refused: skipped and counted, as every reader of the log skips it
                folder.unreadable += 1
                continue
            for t, names in frames:
                self._take(t, names)

    def _take(self, t: float | None, names: list[str]) -> None:
        self.frames += 1
        self.detections += len(names)
        for name in set(names):
            self.classes.setdefault(name, [0, 0])[1] += 1
        for name in names:
            self.classes[name][0] += 1
        if t is None:
            return
        self.start = t if self.start is None or t < self.start else self.start
        self.end = t if self.end is None or t > self.end else self.end
        if _span(self.start, self.end, BUCKETS[self.level]) > MAX_POINTS:
            size = _bucket(self.start, self.end)
            while BUCKETS[self.level] < size:
                self._coarsen()
        key = int(t // BUCKETS[self.level])
        point = self.points.get(key)
        if point is None:
            point = self.points[key] = _Point()
        point.frames += 1
        point.detections += len(names)
        for name in names:
            point.by_class[name] = point.by_class.get(name, 0) + 1

    def _coarsen(self) -> None:
        """The series merged into the next bucket: each point into the one holding it (the next bucket is a whole
        number of this one, and both begin at multiples of their size)."""
        old = BUCKETS[self.level]
        self.level += 1
        new = BUCKETS[self.level]
        merged: dict[int, _Point] = {}
        for key, point in self.points.items():
            into = merged.get(key * old // new)
            if into is None:
                merged[key * old // new] = point
            else:
                into.merge(point)
        self.points = merged

    # ------------------------------------------------------------------------------------------------ answering

    def answer(self, folder: RunFolder, *, ended: bool) -> dict[str, Any]:
        points: list[dict[str, Any]] = []
        bucket_s = None
        if self.start is not None and self.end is not None:
            bucket_s = BUCKETS[self.level]
            first, last = int(self.start // bucket_s), int(self.end // bucket_s)
            for key in range(first, last + 1):
                point = self.points.get(key) or _Point()
                at = _dt.datetime.fromtimestamp(key * bucket_s, tz=_dt.timezone.utc)
                points.append(
                    {
                        "t": at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "frames": point.frames,
                        "detections": point.detections,
                        "by_class": dict(point.by_class),
                    }
                )
        summary = folder.summary() or {}
        found = summary.get("latency_ms")
        latency: dict[str, Any] = found if isinstance(found, dict) else {}
        return {
            "run": folder.id,
            "ended": ended,
            "frames": self.frames,
            "detections": self.detections,
            "seconds": summary.get("seconds"),
            "results_per_second": summary.get("results_per_second"),
            "latency_ms": {"p50": latency.get("p50"), "p99": latency.get("p99")},
            "classes": [
                {"name": name, "detections": counts[0], "frames": counts[1]}
                for name, counts in sorted(self.classes.items(), key=lambda kv: (-kv[1][0], kv[0]))
            ],
            "bucket_s": bucket_s,
            "series": points,
        }

    # ------------------------------------------------------------------------------------------------ kept in its folder

    def load(self, folder: RunFolder) -> None:
        """The tally kept in the run's folder, when it is of the index there now (the same file, at least as long as
        where the tally's read stopped); else nothing (the log is read from its start)."""
        try:
            kept = json.loads((folder.path / KEPT_FILE).read_text(encoding="utf-8"))
            st = (folder.path / "batches.jsonl").stat()
        except (OSError, ValueError):
            return
        if not self._restore(kept, st.st_ino, st.st_size):
            self._clear()
            return
        self.kept_offset, self.kept_batches = self.offset, self.batches

    def _restore(self, kept: Any, ino: int, size: int) -> bool:
        if not isinstance(kept, dict) or kept.get("version") != KEPT_VERSION:
            return False
        if kept.get("buckets") != list(BUCKETS) or kept.get("max_points") != MAX_POINTS:
            return False
        index = kept.get("index")
        if not isinstance(index, dict) or index.get("ino") != ino:
            return False
        offset = index.get("offset")
        seqs = SeqSet.of(index.get("seqs"))
        if not _count(offset) or offset > size or seqs is None:
            return False
        if not all(_count(kept.get(k)) for k in ("batches", "frames", "detections")):
            return False
        classes = kept.get("classes")
        if not isinstance(classes, dict) or not all(
            isinstance(v, list) and len(v) == 2 and all(_count(n) for n in v)
            for v in classes.values()
        ):
            return False
        start, end, level = _time(kept.get("start")), _time(kept.get("end")), kept.get("level")
        if (start is None) != (kept.get("start") is None) or (end is None) != (
            kept.get("end") is None
        ):
            return False
        if (start is None) != (end is None) or (
            start is not None and end is not None and start > end
        ):
            return False
        if not _count(level) or level >= len(BUCKETS):
            return False
        points: dict[int, _Point] = {}
        for p in kept.get("points") or []:
            if not (isinstance(p, list) and len(p) == 4 and isinstance(p[3], dict)):
                return False
            key, frames, detections, by_class = p
            if not (isinstance(key, int) and not isinstance(key, bool)):
                return False
            if not (_count(frames) and _count(detections)):
                return False
            if not all(isinstance(k, str) and _count(n) for k, n in by_class.items()):
                return False
            points[key] = _Point(frames, detections, dict(by_class))
        self.ino, self.offset, self.seqs = ino, int(offset), seqs
        self.batches, self.frames = int(kept["batches"]), int(kept["frames"])
        self.detections = int(kept["detections"])
        self.classes = {str(k): [int(v[0]), int(v[1])] for k, v in classes.items()}
        self.start, self.end, self.level, self.points = start, end, level, points
        return True

    def keep(self, folder: RunFolder, *, ended: bool) -> None:
        """The tally kept in the run's folder: an ended run's once read to its end, a running run's each KEEP_EVERY
        batches. Written whole (a temporary file renamed over it), and the folder's times put back after - the Apple
        engine's log budget lets runs' segments go oldest first by their folder's modification time, so a reader's
        file must not make an old run look new - unless the run is being written (its folder is the newest anyway).
        A folder the hub cannot write keeps nothing: the run is read again by the next hub."""
        if self.ino is None or self.offset <= self.kept_offset:
            return
        if not ended and self.batches - self.kept_batches < KEEP_EVERY:
            return
        snapshot = {
            "version": KEPT_VERSION,
            "buckets": list(BUCKETS),
            "max_points": MAX_POINTS,
            "index": {"ino": self.ino, "offset": self.offset, "seqs": self.seqs.spans()},
            "batches": self.batches,
            "frames": self.frames,
            "detections": self.detections,
            "classes": self.classes,
            "start": self.start,
            "end": self.end,
            "level": self.level,
            "points": [[k, p.frames, p.detections, p.by_class] for k, p in self.points.items()],
        }
        tmp = folder.path / f"{KEPT_FILE}.{secrets.token_hex(4)}.tmp"
        try:
            before = folder.path.stat()
            changed = (folder.path / "batches.jsonl").stat().st_mtime
            writing = not ended and time.time() - changed < _WRITING_WITHIN_S
            tmp.write_text(json.dumps(snapshot, separators=(",", ":")), encoding="utf-8")
            tmp.replace(folder.path / KEPT_FILE)
            if not writing:
                os.utime(folder.path, ns=(before.st_atime_ns, before.st_mtime_ns))
        except OSError:
            with contextlib.suppress(OSError):
                tmp.unlink()
            return
        self.kept_offset, self.kept_batches = self.offset, self.batches


_TALLIES: LruCache[_Tally] = LruCache(RUNS_KEPT)


def run_analytics(folder: RunFolder) -> dict[str, Any]:
    """The run in ``folder``: its frames' detections by class (``detections``, and ``frames`` with one or more), a
    series of frames and detections per bucket (``bucket_s``, each point's ``t`` its start, ``by_class`` its counts),
    and its summary's rate and latency (null while it runs). Only the batches written since the run was last asked for
    are read."""
    tally = _TALLIES.get(str(folder.path), lambda: _Tally(folder.path))
    with tally.lock:
        if not tally.loaded:
            tally.loaded = True
            tally.load(folder)
        tally.catch_up(folder)
        ended = folder.ended
        tally.keep(folder, ended=ended)
        return tally.answer(folder, ended=ended)


__all__ = ["BUCKETS", "KEPT_FILE", "MAX_POINTS", "run_analytics"]
