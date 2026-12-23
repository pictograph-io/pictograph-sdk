"""A run's analytics, read from its local log (Noah, 2026-11-29: "the local logstore should feed analytics even while
offline"): what it detected, class by class, and over time, beside the run's own numbers (its rate and latency, from
its summary). Read from the records the engine kept - the cloud log's own rows - so it needs no network and answers the
same offline as connected. The local UI's Analytics tab reads it (``GET /api/local/bundles/{kind}/{name}/analytics``).

A point of the series holds what the cloud's per-frame timeline is drawn from (core's ``run_frame_timeline``): its
frames, their detections and tracks, the most a frame had, and the confidence of what was scored, mean and least. The
latency of a run without a summary (it goes on, or stopped before it wrote one) is counted from its frames in the
engines' own histogram, so it reads the same once the summary is there.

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
import math
import os
import secrets
import threading
import time
from typing import TYPE_CHECKING, Any, NamedTuple, TypeGuard

from pictograph.local._isotime import fromisoformat
from pictograph.local._logfiles import LruCache, SeqSet, entry_of, index_lines
from pictograph.local._rows import TABLE_OF_TYPE, check_envelope, record_columns, ts_iso
from pictograph.local._runlog import LatencyHistogram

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
#: What KEPT_FILE holds; a tally kept by another version is read again from the log. 2: a point's tracks, peak and
#: confidence, and the run's latencies.
KEPT_VERSION = 2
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


class _Seen(NamedTuple):
    """What one frame had: its row's time, each annotation's class (else each class its row names once: its tags), how
    many tracks, the confidence of each thing scored, and its latency."""

    t: float | None
    names: list[str]
    tracks: int
    scores: list[float]
    latency_ms: float | None


def _number(value: Any) -> float | None:
    """A finite number of a record, else None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _names(record: dict[str, Any]) -> list[str]:
    """Each annotation's class in a frame (its Pictograph JSON), else each class its row names once (its tags)."""
    doc = record.get("pictograph")
    if not isinstance(doc, dict):
        return []
    annotations = doc.get("annotations")
    if isinstance(annotations, list):
        return [str(a["name"]) for a in annotations if isinstance(a, dict) and a.get("name")]
    return [str(c) for c in record_columns(record)["classes"] if c]


def _scored(record: dict[str, Any], names: list[str]) -> tuple[int, list[float]]:
    """How many tracks a frame's annotations are of, and the confidence of each annotation that has one; a frame of
    tags has each tag's own."""
    doc = record.get("pictograph")
    annotations = doc.get("annotations") if isinstance(doc, dict) else None
    if not isinstance(annotations, list):
        said = record.get("tag_confidences")
        of = said if isinstance(said, dict) else {}
        return 0, [score for name in names if (score := _number(of.get(name))) is not None]
    tracks: set[str] = set()
    scores: list[float] = []
    for a in annotations:
        if not isinstance(a, dict):
            continue
        attributes = a.get("attributes")
        track = attributes.get("track_id") if isinstance(attributes, dict) else None
        if isinstance(track, str):
            tracks.add(track)
        score = _number(a.get("confidence"))
        if score is not None:
            scores.append(score)
    return len(tracks), scores


def _latency(record: dict[str, Any]) -> float | None:
    """A frame's latency as the log's summary counts it: its total, unless it is below the engine's own part (a clock
    that moved)."""
    said = record.get("latency_ms")
    if not isinstance(said, dict):
        return None
    total, engine = _number(said.get("total")), _number(said.get("engine"))
    return total if total is not None and total >= (engine or 0) else None


def _seen(record: dict[str, Any], at: str) -> _Seen:
    names = _names(record)
    tracks, scores = _scored(record, names)
    return _Seen(_seconds(ts_iso(record, at)[0]), names, tracks, scores, _latency(record))


def _frames(envelope: dict[str, Any], at: str) -> list[_Seen] | None:
    """Each frame of a batch as its row says it - the row the cloud log stores for it
    (:func:`pictograph.local._rows.rows_of_batch`'s own rules: the batch refused whole, a record's table, its time),
    without the rest of the row's columns - or None for a batch the cloud log would refuse."""
    if check_envelope(envelope) is not None:
        return None
    records = envelope["records"]
    if not all(
        isinstance(r, dict) and isinstance(r.get("type"), str) and r["type"] for r in records
    ):
        return None
    return [_seen(r, at) for r in records if TABLE_OF_TYPE.get(r["type"], "events") == "frames"]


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
    """One bucket of a series: its frames, their detections, each class's, and their tracks; the most detections one
    frame had; how many were scored, their confidences' sum and the least."""

    __slots__ = (
        "by_class", "confidence", "detections", "frames", "least", "most", "scored", "tracks",
    )  # fmt: skip

    def __init__(self) -> None:
        self.frames = 0
        self.detections = 0
        self.by_class: dict[str, int] = {}
        self.tracks = 0
        self.most = 0
        self.scored = 0
        self.confidence = 0.0
        self.least: float | None = None

    def take(self, seen: _Seen) -> None:
        """One frame counted."""
        self.frames += 1
        self.detections += len(seen.names)
        for name in seen.names:
            self.by_class[name] = self.by_class.get(name, 0) + 1
        self.tracks += seen.tracks
        self.most = max(self.most, len(seen.names))
        if seen.scores:
            self.scored += len(seen.scores)
            self.confidence += sum(seen.scores)
            self._least(min(seen.scores))

    def merge(self, other: _Point) -> None:
        self.frames += other.frames
        self.detections += other.detections
        for name, n in other.by_class.items():
            self.by_class[name] = self.by_class.get(name, 0) + n
        self.tracks += other.tracks
        self.most = max(self.most, other.most)
        self.scored += other.scored
        self.confidence += other.confidence
        self._least(other.least)

    def _least(self, score: float | None) -> None:
        if score is not None:
            self.least = score if self.least is None else min(self.least, score)

    def answer(self, t: str) -> dict[str, Any]:
        """The point as the analytics answer it."""
        return {
            "t": t,
            "frames": self.frames,
            "detections": self.detections,
            "by_class": dict(self.by_class),
            "tracks": self.tracks,
            "most_detections": self.most,
            "confidence": round(self.confidence / self.scored, 4) if self.scored else None,
            "least_confidence": None if self.least is None else round(self.least, 4),
        }

    def kept(self) -> list[Any]:
        """The point as its run's folder keeps it (:meth:`of` reads it back)."""
        return [
            self.frames, self.detections, self.by_class, self.tracks, self.most, self.scored, self.confidence,
            self.least,
        ]  # fmt: skip

    @classmethod
    def of(cls, kept: Any) -> _Point | None:
        """A point kept in a run's folder, or None when it is not one."""
        if not (isinstance(kept, list) and len(kept) == 8 and isinstance(kept[2], dict)):
            return None
        frames, detections, by_class, tracks, most, scored, confidence, least = kept
        if not all(_count(n) for n in (frames, detections, tracks, most, scored)):
            return None
        if not all(isinstance(k, str) and _count(n) for k, n in by_class.items()):
            return None
        if _number(confidence) is None or (least is not None and _number(least) is None):
            return None
        point = cls()
        point.frames, point.detections, point.by_class = frames, detections, dict(by_class)
        point.tracks, point.most, point.scored = tracks, most, scored
        point.confidence, point.least = float(confidence), _number(least)
        return point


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
        self.latency = LatencyHistogram()  # its frames' latencies, for a run without a summary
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
            for seen in frames:
                self._take(seen)

    def _take(self, seen: _Seen) -> None:
        t, names = seen.t, seen.names
        self.frames += 1
        self.detections += len(names)
        for name in set(names):
            self.classes.setdefault(name, [0, 0])[1] += 1
        for name in names:
            self.classes[name][0] += 1
        if seen.latency_ms is not None:
            self.latency.add(seen.latency_ms)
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
        point.take(seen)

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

    def _latency_so_far(self) -> dict[str, float | None]:
        """The median and 99th percentile of the frames read, to a tenth of a millisecond as a run's summary has them."""
        found = {f"p{p}": self.latency.percentile(p) for p in (50, 99)}
        return {k: None if ms is None else round(ms, 1) for k, ms in found.items()}

    def answer(self, folder: RunFolder, *, ended: bool) -> dict[str, Any]:
        points: list[dict[str, Any]] = []
        bucket_s = None
        if self.start is not None and self.end is not None:
            bucket_s = BUCKETS[self.level]
            first, last = int(self.start // bucket_s), int(self.end // bucket_s)
            for key in range(first, last + 1):
                at = _dt.datetime.fromtimestamp(key * bucket_s, tz=_dt.timezone.utc)
                point = self.points.get(key) or _Point()
                points.append(point.answer(at.strftime("%Y-%m-%dT%H:%M:%SZ")))
        summary = folder.summary() or {}
        said = summary.get("latency_ms")
        latency: dict[str, Any] = said if isinstance(said, dict) else self._latency_so_far()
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
            if not (isinstance(p, list) and p):
                return False
            key, point = p[0], _Point.of(p[1:])
            if not isinstance(key, int) or isinstance(key, bool) or point is None:
                return False
            points[key] = point
        latency = LatencyHistogram()
        for pair in kept.get("latency") or []:
            if not (isinstance(pair, list) and len(pair) == 2 and all(_count(n) for n in pair)):
                return False
            if pair[0] >= len(latency.counts):
                return False
            latency.counts[pair[0]] = pair[1]
        latency.count = sum(latency.counts)
        self.latency = latency
        self.ino, self.offset, self.seqs = ino, int(offset), seqs
        self.batches, self.frames = int(kept["batches"]), int(kept["frames"])
        self.detections = int(kept["detections"])
        self.classes = {str(k): [int(v[0]), int(v[1])] for k, v in classes.items()}
        self.start, self.end, self.level, self.points = start, end, level, points
        return True

    def keep(self, folder: RunFolder, *, ended: bool) -> None:
        """The tally kept in the run's folder: an ended run's once read to its end, a running run's each KEEP_EVERY
        batches. Written whole (a temporary file renamed over it), and the folder's times put back after - the silicon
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
            "points": [[k, *p.kept()] for k, p in self.points.items()],
            "latency": [[i, n] for i, n in enumerate(self.latency.counts) if n],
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
    series of points (:class:`_Point`; ``bucket_s`` seconds each, ``t`` its start), its summary's rate (null while it
    runs) and its latency (its summary's, else its frames' so far). Only the batches written since the run was last
    asked for are read."""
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
