"""A run's analytics (``pictograph.local._analytics``): its series stays within MAX_POINTS however long the run, each
frame counted as the cloud log's row says it, a long run read once - a second request reads only the batches written
since - in memory bounded by its series and classes, and an ended run's tally kept in its folder for a hub started
later, safe against a run still being written."""

from __future__ import annotations

import datetime as dt
import itertools
import json
import os
import tracemalloc
from pathlib import Path
from typing import Any

import pytest

from pictograph.local import RunFolder, _analytics, _logfiles
from pictograph.local._analytics import (
    BUCKETS,
    KEPT_FILE,
    MAX_POINTS,
    _bucket,
    _frames,
    _names,
    _Seen,
    _span,
    run_analytics,
)
from pictograph.local._rows import BatchRefusedError, rows_of_batch
from tests.unit.local.helpers import frame_record
from tests.unit.local.logwriter import RunWriter, envelope

GOLDEN = json.loads(
    (Path(__file__).parent / "data" / "log_golden.json").read_text(encoding="utf-8")
)
#: A UTC midnight: every bucket begins on it.
MIDNIGHT = dt.datetime(2026, 11, 29, tzinfo=dt.timezone.utc)


@pytest.fixture(autouse=True)
def _no_tallies_kept_between_tests() -> None:
    _analytics._TALLIES.clear()


def _iso(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _write(
    folder: Path,
    batches: int,
    *,
    per_batch: int = 5,
    first: int = 1,
    writer: RunWriter | None = None,
) -> RunWriter:
    """A camera's run as the engine logs it: a batch a second of ``per_batch`` frames (a car and a person in each)."""
    writer = writer or RunWriter(folder)
    for seq in range(first, first + batches):
        t = MIDNIGHT + dt.timedelta(seconds=seq)
        frames = [
            frame_record(seq * per_batch + k, _iso(t + dt.timedelta(seconds=k / per_batch)))
            for k in range(per_batch)
        ]
        writer.append(envelope("frames", seq, frames), _iso(t + dt.timedelta(seconds=1)))
    return writer


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Each batch whose bytes a reader of the log inflates, by its sequence number."""
    seen: list[int] = []
    real = RunFolder.envelope

    def counting(self: RunFolder, entry: Any, **kw: Any) -> Any:
        seen.append(entry.seq)
        return real(self, entry, **kw)

    monkeypatch.setattr(RunFolder, "envelope", counting)
    return seen


# ------------------------------------------------------------------------------------------------------- the series


@pytest.mark.parametrize(
    ("span_s", "bucket_s"),
    [(0, 1), (90, 1), (121, 2), (600, 10), (3600, 60), (7199, 60), (7 * 86400, 7200)],
)
def test_a_series_stays_within_its_points_however_long_the_run(
    span_s: float, bucket_s: int
) -> None:
    start = MIDNIGHT.timestamp()
    assert _bucket(start, start + span_s) == bucket_s
    assert _span(start, start + span_s, bucket_s) <= MAX_POINTS


def test_each_bucket_divides_the_next_so_a_series_is_merged_never_read_again() -> None:
    assert all(b % a == 0 for a, b in itertools.pairwise(BUCKETS))
    assert BUCKETS[0] == 1 and BUCKETS[-1] == 86400


def test_a_run_begun_mid_second_still_has_at_most_its_points(tmp_path: Path) -> None:
    """119.6 s from half a second past a second: in seconds that is 121 buckets - one too many - so two-second ones."""
    writer = RunWriter(tmp_path / "run")
    begun = MIDNIGHT + dt.timedelta(seconds=0.5)
    for seq, at in ((1, begun), (2, begun + dt.timedelta(seconds=119.6))):
        writer.append(
            envelope("frames", seq, [frame_record(seq, _iso(at))]),
            _iso(at + dt.timedelta(seconds=1)),
        )
    writer.close()
    found = run_analytics(RunFolder(tmp_path / "run"))
    assert len(found["series"]) <= MAX_POINTS
    assert found["bucket_s"] == 2 and len(found["series"]) == 61


def test_a_series_grown_bucket_by_bucket_is_each_frame_counted_in_its_final_bucket(
    tmp_path: Path,
) -> None:
    """Read as it is written - a batch at a time, 97 s apart, the bucket growing from 1 s to 2, 10 and 20 s as it goes,
    each time merging the points it has - a run's series is its frames counted straight into the final bucket."""
    folder = tmp_path / "run"
    writer = RunWriter(folder)
    sizes, times = [], []
    for seq in range(97, 25 * 97 + 1, 97):
        _write(folder, 1, first=seq, writer=writer)
        times += [MIDNIGHT.timestamp() + seq + k / 5 for k in range(5)]
        sizes.append(run_analytics(RunFolder(folder))["bucket_s"])
    assert sorted(set(sizes)) == [1, 2, 10, 20] and sizes == sorted(sizes)
    grown = run_analytics(RunFolder(folder))
    size = _bucket(min(times), max(times))
    counted: dict[int, int] = {}
    for t in times:
        counted[int(t // size)] = counted.get(int(t // size), 0) + 1
    first, last = min(counted), max(counted)
    assert grown["bucket_s"] == size == 20 and len(grown["series"]) == last - first + 1
    assert [p["frames"] for p in grown["series"]] == [
        counted.get(k, 0) for k in range(first, last + 1)
    ]
    assert all(
        p["by_class"] == {"car": n, "person": n} for p in grown["series"] if (n := p["frames"])
    )
    assert (
        grown["series"][0]["t"]
        == _iso(dt.datetime.fromtimestamp(first * size, dt.timezone.utc))[:19] + "Z"
    )


# ------------------------------------------------------------------------------------------------------- each frame


def test_a_frames_classes_are_its_annotations_else_each_class_its_row_names_once() -> None:
    assert _names(
        {"pictograph": {"annotations": [{"name": "car"}, {"name": "car"}, {"x": 1}]}}
    ) == ["car", "car"]
    assert _names({"pictograph": {"image_tags": ["car", "bus", "car", ""]}}) == ["car", "bus"]
    assert _names({"pictograph": None, "classes": ["car"]}) == []
    assert _names({}) == []


def _row_names(row: dict[str, Any]) -> list[str]:
    """The README's rule over a frame's row: each annotation's class, else each class the row names once."""
    doc = row.get("pictograph")
    annotations = doc.get("annotations") if isinstance(doc, dict) else None
    if isinstance(annotations, list):
        return [str(a["name"]) for a in annotations if isinstance(a, dict) and a.get("name")]
    return [str(c) for c in row.get("classes") or [] if c]


def _row_scores(row: dict[str, Any]) -> list[float]:
    """Each annotation's confidence, else each named tag's own."""
    doc = row.get("pictograph")
    annotations = doc.get("annotations") if isinstance(doc, dict) else None
    if isinstance(annotations, list):
        return [a["confidence"] for a in annotations if isinstance(a, dict) and "confidence" in a]
    of = row.get("tag_confidences") or {}
    return [of[c] for c in _row_names(row) if c in of]


def _seconds(ts: str) -> float:
    return dt.datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


ODD_BATCHES = [
    # a frame with no Pictograph JSON, one with tags and no annotations, one dated two hours ahead of its arrival (a
    # wrong clock: its arrival), one with no time at all (its arrival), and an event between them
    (
        envelope(
            "frames",
            1,
            [
                {"type": "frame", "ts": "2026-11-29T16:00:00Z"},
                {
                    "type": "frame",
                    "ts": "2026-11-29T16:00:00.5Z",
                    "pictograph": {"image_tags": ["dog", "dog", "cat"]},
                },
                frame_record(3, "2026-11-29T18:30:00Z"),
                {"type": "event", "ts": "2026-11-29T16:00:01Z", "trigger": "t"},
                {"type": "frame", "pictograph": {"annotations": [{"name": "bus"}]}},
                # a classifier's frame: every class it scored, one named
                {
                    "type": "frame",
                    "ts": "2026-11-29T16:00:01.5Z",
                    "pictograph": {"image_tags": ["cat"]},
                    "tag_confidences": {"cat": 0.8, "dog": 0.1},
                },
                # two of one track (a track counted once), one with no score
                {
                    "type": "frame",
                    "ts": "2026-11-29T16:00:01.7Z",
                    "pictograph": {
                        "annotations": [
                            {"name": "car", "confidence": 0.5, "attributes": {"track_id": "4"}},
                            {"name": "car", "confidence": 0.7, "attributes": {"track_id": "4"}},
                            {"name": "bus", "attributes": {"track_id": "9"}},
                        ]
                    },
                },
            ],
        ),
        "2026-11-29T16:00:02.000Z",
    ),
]


def test_each_frame_is_counted_as_the_cloud_logs_row_says_it() -> None:
    """The lean read (no row built) against the rows the cloud log stores: every golden batch - each kind of record a
    real engine and PRT write - and the odd ones; a batch the log would refuse is refused whole."""
    cases = [(b["envelope"], b["at"]) for b in GOLDEN["inputs"]["batches"]] + ODD_BATCHES
    framed = 0
    for env, at in cases:
        try:
            rows = [r for r in rows_of_batch(env, at) if r["table"] == "frames"]
        except BatchRefusedError:
            assert _frames(env, at) is None, at
            continue
        assert _frames(env, at) == [
            _Seen(
                _seconds(r["ts"]),
                _row_names(r),
                len(r["track_ids"]),
                _row_scores(r),
                r["latency_total_ms"],
            )
            for r in rows
        ], at
        framed += len(rows)
    assert framed > 10  # the control: the golden's frames were read
    refused = envelope("frames", 2, [frame_record(1, "2026-11-29T16:00:00Z"), {"no": "type"}])
    assert _frames(refused, "2026-11-29T16:00:01.000Z") is None
    assert _frames({**refused, "schema": 2}, "2026-11-29T16:00:01.000Z") is None


def test_a_point_has_what_the_clouds_timeline_is_drawn_from(tmp_path: Path) -> None:
    """Its frames' detections and tracks, the most one frame had, and the confidence of what was scored - mean over
    the detections, never over the frames - and least; a point with nothing scored has none (a gap, never a zero)."""

    def car(confidence: float | None, track: str | None = None) -> dict[str, Any]:
        said = {} if confidence is None else {"confidence": confidence}
        return {
            "name": "car",
            **said,
            **({} if track is None else {"attributes": {"track_id": track}}),
        }

    seen = [
        (0.0, [car(0.9, "1"), car(0.6, "2"), car(0.6, "2")]),
        (0.5, [car(0.3, "1")]),
        (1.0, []),
        (3.0, [car(None)]),
    ]
    writer = RunWriter(tmp_path / "run")
    writer.append(
        envelope(
            "frames",
            1,
            [
                frame_record(i, _iso(MIDNIGHT + dt.timedelta(seconds=s)), annotations=anns)
                for i, (s, anns) in enumerate(seen)
            ],
        ),
        _iso(MIDNIGHT + dt.timedelta(seconds=4)),
    )
    points = run_analytics(RunFolder(tmp_path / "run"))["series"]
    keys = (
        "frames",
        "detections",
        "tracks",
        "most_detections",
        "confidence",
        "least_confidence",
    )
    assert [tuple(p[k] for k in keys) for p in points] == [
        (2, 4, 3, 3, 0.6, 0.3),
        (1, 0, 0, 0, None, None),
        (0, 0, 0, 0, None, None),
        (1, 1, 0, 1, None, None),
    ]


def test_a_run_with_no_summary_has_its_frames_latency(tmp_path: Path) -> None:
    """Counted as its summary will count it, within the histogram's half a percent; one below the engine's own part (a
    clock that moved) is no latency."""
    writer = RunWriter(tmp_path / "run")
    frames = [
        frame_record(i, _iso(MIDNIGHT + dt.timedelta(seconds=i / 30))) for i in range(100)
    ]  # 20 to 119 ms
    frames[0]["latency_ms"] = {"total": 3.0, "engine": 19.0}
    writer.append(envelope("frames", 1, frames), _iso(MIDNIGHT + dt.timedelta(seconds=4)))
    said = run_analytics(RunFolder(tmp_path / "run"))["latency_ms"]
    assert said == {"p50": pytest.approx(70, rel=0.01), "p99": pytest.approx(119, rel=0.01)}
    writer.close({"run": "run", "latency_ms": {"p50": 70.2, "p99": 118.9}})
    assert run_analytics(RunFolder(tmp_path / "run"))["latency_ms"] == {"p50": 70.2, "p99": 118.9}


# ------------------------------------------------------------------------------------------------------- a long run


def _peak(folder: Path) -> int:
    """The most memory a whole read of the run holds at once - the lower of two reads: the interpreter's own tables
    grow once in a while (its interned strings, a path's parts), never twice, where memory a frame shows in both."""
    peaks = []
    for _ in range(2):
        _analytics._TALLIES.clear()
        (folder / KEPT_FILE).unlink(missing_ok=True)
        tracemalloc.start()
        try:
            run_analytics(RunFolder(folder))
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    return min(peaks)


def test_a_long_run_is_read_once(tmp_path: Path, reads: list[int]) -> None:
    """A running camera's long log: the first request reads every batch, the second only the ones written since, a
    third none."""
    folder = tmp_path / "running"
    writer = _write(folder, 600)
    first = run_analytics(RunFolder(folder))
    assert len(reads) == 600 and first["frames"] == 3000 and first["ended"] is False
    assert first["classes"] == [
        {"name": "car", "detections": 3000, "frames": 3000},
        {"name": "person", "detections": 3000, "frames": 3000},
    ]
    assert first["bucket_s"] == 10 and len(first["series"]) == 61
    _write(folder, 30, first=601, writer=writer)
    second = run_analytics(RunFolder(folder))
    assert reads[600:] == list(range(601, 631)), "only the batches written since"
    assert second["frames"] == 3150 and second["detections"] == 6300
    assert run_analytics(RunFolder(folder)) == second and len(reads) == 630, (
        "nothing new: nothing read"
    )


def test_a_run_four_times_as_long_is_read_in_the_same_room(tmp_path: Path) -> None:
    """Nothing is kept a frame: a read holds one batch, a chunk of the index (64 KiB at most) and a series of at most
    120 points, however long the run - 12,000 frames more add a few points' worth (measured: 93 KB; a reader that kept
    each frame's time and classes held 3 MB more)."""
    _write(tmp_path / "short", 400, per_batch=10)
    _write(tmp_path / "long", 1600, per_batch=10)
    short, long = _peak(tmp_path / "short"), _peak(tmp_path / "long")
    assert long - short < 256 << 10, (short, long)


# ------------------------------------------------------------------------------------------------------- kept in its folder


def test_an_ended_runs_tally_is_kept_in_its_folder_and_a_later_hub_goes_on_from_it(
    tmp_path: Path, reads: list[int]
) -> None:
    folder = tmp_path / "run"
    writer = _write(folder, 200)
    writer.close({"run": "run-1", "seconds": 200.0, "latency_ms": {"p50": 20.6, "p99": 30.1}})
    os.utime(folder, (1_700_000_000, 1_700_000_000))
    first = run_analytics(RunFolder(folder))
    assert first["ended"] is True and first["latency_ms"] == {"p50": 20.6, "p99": 30.1}
    assert (folder / KEPT_FILE).is_file()
    assert folder.stat().st_mtime == 1_700_000_000, (
        "its folder's time put back: the log budget lets the oldest run's segments go first by it"
    )
    # a hub started later reads none of it
    _analytics._TALLIES.clear()
    assert run_analytics(RunFolder(folder)) == first and len(reads) == 200
    # its run.json came before its last batches (or it is written again): those alone are read, from where it stopped
    _write(folder, 20, first=201, writer=writer)
    _analytics._TALLIES.clear()
    resumed = run_analytics(RunFolder(folder))
    assert reads[200:] == list(range(201, 221)) and resumed["frames"] == 1100
    _analytics._TALLIES.clear()
    (folder / KEPT_FILE).unlink()
    assert run_analytics(RunFolder(folder)) == resumed, "the same as a read of the whole run"


def test_a_kept_tally_of_another_index_or_one_it_cannot_read_is_read_again(
    tmp_path: Path, reads: list[int]
) -> None:
    folder = tmp_path / "run"
    _write(folder, 50).close({"run": "run-1"})
    whole = run_analytics(RunFolder(folder))
    kept = json.loads((folder / KEPT_FILE).read_text())
    index = folder / "batches.jsonl"
    for change in ("another file", "shorter", "torn", "another version"):
        if change == "another file":  # the same lines, another file where it was
            replaced = folder / "batches.new"
            replaced.write_bytes(index.read_bytes())
            replaced.replace(index)
        elif change == "shorter":
            (folder / KEPT_FILE).write_text(
                json.dumps({**kept, "index": {**kept["index"], "offset": 10**9}})
            )
        elif change == "torn":
            (folder / KEPT_FILE).write_text(json.dumps(kept)[:-20])
        else:
            (folder / KEPT_FILE).write_text(json.dumps({**kept, "version": 99}))
        _analytics._TALLIES.clear()
        before = len(reads)
        assert run_analytics(RunFolder(folder)) == whole, change
        assert len(reads) - before == 50, f"{change}: read again from its start"
        kept = json.loads((folder / KEPT_FILE).read_text())


def test_a_running_runs_tally_is_kept_every_so_many_batches(
    tmp_path: Path, reads: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_analytics, "KEEP_EVERY", 100)
    folder = tmp_path / "run"
    writer = _write(folder, 80)
    run_analytics(RunFolder(folder))
    assert not (folder / KEPT_FILE).exists(), "80 batches: not yet"
    _write(folder, 40, first=81, writer=writer)
    run_analytics(RunFolder(folder))
    assert json.loads((folder / KEPT_FILE).read_text())["batches"] == 120
    _write(folder, 30, first=121, writer=writer)
    run_analytics(RunFolder(folder))
    assert json.loads((folder / KEPT_FILE).read_text())["batches"] == 120, "30 more: not yet again"
    _analytics._TALLIES.clear()
    found = run_analytics(RunFolder(folder))
    assert reads[150:] == list(range(121, 151)) and found["frames"] == 750


def test_a_folder_it_cannot_write_keeps_nothing_and_answers_all_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "run"
    _write(folder, 20).close({"run": "run-1"})

    def refused(*_a: Any, **_k: Any) -> Any:
        raise PermissionError("read-only")

    monkeypatch.setattr(Path, "write_text", refused)
    found = run_analytics(RunFolder(folder))
    assert found["frames"] == 100 and not (folder / KEPT_FILE).exists()
    assert not [p for p in folder.iterdir() if p.name.endswith(".tmp")]


def test_the_index_is_read_a_chunk_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chunk smaller than a line: every line read whole, and nothing of a line still being written."""
    monkeypatch.setattr(_logfiles, "INDEX_CHUNK", 7)
    folder = tmp_path / "run"
    _write(folder, 12)
    index = folder / "batches.jsonl"
    with index.open("ab") as fh:
        fh.write(b'{"stream": "frames", "seq": 13')  # a line still being written
    assert run_analytics(RunFolder(folder))["frames"] == 60
