"""A local run's log as the app's Run log reads it (``RunLogPage``, ``RunLogSummary``): pages in either order and their
cursors, every filter the cloud's SQL applies, one record by its identity, the summary's counts and latency - and that
each page parses as the SDK's own ``RunLogPage``."""

from __future__ import annotations

import datetime as dt
import math
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from pictograph.local import LocalInputError, RunFolder
from pictograph.local._names import LogNames
from pictograph.local._runlog import (
    HISTOGRAM_BUCKETS,
    LatencyHistogram,
    SummaryState,
    decode_cursor,
    filters_for,
    read_page,
    read_summary,
    run_log_page,
)
from pictograph.models.workflow import RunLogPage, RunLogSummary
from tests.unit.local.helpers import frame_record
from tests.unit.local.logwriter import RunWriter, envelope

BASE = dt.datetime(2026, 11, 29, 16, 0, tzinfo=dt.timezone.utc)


def _t(seconds: float) -> str:
    return (BASE + dt.timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _at(seconds: float) -> str:
    t = BASE + dt.timedelta(seconds=seconds)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


@pytest.fixture
def folder(tmp_path: Path) -> RunFolder:
    writer = RunWriter(tmp_path / "run")
    for seq in range(1, 6):
        frames = [frame_record(2 * seq + k, _t(seq + k / 2), condition=bool(k)) for k in range(2)]
        if seq == 3:
            frames[0]["latency_ms"] = {
                "total": 5.0,
                "engine": 19.0,
                "inference": 18.0,
            }  # a sender's clock ahead
        writer.append(envelope("frames", seq, frames), _at(seq + 0.9))
    writer.append(
        envelope(
            "events",
            1,
            [
                {
                    "type": "event",
                    "ts": _t(2.1),
                    "trigger": "crossing-5e6f7a8b",
                    "event_id": "e1",
                    "values": {"line_events:m0:in": 1},
                    "source": "local",
                    "condition": True,
                },
                {
                    "type": "capture",
                    "ts_ns": 1_795_968_002_200_000_000,
                    "event_id": "e1",
                    "ok": True,
                },
                {"type": "status", "ts": _t(2.3), "message": "an edge stream's state"},
            ],
        ),
        _at(2.5),
    )
    writer.append(
        envelope(
            "stats",
            1,
            [
                {
                    "type": "stats",
                    "ts_ns": int((BASE.timestamp() + 3) * 1e9),
                    "sources": [{"id": "local", "frames": 6}],
                }
            ],
        ),
        _at(3.1),
    )
    writer.close()
    return RunFolder(tmp_path / "run")


def _frames(page: dict) -> list[int]:
    return [r["frame"] for r in page["records"]]


def test_frames_oldest_first_page_by_page(folder: RunFolder) -> None:
    seen, cursor = [], None
    while True:
        page = read_page(folder, "frames", limit=4, cursor=cursor)
        RunLogPage.model_validate(page)
        seen += _frames(page)
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == list(range(2, 12))


def test_frames_newest_first_page_by_page(folder: RunFolder) -> None:
    first = read_page(folder, "frames", limit=3, order="desc")
    assert _frames(first) == [11, 10, 9]
    second = read_page(folder, "frames", limit=3, order="desc", cursor=first["next_cursor"])
    assert _frames(second) == [8, 7, 6]
    with pytest.raises(LocalInputError, match="pages the log desc, not asc"):
        read_page(folder, "frames", cursor=first["next_cursor"])
    with pytest.raises(LocalInputError, match="not made by this log"):
        decode_cursor("garbage", "asc")


def test_a_page_is_the_streams_summary_columns_and_with_full_its_whole_record(
    folder: RunFolder,
) -> None:
    lean = read_page(folder, "frames", limit=1)["records"][0]
    assert (
        lean["engine_run"] == "run-1"
        and lean["classes"] == ["car", "person"]
        and "pictograph" not in lean
    )
    full = read_page(folder, "frames", limit=1, full=True)["records"][0]
    assert full["pictograph"]["annotation_count"] == 2 and full["extra"] is None


def test_every_filter_the_clouds_sql_applies(folder: RunFolder) -> None:
    def frames(**kw: object) -> list[int]:
        return _frames(read_page(folder, "frames", limit=200, filters=filters_for(**kw)))  # type: ignore[arg-type]

    assert frames(branch=True) == [3, 5, 7, 9, 11]
    assert frames(branch=False) == [2, 4, 6, 8, 10]
    assert frames(class_name="person") == list(range(2, 12))
    assert frames(class_name="bus") == []
    assert frames(track_id="7") == list(range(2, 12))
    assert frames(min_confidence=0.95) == []
    assert frames(min_confidence=0.9) == list(range(2, 12))
    assert frames(source="elsewhere") == []
    assert frames(every=4) == [4, 8]
    assert frames(since=BASE + dt.timedelta(seconds=2), until=BASE + dt.timedelta(seconds=3)) == [
        4,
        5,
        6,
    ]
    events = read_page(folder, "events", limit=200)["records"]
    assert [r["type"] for r in events] == [
        "event",
        "capture",
    ]  # an edge stream's state is not an engine's
    assert [
        r["type"]
        for r in read_page(folder, "events", filters=filters_for(event_type="capture"))["records"]
    ] == ["capture"]
    one = read_page(folder, "events", filters=filters_for(trigger="crossing-5e6f7a8b"))["records"]
    assert [r["event_id"] for r in one] == ["e1"]
    assert len(read_page(folder, "stats", filters=filters_for(source="local"))["records"]) == 1
    assert read_page(folder, "stats", filters=filters_for(source="other"))["records"] == []


def test_one_record_by_its_identity_reads_its_batch_alone(folder: RunFolder) -> None:
    page = read_page(
        folder, "frames", full=True, filters=filters_for(engine_run="run-1", seq=3, record_index=1)
    )
    assert (
        _frames(page) == [7] and page["records"][0]["pictograph"]["image"] == "local-000000007.jpg"
    )
    assert (
        read_page(folder, "frames", filters=filters_for(engine_run="other", seq=3, record_index=1))[
            "records"
        ]
        == []
    )
    with pytest.raises(LocalInputError, match="name one record together"):
        filters_for(engine_run="run-1", seq=3)


def test_an_events_page_is_named_and_others_are_not(folder: RunFolder) -> None:
    names = LogNames.of(
        [
            {
                "trigger": "crossing-5e6f7a8b",
                "name": "Crossing · Gate",
                "kind": "crossing",
                "measure": "m0",
            }
        ],
        [{"id": "m0", "name": "Gate"}],
    )
    page = run_log_page(folder, stream="events", names=names)
    assert page["event_names"] == {
        "crossing-5e6f7a8b": {"name": "Crossing · Gate", "kind": "crossing"}
    }
    assert (
        page["records"][0]["values_text"] == "1 crossed in"
    )  # its own measure is left to its name
    assert page["records"][1]["values_text"] is None
    frames = run_log_page(folder, stream="frames", limit=1)
    assert frames["event_names"] == {} and frames["log_frames"] is True
    RunLogPage.model_validate(page)


def test_a_stream_or_an_order_it_does_not_know_is_refused(folder: RunFolder) -> None:
    with pytest.raises(LocalInputError, match="stream must be one of"):
        read_page(folder, "logs")
    with pytest.raises(LocalInputError, match="asc or desc"):
        read_page(folder, "frames", order="up")


def test_the_summary_counts_as_the_clouds_sql_counts(folder: RunFolder) -> None:
    summary = read_summary(folder)
    RunLogSummary.model_validate(summary)
    assert summary["streams"]["frames"]["count"] == 10
    assert summary["streams"]["frames"]["condition"] == {"passed": 5, "failed": 5}
    assert summary["streams"]["events"]["count"] == 2  # the status row is not counted
    assert summary["streams"]["events"]["condition"] == {"passed": 1, "failed": 0}
    assert summary["streams"]["stats"] == {
        "count": 1,
        "first_ts": "2026-11-29T16:00:03.000000Z",
        "last_ts": "2026-11-29T16:00:03.000000Z",
        "condition": None,
    }
    assert summary["streams"]["frames"]["first_ts"] == "2026-11-29T16:00:01.000000Z"
    latency = summary["latency"]
    assert (
        latency["frames"] == 9 and latency["skewed"] == 1
    )  # the total smaller than the engine's part
    assert latency["engine_avg_ms"] == 19.0
    totals = sorted(20.0 + f for f in range(2, 12) if f != 6)
    assert latency["avg_ms"] == round(sum(totals) / len(totals), 1), "the mean is exact"
    # the buckets of the nearest-rank values (the 5th and 9th of 9: 27 and 31 ms), said as their middles - the engines'
    # histogram, within half a percent of each
    assert totals[4] == 27.0 and totals[8] == 31.0
    assert latency["p50_ms"] == round(_middle(totals[4]), 1) == 27.1
    assert latency["p90_ms"] == round(_middle(totals[8]), 1) == 30.9
    state = SummaryState()
    assert read_summary(folder, state) == summary and state.read == 7
    assert read_summary(folder, state) == summary  # the second read reads no batch again


def _middle(ms: float) -> float:
    return LatencyHistogram.middle(LatencyHistogram.bucket(ms))


def test_an_empty_run_summarises_to_nothing(tmp_path: Path) -> None:
    RunWriter(tmp_path / "run").close()
    summary = read_summary(RunFolder(tmp_path / "run"))
    assert summary["latency"] is None and all(s["count"] == 0 for s in summary["streams"].values())


# ------------------------------------------------------------------------------------------------- the latency histogram
# LOCKSTEP the engines' histograms: the cases the silicon engine's LatencyHistogramTests and the CUDA engine's
# test_session hold theirs to, worked out apart from the code.


def test_a_runs_percentiles_are_the_middles_of_the_buckets_holding_their_ranks() -> None:
    h = LatencyHistogram()
    for ms in range(1, 1001):
        h.add(float(ms))
    # rank ceil(p / 100 x 1000): the 500th value (500 ms) is in bucket 1087, the 900th in 1146, the 990th in 1156
    assert LatencyHistogram.bucket(500) == 1087 and LatencyHistogram.bucket(900) == 1146
    assert LatencyHistogram.bucket(990) == 1156
    assert [round(h.percentile(p) or 0, 1) for p in (50, 90, 99)] == [500.6, 900.4, 994.6]
    assert h.count == 1000 and h.least == 1 and h.most == 1000 and h.mean == 500.5
    assert len(h.counts) == HISTOGRAM_BUCKETS == 1600


def test_a_rank_is_the_ceiling_of_its_share_never_below_the_first() -> None:
    h = LatencyHistogram()
    for ms in (100.0, 3.0, 4.0):
        h.add(ms)
    # p50 of three: rank ceil(1.5) = 2, the 4 ms; p90 and p99: rank 3, the 100 ms (its bucket's middle, 99.9)
    assert [round(h.percentile(p) or 0, 1) for p in (50, 90, 99)] == [4.0, 99.9, 99.9]
    assert h.percentile(0) == _middle(3), "rank 1 at least"
    one = LatencyHistogram()
    one.add(5.0)
    assert round(one.percentile(50) or 0, 1) == 5.0 and LatencyHistogram().percentile(50) is None


def test_each_bucket_holds_its_own_edge_and_the_ends_hold_everything_past_them() -> None:
    assert [LatencyHistogram.bucket(v) for v in (0.0, 0.004, -3.0, math.nan, 0.01)] == [0] * 5
    assert LatencyHistogram.bucket(1e9) == 1599 and LatencyHistogram.bucket(math.inf) == 1599
    for i in (1, 2, 462, 463, 1000, 1598, 1599):
        edge = LatencyHistogram.lower(i)
        assert LatencyHistogram.bucket(edge) == i, f"bucket {i} begins at its own edge"
        assert LatencyHistogram.bucket(math.nextafter(edge, 0)) == i - 1, (
            "the value below it: the bucket before"
        )
    assert abs(LatencyHistogram.middle(462) - 0.01 * 1.01**462.5) < 1e-12
    assert abs(LatencyHistogram.lower(1600) - 82_072.57) < 0.01, "bucket 1599 ends past 82 s"
    none = LatencyHistogram()
    none.add(math.nan)
    none.add(math.inf)
    assert none.count == 0, "what is no number of milliseconds is not counted"


# ------------------------------------------------------------------------------------------------- a long running run


def _frames_batch(seq: int, per_batch: int = 30) -> tuple[dict, str]:
    frames = [
        frame_record(seq * per_batch + k, _t(seq + k / per_batch), condition=bool(k % 2))
        for k in range(per_batch)
    ]
    return envelope("frames", seq, frames), _at(seq + 1)


def test_a_running_runs_next_summary_reads_only_its_new_batches_and_keeps_nothing_a_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The summary kept between requests reads each batch once - a running run's next summary only the batches written
    since - and what it keeps is counts and a fixed histogram: within the histogram's 1,600 buckets however long the
    run, never a value a frame (each frame's latency, kept, was 2.7 GB for a week at 30 a second)."""
    inflated: list[int] = []
    real = RunFolder.envelope

    def counting(self: RunFolder, entry: Any, **kw: Any) -> Any:
        inflated.append(entry.seq)
        return real(self, entry, **kw)

    monkeypatch.setattr(RunFolder, "envelope", counting)
    writer = RunWriter(tmp_path / "run")
    for seq in range(1, 101):
        writer.append(*_frames_batch(seq))
    folder, state = RunFolder(tmp_path / "run"), SummaryState()
    first = read_summary(folder, state)
    assert len(inflated) == 100 and first["streams"]["frames"]["count"] == 3000
    for seq in range(101, 401):
        writer.append(*_frames_batch(seq))
    later = read_summary(folder, state)
    assert inflated[100:] == list(range(101, 401)), "only the batches written since"
    assert later["streams"]["frames"]["count"] == 12000
    assert later["streams"]["frames"]["condition"] == {"passed": 6000, "failed": 6000}
    assert later["latency"]["frames"] == 12000 and later["latency"]["skewed"] == 0
    # 12,000 latencies, from 20 ms to 12 s: a count in each bucket they reach, nothing else
    assert sum(state.totals.counts) == 12000 and len(state.totals.counts) == HISTOGRAM_BUCKETS
    assert _kept_size(state) < 64 << 10, "the histogram's room, never a value a frame"
    # the same summary as one read of the whole run, and one that is handed another run's state starts again
    assert read_summary(RunFolder(tmp_path / "run")) == later
    other = tmp_path / "other"
    RunWriter(other).close()
    assert read_summary(RunFolder(other), state)["latency"] is None and state.read == 0


def _kept_size(state: SummaryState) -> int:
    """The bytes a summary state holds: its own fields, their containers and what is in them."""
    seen: set[int] = set()

    def size(value: Any) -> int:
        if id(value) in seen or isinstance(value, threading.Lock().__class__):
            return 0
        seen.add(id(value))
        total = sys.getsizeof(value)
        if isinstance(value, dict):
            total += sum(size(k) + size(v) for k, v in value.items())
        elif isinstance(value, list | tuple | set):
            total += sum(size(v) for v in value)
        elif isinstance(value, LatencyHistogram):
            total += sum(size(getattr(value, s)) for s in LatencyHistogram.__slots__)
        return total

    return sum(size(getattr(state, f)) for f in vars(state))
