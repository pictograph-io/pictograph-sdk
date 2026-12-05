"""A long run's batch index, as the hub keeps it between requests: bounded per batch, and read the same.

A deployment runs for weeks: a week at 30 frames a second writes 1.2 million batches (a frames and a stats batch each
second, an events batch now and then), and the hub keeps a few runs' indexes in memory (``_hub.RUNS_KEPT``). Each batch
was a ``BatchEntry`` kept, 340 bytes (417 MB for that week); the index is now columns, a few bytes a batch. Here a run
of 201,667 batches - 100,000 seconds of them, the engines' own lines - whose oldest segments the log budget pruned (the
last two minutes are on disk) is read through the public readers: what the folder keeps is measured with tracemalloc,
and each page and the summary answer as a run holding only the batches on disk answers (a pruned batch has no rows).
"""

from __future__ import annotations

import datetime as dt
import functools
import gc
import json
import shutil
import tracemalloc
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from pictograph.local import RunFolder
from pictograph.local._records import Context, decode_cursor, query_of, read_page as read_records
from pictograph.local._runlog import filters_for, read_summary, run_log_page
from tests.unit.local.helpers import frame_record
from tests.unit.local.logwriter import NEWLINE, envelope, member

#: Seconds of the run: a frames and a stats batch each, an events batch each minute.
SECONDS = 100_000
#: The last seconds whose batches are on disk; every one before them was pruned.
TAIL = 120
START = dt.datetime(2026, 11, 22, tzinfo=dt.timezone.utc)
#: The most a batch may keep in memory, in bytes (the columns take 33; a BatchEntry kept took 340).
BOUND = 48
CTX = Context(deployment="street", model_version=3, model_precision="fp16")


@functools.cache
def _date(day: int) -> str:
    return (START + dt.timedelta(days=day)).strftime("%Y-%m-%d")


def _at(k: int, ms: int) -> str:
    """Second ``k`` of the run and ``ms`` milliseconds as the engines write a batch's time (ISO 8601, UTC, to the
    millisecond), made of its day's text: 200,000 lines are written in a moment."""
    day, second = divmod(k, 86_400)
    return f"{_date(day)}T{second // 3600:02d}:{second // 60 % 60:02d}:{second % 60:02d}.{ms:03d}Z"


def _ts(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


#: A line of batches.jsonl as the engines write it (its keys sorted, no spaces).
_LINE = '{"at":"%s","bytes":%d,"offset":%d,"records":%d,"segment":"%s","seq":%d,"stream":"%s"}\n'


def _line(
    stream: str, segment: str, offset: int, size: int, seq: int, records: int, at: str
) -> str:
    return _LINE % (at, size, offset, records, segment, seq, stream)


def _batch(stream: str, seq: int, k: int) -> dict[str, Any]:
    """Second ``k``'s batch of ``stream`` (an events batch: its minute's)."""
    t = START + dt.timedelta(seconds=k)
    if stream == "frames":
        return envelope(
            "frames",
            seq,
            [
                frame_record(
                    2 * k + j, _ts(t + dt.timedelta(milliseconds=500 * j)), condition=bool(j)
                )
                for j in range(2)
            ],
        )
    if stream == "stats":
        ns = int(t.timestamp() * 1e9) + 900_000_000
        return envelope(
            "stats",
            seq,
            [{"type": "stats", "ts_ns": ns, "sources": [{"id": "local", "frames": 2 * k}]}],
        )
    return envelope(
        "events",
        seq,
        [
            {
                "type": "event",
                "ts": _ts(t + dt.timedelta(milliseconds=300)),
                "trigger": "crossing-5e6f7a8b",
                "event_id": f"e{seq}",
                "values": {"line_events:m0:in": 1},
                "source": "local",
                "condition": True,
            },
            {
                "type": "capture",
                "ts_ns": int(t.timestamp() * 1e9) + 400_000_000,
                "event_id": f"e{seq}",
                "ok": True,
            },
        ],
    )


@dataclass
class LongRun:
    folder: RunFolder  # its index read once, under tracemalloc
    kept: int  # the bytes the folder kept of its index (and a page's batches in the cache)
    batches: int
    short: RunFolder  # the same run, only its batches on disk
    tail_start: dt.datetime


def _write(root: Path) -> tuple[Path, Path, int]:
    """The long run's folder (every batch's line, the pruned ones' segments gone) and the short one's (the batches on
    disk alone): the same segments, the same lines for them."""
    long_dir, short_dir = root / "1795392000-aaaaaaaa", root / "1795392000-bbbbbbbb"
    long_dir.mkdir(parents=True)
    short_dir.mkdir(parents=True)
    seq = {"frames": 0, "stats": 0, "events": 0}
    pruned_offset = {"frames": 0, "stats": 0, "events": 0}
    tail_bytes: dict[str, bytearray] = {s: bytearray() for s in seq}
    head: list[str] = []
    tail: list[str] = []
    for k in range(SECONDS):
        streams = ("frames", "stats", "events") if k % 60 == 0 else ("frames", "stats")
        for stream, ms in zip(streams, (900, 950, 970), strict=False):
            seq[stream] += 1
            at = _at(k, ms)
            records = 1 if stream == "stats" else 2
            if k < SECONDS - TAIL:
                segment = f"{stream}-000001.json.gz"  # pruned: not on disk
                head.append(
                    _line(stream, segment, pruned_offset[stream], 500, seq[stream], records, at)
                )
                pruned_offset[stream] += 500 + len(NEWLINE)
                continue
            body = member(
                json.dumps(_batch(stream, seq[stream], k), separators=(",", ":")).encode()
            )
            segment = f"{stream}-000002.json.gz"
            tail.append(
                _line(stream, segment, len(tail_bytes[stream]), len(body), seq[stream], records, at)
            )
            tail_bytes[stream] += body + NEWLINE
    for folder in (long_dir, short_dir):
        for stream, data in tail_bytes.items():
            (folder / f"{stream}-000002.json.gz").write_bytes(bytes(data))
    (long_dir / "batches.jsonl").write_text("".join(head) + "".join(tail))
    (short_dir / "batches.jsonl").write_text("".join(tail))
    return long_dir, short_dir, len(head) + len(tail)


@pytest.fixture(scope="module")
def long_run(tmp_path_factory: pytest.TempPathFactory) -> Iterator[LongRun]:
    root = tmp_path_factory.mktemp("long")
    long_dir, short_dir, batches = _write(root)
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        folder = RunFolder(long_dir)
        # the hub's first page of a run: its index read and kept by the folder
        first = run_log_page(folder, stream="frames", order="desc", limit=50)
        del first
        gc.collect()
        kept = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    yield LongRun(
        folder, kept, batches, RunFolder(short_dir), START + dt.timedelta(seconds=SECONDS - TAIL)
    )
    shutil.rmtree(root, ignore_errors=True)


def test_a_long_runs_index_keeps_a_few_bytes_a_batch(long_run: LongRun) -> None:
    """The index the hub keeps for a run is bounded per batch: 201,667 batches in a few megabytes (each batch kept as
    a BatchEntry was 340 bytes - 68 MB here, 417 MB for a week)."""
    assert long_run.batches >= 200_000
    per_batch = long_run.kept / long_run.batches
    assert per_batch < BOUND, (
        f"the index keeps {per_batch:.0f} bytes a batch ({long_run.kept / 1e6:.1f} MB for {long_run.batches} "
        f"batches; a week's 1.2 million at this rate: {per_batch * 1.2:.0f} MB)"
    )


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_a_long_runs_pages_answer_as_its_batches_on_disk_do(long_run: LongRun) -> None:
    """Each page of the long run - newest first and a page turn, from a window, an events and a stats page, one record
    by its identity, the ONE record shape - is the page a run of only its readable batches answers."""
    long, short, since = long_run.folder, long_run.short, long_run.tail_start
    newest = run_log_page(long, stream="frames", order="desc", limit=50)
    assert [r["frame"] for r in newest["records"][:3]] == [
        2 * SECONDS - 1,
        2 * SECONDS - 2,
        2 * SECONDS - 3,
    ]
    pages = [
        {"stream": "frames", "order": "desc", "limit": 50},
        {"stream": "frames", "order": "asc", "limit": 50, "filters": filters_for(since=since)},
        {"stream": "events", "order": "asc", "limit": 50, "filters": filters_for(since=since)},
        {"stream": "stats", "order": "desc", "limit": 7},
        {
            "stream": "frames",
            "full": True,
            "filters": filters_for(engine_run="run-1", seq=SECONDS - 3, record_index=1),
        },
    ]
    for kw in pages:
        cursor = None
        for _turn in range(2):
            a = run_log_page(long, cursor=cursor, **kw)
            b = run_log_page(short, cursor=cursor, **kw)
            assert a["records"] and _same(a, b), kw
            cursor = a["next_cursor"]
            if cursor is None:
                break
    q = query_of(since=_ts(since), limit=100)
    for _turn in range(2):
        a, b = read_records(long, q, CTX), read_records(short, q, CTX)
        assert a["records"] and _same(a, b)
        q = replace(q, cursor=decode_cursor(a["next_cursor"]))


def test_a_long_runs_summary_answers_as_its_batches_on_disk_do(long_run: LongRun) -> None:
    """The summary reads every batch of the long run once (a pruned one has no rows) and answers as the short run."""
    found = read_summary(long_run.folder)
    assert found == read_summary(long_run.short)
    assert (
        found["streams"]["frames"]["count"] == 2 * TAIL and found["latency"]["frames"] == 2 * TAIL
    )


def test_a_page_makes_an_entry_of_only_the_batches_it_reads(
    long_run: LongRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A page bisects a stream's batches by time and makes a BatchEntry of only those it reads - never of the run's
    other 200,000 - so a page of a long run takes no longer than one of a short run."""
    from pictograph.local import _logfiles

    made: list[int] = []
    real = _logfiles._Columns.entry

    def counting(self: Any, i: int) -> Any:
        made.append(i)
        return real(self, i)

    monkeypatch.setattr(_logfiles._Columns, "entry", counting)
    since = long_run.tail_start
    run_log_page(long_run.folder, stream="frames", order="desc", limit=50)
    run_log_page(
        long_run.folder, stream="frames", order="asc", limit=50, filters=filters_for(since=since)
    )
    run_log_page(long_run.folder, stream="stats", order="desc", limit=7)
    read_records(long_run.folder, query_of(since=_ts(since), limit=100), CTX)
    assert 0 < len(made) < 200, f"{len(made)} batches made entries for four pages"
