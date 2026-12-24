"""A run's log on disk (``RunFolder``) and its rows (``rows_of_batch``, the ingest's rows): read as the engine writes
it - a batch by its own gzip member, never a scan - and refused where the cloud log refuses."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import pytest

from pictograph.local import _logfiles
from pictograph.local._logfiles import (
    BatchIndex,
    RunFolder,
    SeqSet,
    inflate_member,
    parse_envelope,
    run_folders,
)
from pictograph.local._rows import (
    BatchRefusedError,
    check_envelope,
    frame_extra,
    parse_iso,
    record_columns,
    rows_of_batch,
    ts_iso,
)
from tests.unit.local.helpers import frame_record
from tests.unit.local.logwriter import RunWriter, envelope

AT = "2026-11-29T16:00:01.500Z"


# ------------------------------------------------------------------------------------------------------- the rows


def test_a_records_time_is_its_own_else_its_ts_ns_else_its_arrival() -> None:
    assert ts_iso({"ts": "2026-11-29T16:00:00.25Z"}, AT) == (
        "2026-11-29T16:00:00.250000+00:00",
        None,
    )
    ns = 1_795_968_000_123_456_789
    t, flagged = ts_iso({"ts_ns": ns}, AT)
    assert t.startswith("2026-") and flagged is None
    assert ts_iso({}, AT) == (AT, True)
    assert ts_iso({"ts": "not a time"}, AT) == (AT, True)
    # A clock more than an hour ahead of the arrival is wrong: the arrival, flagged.
    assert ts_iso({"ts": "2026-11-29T18:00:00Z"}, AT) == (AT, True)
    assert ts_iso({"ts": "2026-11-29T16:59:00Z"}, AT)[1] is None
    assert ts_iso({"ts_ns": True}, AT) == (AT, True)


def test_a_frames_derived_columns_are_its_records() -> None:
    rec = frame_record(3, "2026-11-29T16:00:00Z", tag_confidences={"bus": 0.97})
    rec["pictograph"]["image_tags"] = ["bus", 7]
    cols = record_columns(rec)
    assert cols["classes"] == ["car", "person", "bus"]
    assert cols["track_ids"] == ["7"]
    assert cols["min_confidence"] == 0.4 and cols["max_confidence"] == 0.97
    assert cols["image_tags"] == ["bus"]
    assert cols["pictograph"] is rec["pictograph"]
    assert record_columns({"type": "frame"})["classes"] == []


def test_a_frame_keeps_what_no_column_holds_in_extra() -> None:
    rec = frame_record(1, "2026-11-29T16:00:00Z", wobble=1)
    assert frame_extra(rec, None) == {"wobble": 1}
    assert frame_extra(rec, True)["ts"] == rec["ts"]
    assert frame_extra({**rec, "engine": "other"}, None) == {"engine": "other", "wobble": 1}
    assert "latency_ms" in frame_extra({**rec, "latency_ms": {"total": "x"}}, None)


def test_every_record_is_a_row_of_its_table_with_its_identity() -> None:
    env = envelope(
        "events",
        4,
        [
            {
                "type": "event",
                "ts": "2026-11-29T16:00:00Z",
                "values": {"class_count:car": 2},
                "captures": {"snapshots": ["a/b.jpg"]},
                "trigger": "appearance-1a2b3c4d",
                "ok": "no",
            },
            {
                "type": "capture_uploaded",
                "ts_ns": 1_795_968_000_000_000_000,
                "ok": True,
                "bytes": 9,
            },
            {"type": "brand-new", "ts": "2026-11-29T16:00:00Z"},
        ],
    )
    rows = rows_of_batch(env, AT)
    assert [(r["table"], r["seq"], r["record_index"], r["stream"]) for r in rows] == [
        ("events", 4, 0, "events"),
        ("events", 4, 1, "events"),
        ("events", 4, 2, "events"),
    ]
    assert rows[0]["rule_values"] == {"class_count:car": 2}
    assert rows[0]["capture_ok"] is None and rows[1]["capture_ok"] is True
    assert rows[1]["capture_bytes"] == 9
    assert rows[2]["message"]["type"] == "brand-new"
    assert all(r["ingested_at"] == AT and r["engine_version"] == "0.1.0" for r in rows)


def test_a_stats_record_keeps_its_sources_and_its_whole_message() -> None:
    rows = rows_of_batch(
        envelope("stats", 1, [{"type": "stats", "ts_ns": 1, "sources": [{"id": "x"}]}]), AT
    )
    assert rows[0]["table"] == "stats" and rows[0]["sources"] == [{"id": "x"}]
    # One nanosecond after 1970 is a time, and never ahead of its arrival: kept as it is, as the ingest keeps it.
    assert rows[0]["ts"].startswith("1970-01-01T00:00:00") and rows[0]["clock_suspect"] is None
    assert rows[0]["message"]["type"] == "stats"
    assert (
        rows_of_batch(envelope("stats", 1, [{"type": "stats", "sources": "no"}]), AT)[0]["sources"]
        is None
    )


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"schema": 2}, "schema"),
        ({"session": ""}, "session"),
        ({"stream": "logs"}, "stream"),
        ({"seq": 0}, "seq"),
        ({"seq": True}, "seq"),
        ({"records": []}, "records"),
    ],
)
def test_an_envelope_the_ingest_refuses_is_refused(change: dict, why: str) -> None:
    env = {**envelope("frames", 1, [frame_record(0, "2026-11-29T16:00:00Z")]), **change}
    assert why in (check_envelope(env) or "")
    with pytest.raises(BatchRefusedError):
        rows_of_batch(env, AT)


def test_a_record_without_a_type_refuses_its_batch() -> None:
    with pytest.raises(BatchRefusedError, match="record 1"):
        rows_of_batch(
            envelope("frames", 1, [frame_record(0, "2026-11-29T16:00:00Z"), {"frame": 1}]), AT
        )
    assert check_envelope([1]) == "the batch is not a JSON object"


# ------------------------------------------------------------------------------------------------------- the folder


def _write(folder: Path, n: int = 3) -> RunWriter:
    writer = RunWriter(folder)
    for seq in range(1, n + 1):
        writer.append(
            envelope("frames", seq, [frame_record(seq, f"2026-11-29T16:00:0{seq}Z")]),
            f"2026-11-29T16:00:0{seq}.5Z",
        )
    return writer


def test_a_batch_is_read_by_seeking_to_its_own_member(tmp_path: Path) -> None:
    _write(tmp_path / "run").close()
    folder = RunFolder(tmp_path / "run")
    entries = folder.batches()
    assert [e.seq for e in entries] == [1, 2, 3] and entries[1].offset > 0
    envelope_two = folder.envelope(entries[1])
    assert envelope_two is not None and envelope_two["records"][0]["frame"] == 2
    assert [r["frame"] for r in folder.iter_rows()] == [1, 2, 3]
    # The segment is one member a batch, each followed by a member of "\n": gzip -dc reads JSON Lines.
    lines = gzip.decompress((tmp_path / "run" / "frames-000001.json.gz").read_bytes()).splitlines()
    assert [json.loads(x)["seq"] for x in lines] == [1, 2, 3]


def test_the_index_is_read_as_it_grows_one_line_at_a_time(tmp_path: Path) -> None:
    writer = _write(tmp_path / "run", 1)
    folder = RunFolder(tmp_path / "run")
    assert len(folder.batches()) == 1
    index = tmp_path / "run" / "batches.jsonl"
    whole = index.read_bytes()
    writer.append(envelope("frames", 2, [frame_record(2, "2026-11-29T16:00:02Z")]))
    line = index.read_bytes()[len(whole) :]
    index.write_bytes(whole + line[:20])  # a line still being written
    assert len(folder.batches()) == 1
    index.write_bytes(whole + line)
    assert [e.seq for e in folder.batches()] == [1, 2]


def test_a_batch_named_twice_or_wrongly_is_read_once_or_not_at_all(tmp_path: Path) -> None:
    _write(tmp_path / "run", 1).close()
    index = tmp_path / "run" / "batches.jsonl"
    first = index.read_text()
    bad = [
        "not json",
        json.dumps(
            {
                "stream": "logs",
                "segment": "x",
                "offset": 0,
                "bytes": 1,
                "seq": 9,
                "records": 1,
                "at": AT,
            }
        ),
        json.dumps(
            {
                "stream": "frames",
                "segment": "../x",
                "offset": 0,
                "bytes": 1,
                "seq": 9,
                "records": 1,
                "at": AT,
            }
        ),
        json.dumps(
            {
                "stream": "frames",
                "segment": "x",
                "offset": -1,
                "bytes": 1,
                "seq": 9,
                "records": 1,
                "at": AT,
            }
        ),
        "[1, 2]",
        "",
    ]
    index.write_text(first + first + "\n".join(bad) + "\n")
    assert [e.seq for e in RunFolder(tmp_path / "run").batches()] == [1]


def test_a_pruned_segment_or_a_torn_member_is_skipped_and_counted(tmp_path: Path) -> None:
    _write(tmp_path / "run").close()
    folder = RunFolder(tmp_path / "run")
    entries = folder.batches()
    segment = tmp_path / "run" / entries[0].segment
    data = bytearray(segment.read_bytes())
    data[entries[1].offset + 12] ^= 0xFF  # one byte of the second member torn
    segment.write_bytes(bytes(data))
    rows = list(RunFolder(tmp_path / "run").iter_rows())
    assert [r["frame"] for r in rows] in ([1, 3], [1, 2, 3])
    segment.unlink()  # the log budget pruned it
    gone = RunFolder(tmp_path / "run")
    assert list(gone.iter_rows()) == [] and gone.unreadable == 3
    assert not gone.segment_exists(entries[0])


def test_a_batch_the_cloud_would_refuse_is_not_read(tmp_path: Path) -> None:
    writer = RunWriter(tmp_path / "run")
    good = envelope("frames", 1, [frame_record(1, "2026-11-29T16:00:01Z")])
    writer.append(good, AT)
    writer.append(
        envelope("frames", 2, []), AT, raw=b'{"schema": 1, "seq": 2, "stream": "frames", "x": NaN}'
    )
    writer.append(
        envelope("frames", 3, []),
        AT,
        raw=b'{"schema":1,"session":"s","run":"r","stream":"frames","seq":3,'
        b'"records":[{"type":"frame","pts":1e999}]}',
    )
    writer.append(envelope("frames", 4, []), AT, raw=b"[1]")
    writer.close()
    folder = RunFolder(tmp_path / "run")
    assert [r["seq"] for r in folder.iter_rows()] == [1]
    assert folder.unreadable == 3


def test_parse_envelope_refuses_constants_and_infinities() -> None:
    assert parse_envelope(b'{"a": 1}') == {"a": 1}
    assert parse_envelope(b'{"a": NaN}') is None
    assert parse_envelope(b'{"a": 1e999}') is None
    assert parse_envelope(b'{"a": 1e300}') == {"a": 1e300}
    assert parse_envelope(b"[]") is None
    assert inflate_member(b"not gzip") is None
    assert inflate_member(gzip.compress(b"x") + b"more") is None


def test_summary_index_and_runs_newest_first(tmp_path: Path) -> None:
    logs = tmp_path / "logs"
    _write(logs / "a").close({"run": "a", "started_at": "2026-11-29T16:00:00Z"})
    _write(logs / "b").close({"run": "b", "started_at": "2026-11-29T17:00:00Z"})
    time.sleep(0.01)
    _write(logs / "c", 1)  # running: no summary yet, made last
    (logs / ".hidden").mkdir()
    (logs / "empty").mkdir()
    found = run_folders(logs)
    assert [f.id for f in found] == ["c", "b", "a"]
    assert found[1].summary() == {**json.loads((logs / "b" / "run.json").read_text())}
    assert found[1].ended and not found[0].ended
    assert found[1].index()["batches"] == {"frames": 3}
    assert found[0].summary() is None and found[0].index() is None
    assert run_folders(tmp_path / "nothing") == []
    assert "RunFolder(" in repr(found[0])


# ------------------------------------------------------------------------------------------------------- the index


def test_the_index_is_read_once_as_it_grows_and_counted_without_keeping_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each line of batches.jsonl is read once, however often it is asked: the next read starts where the last
    stopped, a line still being written waits, a batch named twice counts once - and what the run has logged is
    counted as it is read (the runs route's account), the same as the engine's own index.json says."""
    parsed: list[int] = []
    real = _logfiles._entry

    def counting(raw: object, line: int, names: object = None) -> object:
        parsed.append(line)
        return real(raw, line, names)  # type: ignore[arg-type]

    monkeypatch.setattr(_logfiles, "_entry", counting)
    writer = _write(tmp_path / "run", 3)
    index = BatchIndex(tmp_path / "run" / "batches.jsonl")
    taken: list[int] = []
    assert index.read(lambda e: taken.append(e.seq)) == 3 and taken == [1, 2, 3]
    assert index.read() == 0 and len(parsed) == 3, "nothing new: no line read again"
    writer.append(envelope("events", 1, [{"type": "event", "ts": AT}]), "2026-11-29T16:00:09.000Z")
    writer.append(envelope("frames", 4, [frame_record(4, "2026-11-29T16:00:04Z")]), AT)
    lines = (tmp_path / "run" / "batches.jsonl").read_bytes().splitlines(keepends=True)
    with (tmp_path / "run" / "batches.jsonl").open("ab") as fh:
        fh.write(lines[0] + lines[-1][:30])  # batch 1 named again, and a line still being written
    assert index.read() == 2 and len(parsed) == 6 and index.taken == 5
    writer.close()
    written = json.loads((tmp_path / "run" / "index.json").read_text())
    account = index.account()
    assert {k: account[k] for k in ("batches", "records", "segments")} == {
        k: written[k] for k in ("batches", "records", "segments")
    }
    assert account["bytes"] == sum(e.bytes for e in RunFolder(tmp_path / "run").batches())
    assert index.last == parse_iso("2026-11-29T16:00:09.000Z"), "the newest batch's time"


def test_a_batch_entry_carries_its_time_read_once(tmp_path: Path) -> None:
    _write(tmp_path / "run", 2).close()
    entries = RunFolder(tmp_path / "run").batches()
    assert entries[0].at_time == parse_iso(entries[0].at) and entries[0].when is not None
    assert RunFolder(tmp_path / "run").batches(1) == entries[1:]
    assert entries[0].stream is entries[1].stream and entries[0].segment is entries[1].segment, (
        "a name a million lines repeat is one object"
    )


#: Times a line may say, each kept exactly: the engines' own form (said again from the time kept), and every other
#: (kept as written): a part of a millisecond, a short fraction, an offset, no zone, before 1970, the last year a time
#: can say, and texts that are no time at all - empty, garbled, not ASCII, a lone surrogate.
ODD_TIMES = [
    "2026-11-29T16:00:01.500Z",
    "2026-11-29T16:00:01.123456Z",
    "2026-11-29T16:00:01.5Z",
    "2026-11-29T17:00:01.500+01:00",
    "2026-11-29T16:00:01.500",
    "2026-11-29T16:00:01.500+00:00",
    "1969-12-31T23:59:59.999Z",
    "9999-12-31T23:59:59.999Z",
    "0001-01-01T00:00:00.000Z",
    "",
    "not a time",
    "\u00e9t\u00e9 2026",
    "\ud800",
    "2026-11-29T16:00:02.000Z",
]


def test_every_batch_reads_back_as_its_line_named_it(tmp_path: Path) -> None:
    """The index is kept as columns: every batch made again from them is the entry its line names - its time
    whatever its text, a number past four bytes or past 64 bits (its column widened), each stream's in order, all of
    them in the order they were written, a batch named twice once."""
    from pictograph.local._logfiles import entry_of

    folder = tmp_path / "run"
    folder.mkdir()
    lines = []
    streams = ("frames", "events", "stats")
    for n, at in enumerate(ODD_TIMES):
        lines.append(
            {
                "stream": streams[n % 3],
                "segment": f"{streams[n % 3]}-{1 + n // 6:06d}.json.gz",
                "offset": 1 << 33 if n == 4 else 100 * n,
                "bytes": (1 << 64) + 5 if n == 7 else 50 + n,
                "seq": (1 << 40) if n == 9 else n // 3 + 1,
                "records": n % 4,
                "at": at,
            }
        )
    lines.insert(5, dict(lines[2]))  # a batch named twice: the first line counts
    # JSON escapes what is not ASCII (a lone surrogate too), as the engines' lines would
    text = "".join(json.dumps(line) + "\n" for line in lines)
    (folder / "batches.jsonl").write_text(text, encoding="utf-8")
    expected, seen = [], set()
    for raw in text.encode().splitlines():
        entry = entry_of(raw, len(expected))
        if entry is not None and (entry.stream, entry.seq) not in seen:
            seen.add((entry.stream, entry.seq))
            expected.append(entry)
    assert len(expected) == len(ODD_TIMES)

    run = RunFolder(folder)
    got = run.batches()
    assert got == expected
    assert [(e.when, e.at_time) for e in got] == [(e.when, e.at_time) for e in expected]
    assert run.batches(5) == expected[5:] and run.batches(-2) == expected[-2:]
    snapshot = run.snapshot()
    assert len(snapshot) == len(expected)
    assert [e.line for e in snapshot.since(3)] == list(range(3, len(expected)))
    frames = snapshot.stream("frames")
    assert list(frames) == [e for e in expected if e.stream == "frames"]
    assert list(reversed(frames)) == list(frames)[::-1]
    assert frames[-1] == list(frames)[-1] and list(frames[1:3]) == list(frames)[1:3]
    with pytest.raises(IndexError):
        frames[len(frames)]
    assert [e.offset for e in snapshot.stream("events").numbered(2)] == [1 << 33]
    assert list(snapshot.stream("stats").numbered(99)) == []


def test_a_streams_batches_are_bisected_by_their_times_as_a_list_of_them_is(tmp_path: Path) -> None:
    """A stream's batches are found by time without making an entry of any: the place bisect gives on a list of their
    times, in the order they were written (out of order too: a clock set back), and none for a stream with a batch
    whose time is no time."""
    from bisect import bisect_left, bisect_right

    writer = RunWriter(tmp_path / "run")
    stamps = [3, 1, 4, 1, 5, 9, 2, 6]
    for seq, second in enumerate(stamps, start=1):
        writer.append(
            envelope("frames", seq, [frame_record(seq, "2026-11-29T16:00:00Z")]),
            f"2026-11-29T16:00:0{second}.250Z",
        )
    writer.append(envelope("frames", 99, [frame_record(99, "2026-11-29T16:00:00Z")]), "no time")
    frames = RunFolder(tmp_path / "run").snapshot().stream("frames")
    timed = frames[: len(stamps)]
    times = [t for t in (e.when for e in timed) if t is not None]
    assert len(times) == len(stamps) and timed.timed
    assert not frames.timed and not frames[3:].timed
    for second in range(11):
        t = parse_iso(f"2026-11-29T16:00:{second:02d}.250Z")
        assert t is not None
        assert timed.bisect_left(t) == bisect_left(times, t)
        assert timed.bisect_right(t) == bisect_right(times, t)
        assert timed[2:].bisect_left(t) == bisect_left(times[2:], t)


def test_a_streams_numbers_are_kept_as_spans_never_one_each() -> None:
    seen = SeqSet()
    assert [seen.add(n) for n in (1, 2, 3, 5, 4, 3, 9, 7, 8)] == [True] * 5 + [False] + [True] * 3
    assert seen.spans() == [[1, 5], [7, 9]]
    assert seen.add(6) and seen.spans() == [[1, 9]], "the gap filled: one span again"
    gaps = SeqSet()
    for n in (10, 1, 5, 2):
        gaps.add(n)
    assert gaps.spans() == [[1, 2], [5, 5], [10, 10]]
    restored = SeqSet.of([[1, 2], [5, 5], [10, 10]])
    assert restored is not None and restored.spans() == gaps.spans() and not restored.add(5)
    for bad in (
        [[5, 1]],
        [[1, 3], [4, 6]],
        [[1, 2], [2, 3]],
        [[1]],
        "1-9",
        [[True, 2]],
        [[3, 4], [1, 2]],
    ):
        assert SeqSet.of(bad) is None, bad
