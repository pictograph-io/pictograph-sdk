"""A local run's log in the cloud log's ONE record shape: the query a person writes, the cursor, the SQL's selection
(its edge cases beside the golden's), every record of a run, and a running run followed batch by batch."""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import replace
from pathlib import Path

import pytest

from pictograph.local import LocalInputError, RunFolder
from pictograph.local._records import (
    Context,
    Query,
    classes_of,
    decode_cursor,
    encode_cursor,
    follow_records,
    iter_records,
    kinds_of,
    page_answer,
    parse_duration,
    parse_time,
    query_of,
    read_page,
    records_of_row,
    selects,
    table_row,
    ts_text,
)
from pictograph.local._rows import rows_of_batch
from pictograph.models.live_log import LogRecord
from tests.unit.local.helpers import frame_record
from tests.unit.local.logwriter import RunWriter, envelope

NOW = dt.datetime(2026, 11, 29, 16, 30, tzinfo=dt.timezone.utc)
CTX = Context(deployment="street", model_version=3, model_precision="fp16")


def _row(record: dict, *, stream: str = "frames") -> dict:
    (row,) = rows_of_batch(envelope(stream, 1, [record]), "2026-11-29T16:00:01.000Z")
    return table_row(row)


# ------------------------------------------------------------------------------------------------------- the query


@pytest.mark.parametrize(
    ("text", "seconds"),
    [("10m", 600), ("1h30m", 5400), ("2d", 172800), ("250ms", 0.25), ("1 w", 604800)],
)
def test_a_duration_is_read_as_a_person_writes_it(text: str, seconds: float) -> None:
    assert parse_duration(text) == dt.timedelta(seconds=seconds)


@pytest.mark.parametrize("text", ["", "10", "m10", "1h-30m", "ten"])
def test_anything_else_is_not_a_duration(text: str) -> None:
    assert parse_duration(text) is None


def test_a_bound_is_now_a_duration_ago_or_an_iso_time() -> None:
    assert parse_time("now", now=NOW, what="until") == NOW
    assert parse_time("10m", now=NOW, what="since") == NOW - dt.timedelta(minutes=10)
    assert parse_time("2026-11-29T08:00:00-08:00", now=NOW, what="since") == dt.datetime(
        2026, 11, 29, 16, tzinfo=dt.timezone.utc
    )
    assert parse_time(None, now=NOW, what="since") is None
    assert (
        parse_time("2026-11-29T16:00:00", now=NOW, what="since").tzinfo is not None
    )  # no zone: UTC
    with pytest.raises(LocalInputError, match="`since` is `now`"):
        parse_time("yesterday", now=NOW, what="since")


def test_a_query_is_checked_and_every_refusal_names_what_to_change() -> None:
    q = query_of(kinds=["event,frame"], classes=["car", "car"], since="1h", until="now", now=NOW)
    assert q.kinds == ("frame", "event") and q.classes == ("car",)
    assert q.since == NOW - dt.timedelta(hours=1) and q.until == NOW
    assert query_of().kinds == ("frame", "event", "capture", "stats", "status")
    for kwargs, words in [
        ({"since": "now", "until": "1h"}, "is after"),
        ({"min_confidence": 1.5}, "between 0 and 1"),
        ({"every": 0}, "1 or more"),
        ({"limit": 0}, "between 1"),
        ({"kinds": ["frames"]}, "Unknown kind"),
        ({"cursor": "nope"}, "not made by this log"),
    ]:
        with pytest.raises(LocalInputError, match=words):
            query_of(now=NOW, **kwargs)
    with pytest.raises(LocalInputError, match="200 characters"):
        classes_of(["x" * 201])
    with pytest.raises(LocalInputError, match="100 classes"):
        classes_of([str(i) for i in range(101)])
    assert kinds_of(None) == ("frame", "event", "capture", "stats", "status")


def test_a_cursor_is_its_rows_identity_and_its_part() -> None:
    row = {
        "ts": "2026-11-29T16:00:00.5Z",
        "session_id": "s",
        "run_id": "r",
        "stream": "events",
        "seq": 4,
        "record_index": 2,
    }
    key = decode_cursor(encode_cursor(row, 3))
    assert key == ("2026-11-29T16:00:00.500000Z", "s", "r", "events", 4, 2, 3, None)
    assert decode_cursor(None) is None
    for bad in ("WyJ4Il0", "W10", encode_cursor({**row, "stream": "logs"}, 0)):
        with pytest.raises(LocalInputError):
            decode_cursor(bad)


# ------------------------------------------------------------------------------------------------------- the SQL's selection


def test_the_selection_is_the_clouds_superset_and_records_are_trimmed_to_exactly_what_matches() -> (
    None
):
    row = _row(frame_record(1, "2026-11-29T16:00:00Z"))
    q = Query(kinds=("frame",), classes=("person",), min_confidence=0.5)
    # The SQL keeps the row (a person, and a confidence of 0.9 on its frame) - its record then keeps nothing.
    assert selects(row, q) is True
    assert records_of_row(row, CTX, q) == []
    loose = Query(kinds=("frame",), classes=("car",), min_confidence=0.5)
    ((part, rec),) = records_of_row(row, CTX, loose)
    assert part == 0 and [a["name"] for a in rec["annotations"]] == ["car"]


def test_a_frame_whose_tags_have_no_confidence_is_left_out_by_the_sql_as_in_the_cloud() -> None:
    """The cloud SQL's min_confidence: no confidence anywhere and no annotation leaves the row out - though its
    record alone would keep the tag (a tag with no confidence is never below one)."""
    record = frame_record(1, "2026-11-29T16:00:00Z", annotations=[])
    record["pictograph"]["image_tags"] = ["daytime"]
    row = _row(record)
    q = Query(kinds=("frame",), min_confidence=0.5)
    assert selects(row, q) is False
    assert len(records_of_row(row, CTX, q)) == 1
    # A semantic region (an annotation with no confidence) is never below one.
    region = _row(
        frame_record(2, "2026-11-29T16:00:00Z", annotations=[{"name": "road", "type": "polygon"}])
    )
    assert selects(region, q) is True


def test_every_nth_frame_and_one_source() -> None:
    odd = _row(frame_record(3, "2026-11-29T16:00:00Z"))
    assert selects(odd, Query(kinds=("frame",), every=3)) and not selects(
        odd, Query(kinds=("frame",), every=2)
    )
    assert not selects(odd, Query(source="cam2"))
    stats = _row(
        {
            "type": "stats",
            "ts_ns": 1_795_968_000_000_000_000,
            "sources": [{"id": "cam2"}, {"id": 7}],
        },
        stream="stats",
    )
    assert selects(stats, Query(source="cam2")) and selects(stats, Query(source="7"))
    assert not selects(stats, Query(source="cam9")) and not selects(stats, Query(kinds=("frame",)))
    assert [r["source"]["name"] for _p, r in records_of_row(stats, CTX, Query(source="cam2"))] == [
        "cam2"
    ]


def test_events_rows_by_kind() -> None:
    event = _row(
        {
            "type": "event",
            "ts": "2026-11-29T16:00:00Z",
            "trigger": "appearance-1a2b3c4d",
            "captures": {"snapshots": ["x/y.jpg"]},
        },
        stream="events",
    )
    samplers = [
        _row({"type": "event", "ts": "2026-11-29T16:00:00Z", "trigger": t}, stream="events")
        for t in ("passive-1a2b3c4d", "active-1a2b3c4d")
    ]
    end = _row({"type": "end", "ts": "2026-11-29T16:00:00Z", "frame": 9}, stream="events")
    assert selects(event, Query(kinds=("event",))) and selects(event, Query(kinds=("capture",)))
    for sampler in samplers:  # neither an event nor, with no image of its own, a capture
        assert not selects(sampler, Query(kinds=("event",)))
        assert not selects(sampler, Query(kinds=("capture",)))
    assert selects(end, Query(kinds=("status",))) and not selects(end, Query(kinds=("event",)))
    assert selects(
        end, Query(kinds=("status",), classes=("car",))
    )  # an end is never filtered by class
    assert not selects(event, Query(kinds=("frame", "stats")))
    ((_p, status),) = records_of_row(end, CTX, Query(kinds=("status",)))
    assert status["status"] == {"state": "ended", "reason": None} and status["frame"]["number"] == 9


# ------------------------------------------------------------------------------------------------------- a run


def _run(tmp_path: Path, frames: int = 7) -> RunFolder:
    writer = RunWriter(tmp_path / "run")
    base = dt.datetime(2026, 11, 29, 16, 0, tzinfo=dt.timezone.utc)
    for seq in range(1, frames + 1):
        t = base + dt.timedelta(seconds=seq)
        writer.append(
            envelope("frames", seq, [frame_record(seq, t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"))]),
            (t + dt.timedelta(milliseconds=200)).strftime("%Y-%m-%dT%H:%M:%S.") + "200Z",
        )
    writer.close()
    return RunFolder(tmp_path / "run")


def test_pages_follow_their_cursors_to_every_record_once(tmp_path: Path) -> None:
    folder = _run(tmp_path)
    q = query_of(kinds=["frame"], limit=3)
    seen, pages = [], 0
    while True:
        page = read_page(folder, q, CTX)
        seen += [r["frame"]["number"] for r in page["records"]]
        pages += 1
        if page["next_cursor"] is None:
            break
        q = replace(q, cursor=decode_cursor(page["next_cursor"]))
    assert seen == [1, 2, 3, 4, 5, 6, 7] and pages == 3
    assert [
        r["frame"]["number"] for r in iter_records(folder, query_of(kinds=["frame"], limit=2), CTX)
    ] == seen


def test_a_window_skips_the_batches_written_before_it(tmp_path: Path) -> None:
    folder = _run(tmp_path)
    q = query_of(kinds=["frame"], since="2026-11-29T16:00:05Z", until="2026-11-29T16:00:06Z")
    assert [r["frame"]["number"] for r in read_page(folder, q, CTX)["records"]] == [5, 6]


def test_every_record_reads_as_the_sdks_log_record(tmp_path: Path) -> None:
    folder = _run(tmp_path, 2)
    for rec in iter_records(folder, query_of(), CTX):
        parsed = LogRecord.model_validate(rec)
        assert (
            parsed.kind == "frame" and parsed.source is not None and parsed.source.device == "local"
        )
        assert (
            parsed.model is not None
            and parsed.model.version == 3
            and parsed.model.precision == "fp16"
        )
        assert parsed.deployment == "street" and parsed.run == "run-1"


def test_a_page_answers_as_the_clouds_route_does() -> None:
    q = query_of(since="2026-11-29T16:00:00Z")
    answer = page_answer("deployment", "street", q, {"records": [], "next_cursor": None})
    assert answer == {
        "deployment": "street",
        "records": [],
        "next_cursor": None,
        "since": "2026-11-29T16:00:00.000000Z",
        "until": None,
        "frames_logged": True,
    }
    assert ts_text(None) is None


def test_following_a_running_run_reads_each_batch_as_it_is_written(tmp_path: Path) -> None:
    writer = RunWriter(tmp_path / "run")
    writer.append(envelope("frames", 1, [frame_record(1, "2026-11-29T16:00:01Z")]))
    folder = RunFolder(tmp_path / "run")
    got: list[int] = []
    polls = iter(
        [
            lambda: (
                writer.append(envelope("frames", 2, [frame_record(2, "2026-11-29T16:00:02Z")])),
                writer.append(envelope("frames", 3, [frame_record(3, "2026-11-29T16:00:03Z")])),
            ),
            lambda: writer.close(
                {"run": "run-1"}
            ),  # the run ends: what it wrote is read, then the follow ends
        ]
    )

    def between_polls(_seconds: float) -> None:
        next(polls)()  # the engine writes while the follow waits

    for rec in follow_records(folder, query_of(kinds=["frame"]), CTX, sleep=between_polls):
        got.append(rec["frame"]["number"])
    assert got == [2, 3]  # only what came next
    # From its start: what was written first, then what comes (none: it ended).
    again = list(
        follow_records(folder, query_of(kinds=["frame"]), CTX, sleep=time.sleep, from_start=True)
    )
    assert [r["frame"]["number"] for r in again] == [1, 2, 3]


def test_a_follow_stops_when_asked(tmp_path: Path) -> None:
    writer = RunWriter(tmp_path / "run")
    writer.append(envelope("frames", 1, [frame_record(1, "2026-11-29T16:00:01Z")]))
    folder = RunFolder(tmp_path / "run")
    calls = iter([False, True])
    assert (
        list(
            follow_records(folder, query_of(), CTX, sleep=lambda _s: None, stop=lambda: next(calls))
        )
        == []
    )
