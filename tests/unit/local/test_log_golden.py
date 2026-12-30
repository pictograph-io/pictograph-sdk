"""Pictograph local reads a run's log exactly as the cloud reads the same records.

``data/log_golden.json`` is made by core's own code (its ``tests/unit/data/gen_local_log_golden.py``): PRT's records -
three a real pictograph-local-engine wrote, and one of every other kind PRT writes - through the ingest's own
``rows_for_batch``, then core's own ``live_log.read_page`` (the ONE record shape ``pictograph deployments logs`` reads)
and ``prt_log.read_page`` / ``read_summary`` (the pages the app's Run log reads), BigQuery's SQL played over those rows.
Core's ``tests/unit/test_local_log_golden.py`` fails when that answer changes, so this file is always the cloud's
answer of today.

Here the same records are written as the engine writes a run's log - gzip members, ``batches.jsonl`` - and read back
through the SDK's own readers: every page of every case must be the golden's, field for field.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from pictograph.local import RunFolder
from pictograph.local._names import LogNames, no_graph
from pictograph.local._records import Context, decode_cursor, query_of, read_page as read_records
from pictograph.local._rows import rows_of_batch
from pictograph.local._runlog import LatencyHistogram, filters_for, read_summary, run_log_page
from tests.unit.local.logwriter import RunWriter

GOLDEN = json.loads(
    (Path(__file__).parent / "data" / "log_golden.json").read_text(encoding="utf-8")
)


@pytest.fixture(scope="module")
def run_folder(tmp_path_factory: pytest.TempPathFactory) -> RunFolder:
    folder = tmp_path_factory.mktemp("golden") / "run"
    writer = RunWriter(folder)
    for batch in GOLDEN["inputs"]["batches"]:
        writer.append(batch["envelope"], batch["at"])
    writer.close()
    return RunFolder(folder)


def _context(name: str) -> Context:
    c = GOLDEN["inputs"]["contexts"][name]
    return Context(
        deployment=c["name"] if c["kind"] == "deployment" else None,
        workflow=c["name"] if c["kind"] == "workflow" else None,
        model_version=c["model_version"],
        model_precision=c["model_precision"],
        models=dict(c["models"]),
        event_names=dict(c["event_names"]),
        measure_names=dict(c["measure_names"]),
        own_measure=dict(c["own_measure"]),
        graph=c.get("graph", no_graph()),
    )


def _plain(value: Any) -> Any:
    """As the golden holds it: JSON's own values (a tuple is a list)."""
    return json.loads(json.dumps(value))


def test_the_golden_covers_every_kind_of_record() -> None:
    """The control: the golden is not vacuous - every kind of record, a paged case, filters, both shapes."""
    every = GOLDEN["records"][0]
    assert every["name"] == "every_record"
    kinds = {r["kind"] for page in every["pages"] for r in page["records"]}
    assert kinds == {"frame", "event", "capture", "stats", "status"}
    assert any(len(c["pages"]) > 2 for c in GOLDEN["records"])
    assert any(len(c["pages"]) > 2 for c in GOLDEN["run_log"])
    tasks = {r["model"]["task"] for r in every["pages"][0]["records"] if r["kind"] == "frame"}
    assert {
        "classification",
        "keypoint_detection",
        "instance_segmentation",
        "object_detection",
    } <= tasks
    assert GOLDEN["summary"]["streams"]["frames"]["count"] > 10
    said = next(c for c in GOLDEN["records"] if c["name"] == "what_a_graph_said")["pages"][0]
    assert {r["event"]["text"] for r in said["records"] if r["event"]} >= {"KA 51-MH", "\uff22AY 4"}
    assert any(r.get("calculated") == {"Fill": 66.7, "Free": 4} for r in said["records"])


@pytest.mark.parametrize("case", GOLDEN["records"], ids=[c["name"] for c in GOLDEN["records"]])
def test_the_one_record_shape_is_the_clouds(case: dict[str, Any], run_folder: RunFolder) -> None:
    q_in = dict(case["query"])
    window = GOLDEN["inputs"]["window"]
    q = query_of(
        kinds=q_in.get("kinds"),
        classes=q_in.get("classes"),
        min_confidence=q_in.get("min_confidence"),
        every=q_in.get("every"),
        source=q_in.get("source"),
        since=q_in.get("since", window["since"]),
        until=q_in.get("until", window["until"]),
        limit=q_in["limit"],
    )
    ctx = _context(case["context"])
    for i, want in enumerate(case["pages"]):
        got = read_records(run_folder, q, ctx)
        assert _plain(got["records"]) == want["records"], f"{case['name']}: page {i} records"
        assert got["next_cursor"] == want["next_cursor"], f"{case['name']}: page {i} cursor"
        if got["next_cursor"] is None:
            assert i == len(case["pages"]) - 1
            break
        q = replace(q, cursor=decode_cursor(got["next_cursor"]))


#: The golden's cases that read the whole log (a windowed one names its own `since`: the test above reads those).
WHOLE_LOG = [c for c in GOLDEN["records"] if "since" not in c["query"]]


def test_the_golden_has_whole_log_cases_and_windowed_ones() -> None:
    assert WHOLE_LOG and len(WHOLE_LOG) < len(GOLDEN["records"])


@pytest.mark.parametrize("case", WHOLE_LOG, ids=[c["name"] for c in WHOLE_LOG])
def test_a_local_page_with_no_window_reads_the_whole_run(
    case: dict[str, Any], run_folder: RunFolder
) -> None:
    """A local page's window is the whole run: the golden's whole-log cases read the same without one."""
    q_in = dict(case["query"])
    q = query_of(
        kinds=q_in.get("kinds"),
        classes=q_in.get("classes"),
        min_confidence=q_in.get("min_confidence"),
        every=q_in.get("every"),
        source=q_in.get("source"),
        limit=q_in["limit"],
    )
    got = read_records(run_folder, q, _context(case["context"]))
    assert _plain(got["records"]) == case["pages"][0]["records"]


@pytest.mark.parametrize("case", GOLDEN["run_log"], ids=[c["name"] for c in GOLDEN["run_log"]])
def test_the_run_log_pages_are_the_clouds(case: dict[str, Any], run_folder: RunFolder) -> None:
    q = case["query"]
    c = GOLDEN["inputs"]["contexts"][case["context"]]
    names = LogNames(
        events=c["event_names"],
        measures=c["measure_names"],
        own_measure=c["own_measure"],
        graph=c.get("graph", no_graph()),
    )
    filters = filters_for(
        class_name=q.get("class"),
        track_id=q.get("track_id"),
        branch=q.get("branch"),
        text=q.get("text"),
        min_confidence=q.get("min_confidence"),
        source=q.get("source"),
        event_type=q.get("type"),
        trigger=q.get("trigger"),
        engine_run=q.get("engine_run"),
        seq=q.get("seq"),
        record_index=q.get("record_index"),
    )
    cursor = None
    for i, want in enumerate(case["pages"]):
        got = run_log_page(
            run_folder,
            stream=q["stream"],
            limit=q["limit"],
            cursor=cursor,
            order=q.get("order", "asc"),
            full=bool(q.get("full")),
            filters=filters,
            names=names,
            case=q.get("case"),
        )
        assert _plain(got) == want, f"{case['name']}: page {i}"
        cursor = got["next_cursor"]
        if cursor is None:
            assert i == len(case["pages"]) - 1
            break


def test_the_summary_is_the_clouds(run_folder: RunFolder) -> None:
    """Field for field the cloud's, but for the latency median and 90th percentile: core's generator takes BigQuery's
    APPROX_QUANTILES as the nearest rank of the frames' totals, and a local summary says the bucket of the engines'
    histogram (LOCKSTEP, 1 % wide) holding that very value, as its middle."""
    names = LogNames(graph=GOLDEN["inputs"]["contexts"]["graph"]["graph"])
    got, want = _plain(read_summary(run_folder, names=names)), GOLDEN["summary"]
    assert [[c["frames"] for c in one["cases"]] for one in want["conditions"]] == [
        [1, 1, 1],
        [1, 1],
    ]
    totals = sorted(
        r["latency_total_ms"]
        for b in GOLDEN["inputs"]["batches"]
        for r in rows_of_batch(b["envelope"], b["at"])
        if r["table"] == "frames"
        and r["latency_total_ms"] is not None
        and r["latency_total_ms"] >= (r["latency_engine_ms"] or 0)
    )
    assert len(totals) == want["latency"]["frames"]
    for key, p in (("p50_ms", 50), ("p90_ms", 90)):
        exact = totals[max(1, math.ceil(p / 100 * len(totals))) - 1]
        assert round(exact, 1) == want["latency"][key], f"{key}: the golden is the nearest rank"
        middle = LatencyHistogram.middle(LatencyHistogram.bucket(exact))
        assert got["latency"][key] == round(middle, 1), f"{key}: the bucket holding it"
        assert abs(got["latency"][key] - exact) <= exact * 0.005 + 0.05
    for summary in (got, want):
        summary["latency"] = {
            k: v for k, v in summary["latency"].items() if k not in ("p50_ms", "p90_ms")
        }
    assert got == want
