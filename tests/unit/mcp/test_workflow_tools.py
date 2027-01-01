"""Workflows for an agent, on the platform's own catalog and use cases (``data/blocks.json``, ``data/use_cases.json``,
recorded 2026-12-31): what it is shown, that a graph is checked whole before anything is saved, that names stand where the
platform keeps ids, and that a log is told as it is."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from pictograph.mcp._desk import ToldError
from pictograph.mcp._models import ModelTools
from pictograph.mcp._money import Plan
from pictograph.mcp._workflows import WorkflowTools, _places, _window
from pictograph.models.alert_channel import AlertChannel
from pictograph.models.live_log import LogRecord, LogSummary
from pictograph.models.workflow import (
    WorkflowNodeCatalog,
    WorkflowTemplate,
    WorkflowValidation,
)
from tests.unit.mcp.platform import answer, deployed, missing, model, price, workflow

if TYPE_CHECKING:
    from pictograph.mcp._desk import Desk

DATA = Path(__file__).parent / "data"
OPS = AlertChannel(id="c1", kind="slack", name="Ops")
GRAPH: dict[str, Any] = {
    "nodes": [
        {"id": "s", "type": "source"},
        {"id": "m", "type": "model", "config": {"model": "yard nano"}},
        {"id": "c", "type": "crop"},
        {"id": "r", "type": "read", "config": {"model": "plate reader"}},
        {"id": "ok", "type": "condition", "config": {"rules": [{"subject": "text"}]}},
        {"id": "tell", "type": "alert", "config": {"channels": ["ops"]}},
    ],
    "edges": [
        {"source": "s", "target": "m"},
        {"source": "m", "target": "c"},
        {"source": "c", "target": "r"},
        {"source": "r", "target": "ok"},
        {"source": "ok", "sourceHandle": "true", "target": "tell"},
    ],
}


@pytest.fixture
def flows(there: Any, desk: Desk) -> WorkflowTools:
    answer(
        there.workflows.nodes,
        WorkflowNodeCatalog.model_validate_json((DATA / "blocks.json").read_text()),
    )
    answer(
        there.workflows.templates,
        [
            WorkflowTemplate.model_validate(t)
            for t in json.loads((DATA / "use_cases.json").read_text())
        ],
    )
    answer(there.alert_channels.list, [OPS])
    answer(there.workflows.validate, WorkflowValidation(valid=True))
    answer(there.workflows.get, missing)
    answer(there.models.get, lambda name: model(name.removeprefix("id-")))
    deployed(there)
    return WorkflowTools(desk, ModelTools(desk))


# ---------------------------------------------------------------------------------------------------- what it is shown


def test_an_agent_is_shown_every_use_case_every_block_and_where_alerts_go(
    flows: WorkflowTools,
) -> None:
    said = flows.workflow_look()
    for key in ("license_plates", "quality_inspection", "read_text", "line_counter"):
        assert f"  {key}: " in said
    assert "  custom: " not in said  # an empty canvas is no use case
    blocks = json.loads((DATA / "blocks.json").read_text())["nodes"]
    for block in blocks:
        assert f"  {block['type']}: " in said
    assert "Alert channels: Ops (slack)." in said
    assert len(said) < 6_000


def test_a_block_is_shown_with_its_settings_and_names_stand_for_ids(flows: WorkflowTools) -> None:
    said = flows.workflow_look(block="read")
    assert "- model (string; required" in said
    assert "model_id" not in said
    assert "0 to 50" in said  # until
    measure = flows.workflow_look(block="measure")
    assert "- geometries (array; required if there is no scale)" in measure
    assert "- width (number; required; at least 0)" in measure
    assert "alert channels by name" in flows.workflow_look(block="alert")
    with pytest.raises(ToldError, match=r"There is no block 'reed'\. The blocks: source, model"):
        flows.workflow_look(block="reed")


def test_a_workflow_is_shown_as_it_is_written_and_what_it_still_needs(
    there: Any, flows: WorkflowTools
) -> None:
    kept = {
        "version": 2,
        "nodes": [
            {
                "id": "m",
                "type": "model",
                "config": {
                    "model_id": "id-yard nano",
                    "model_name": "its old name",
                    "confidence_threshold": 0.4,
                },
                "position": {"x": 1, "y": 2},
            },
            {"id": "a", "type": "alert", "config": {"channels": ["c1", "gone"]}},
        ],
        "edges": [{"id": "e", "source": "m", "target": "a", "sourceHandle": None}],
    }
    flow = workflow("Gate", kept).model_copy(
        update={"validation": WorkflowValidation.model_validate(ISSUES).issues}
    )
    answer(there.workflows.get, flow)
    said = flows.workflow_look("Gate")
    assert '"config": {"model": "yard nano", "confidence_threshold": 0.4}' in said
    assert '"channels": ["Ops", "gone"]' in said
    assert "position" not in said
    assert '{"source": "m", "target": "a"}' in said
    assert "1 thing to fix" in said
    assert "- [m] Pick a model." in said
    assert "A tip" not in said


ISSUES = {
    "valid": False,
    "issues": [
        {"code": "no_model", "message": "Pick a model.", "node_id": "m"},
        {"code": "tip", "message": "A tip.", "severity": "warning"},
    ],
}


# ------------------------------------------------------------------------------------------------------------ making it


def test_a_graph_goes_to_the_platform_with_ids_edges_and_places(
    there: Any, flows: WorkflowTools
) -> None:
    kept: dict[str, Any] = {}

    def create(name: str, **kw: Any) -> Any:
        kept.update(kw, name=name)
        return workflow(name, kw["graph"])

    answer(there.workflows.create, create)
    before = json.dumps(GRAPH)
    said = flows.workflow("Gate", graph=GRAPH)
    assert json.dumps(GRAPH) == before  # an agent's own words are not changed under it
    graph, nodes = kept["graph"], {n["id"]: n for n in kept["graph"]["nodes"]}
    assert (kept["environment"], kept["template_key"], graph["version"]) == ("edge", None, 2)
    assert nodes["m"]["config"] == {"model_id": "id-yard nano", "model_kind": "trained"}
    assert nodes["r"]["config"] == {"model_id": "id-plate reader"}
    assert nodes["tell"]["config"]["channels"] == ["c1"]
    assert graph["edges"][-1]["id"] == "ok-true-tell"
    ys = [nodes[i]["position"]["y"] for i in ("s", "m", "c", "r", "ok", "tell")]
    assert ys == sorted(set(ys))
    assert "Gate is made." in str(said)
    assert "stream('Gate', source='camera')" in str(said)
    assert "Alert blocks need Pictograph's servers" in str(said)


def test_a_graph_that_cannot_run_is_never_saved(there: Any, flows: WorkflowTools) -> None:
    answer(there.workflows.validate, WorkflowValidation.model_validate(ISSUES))
    with pytest.raises(ToldError) as told:  # (create is not expected: it would fail this test)
        flows.workflow("Gate", graph=GRAPH)
    assert str(told.value).splitlines() == [
        "Not saved. The graph cannot run yet:",
        "- [m] Pick a model.",
        "workflow_look(block=...) has a block's settings: model.",
    ]


@pytest.mark.parametrize(
    ("graph", "why"),
    [
        ({"nodes": []}, "A graph is"),
        ({"nodes": [{"id": "s"}]}, "Each block needs an id and a type"),
        ({"nodes": [{"id": "s", "type": "source"}], "edges": [{"source": "s"}]}, "Each edge needs"),
        (
            {"nodes": [{"id": "a", "type": "alert", "config": {"channels": ["pager"]}}]},
            "No alert channel is named 'pager'. The channels there are: Ops.",
        ),
        ({"nodes": [{"id": "a", "type": "alert"}]}, "An alert needs a channel"),
    ],
)
def test_a_graph_that_is_none_is_refused_in_words(
    flows: WorkflowTools, graph: dict[str, Any], why: str
) -> None:
    with pytest.raises(ToldError) as told:
        flows.workflow("Gate", graph=graph)
    assert why in str(told.value)


def test_sam3_is_named_like_a_model(there: Any, flows: WorkflowTools) -> None:
    sent: list[Any] = []
    answer(
        there.workflows.create,
        lambda name, **kw: sent.append(kw["graph"]) or workflow(name, kw["graph"]),
    )
    node = {"id": "m", "type": "model", "config": {"model": "sam3", "prompt_classes": ["crate"]}}
    flows.workflow("Crates", graph={"nodes": [{"id": "s", "type": "source"}, node], "edges": []})
    assert sent[0]["nodes"][1]["config"] == {"prompt_classes": ["crate"], "model_kind": "sam3"}


def test_a_use_case_brings_its_model(there: Any, flows: WorkflowTools) -> None:
    made = workflow("Gate", {"nodes": []}).model_copy(
        update={"imported_models": ["PARSeq-License-Plates-S"]}
    )
    asked: dict[str, Any] = {}
    answer(there.workflows.create, lambda _name, **kw: asked.update(kw) or made)
    said = str(flows.workflow("Gate", use_case="license_plates"))
    assert (asked["template_key"], asked["graph"]) == ("license_plates", None)
    assert "Added to this organization for it: PARSeq-License-Plates-S." in said
    with pytest.raises(ToldError, match=r"There is no use case 'plates'\. The use cases: traffic"):
        flows.workflow("Gate", use_case="plates")


def test_one_of_a_use_case_and_a_graph(flows: WorkflowTools) -> None:
    for given in ({}, {"use_case": "traffic", "graph": GRAPH}):
        with pytest.raises(ToldError, match="Give one of use_case and graph"):
            flows.workflow("Gate", **given)


def test_what_somebody_built_is_written_over_only_when_asked(
    there: Any, flows: WorkflowTools
) -> None:
    old = {"nodes": [{"id": "m", "type": "model", "position": {"x": 900, "y": 7}}], "edges": []}
    answer(there.workflows.get, workflow("Gate", old))
    with pytest.raises(ToldError, match=r"workflow_look\('Gate'\) shows it. replace=true"):
        flows.workflow("Gate", graph=GRAPH)
    with pytest.raises(ToldError, match="a name of its own"):
        flows.workflow("Gate", use_case="traffic", replace=True)
    with pytest.raises(ToldError, match="was made for the edge, and that stays"):
        flows.workflow("Gate", graph=GRAPH, where="cloud", replace=True)
    sent: list[Any] = []
    answer(
        there.workflows.update,
        lambda name, *, graph: sent.append(graph) or workflow(name, graph),
    )
    assert "Gate is changed." in str(flows.workflow("Gate", graph=GRAPH, replace=True))
    places = {n["id"]: n["position"] for n in sent[0]["nodes"]}
    assert places["m"] == {"x": 900, "y": 7}  # a block that was there stays where the person put it


def test_the_cloud_is_priced_first_and_says_that_questions_cost(
    there: Any, flows: WorkflowTools
) -> None:
    answer(there.deployments.quote, price())
    graph = {
        "nodes": [
            {"id": "s", "type": "source"},
            {"id": "q", "type": "ask", "config": {"question": "Is the gate open?"}},
        ],
        "edges": [{"source": "s", "target": "q"}],
    }
    plan = flows.workflow("Gate", graph=graph, where="cloud")  # nothing is created yet
    assert isinstance(plan, Plan)
    assert "each question of its Ask block is charged too" in plan.what
    assert plan.price == "about $3.99 an hour"
    answer(
        there.workflows.create,
        lambda name, **kw: workflow(name, kw["graph"], kw["environment"], "provisioning"),
    )
    started = plan.start()
    assert (started.key, started.kind) == ("endpoint-Gate", "deployment")


def test_a_paused_endpoint_is_woken_with_the_new_graph(there: Any, flows: WorkflowTools) -> None:
    answer(there.deployments.quote, price())
    answer(there.workflows.get, workflow("Gate", {"nodes": []}, "cloud", "paused"))
    plan = flows.workflow("Gate", graph=GRAPH, replace=True)
    assert isinstance(plan, Plan)
    done: list[str] = []
    answer(
        there.workflows.update,
        lambda name, *, graph: done.append("saved") or workflow(name, graph, "cloud", "paused"),
    )
    answer(
        there.workflows.resume,
        lambda name: done.append("woken") or workflow(name, GRAPH, "cloud", "provisioning"),
    )
    plan.start()
    assert done == ["saved", "woken"]


def test_an_endpoint_that_is_up_follows_the_change_and_costs_nothing_new(
    there: Any, flows: WorkflowTools
) -> None:
    answer(there.workflows.get, workflow("Gate", {"nodes": []}, "cloud", "active"))
    answer(there.workflows.update, lambda name, *, graph: workflow(name, graph, "cloud", "active"))
    said = flows.workflow("Gate", graph=GRAPH, replace=True)
    assert said == "Gate is changed.\nThe endpoint follows the change: wait('Gate')."


def test_blocks_side_by_side_are_drawn_side_by_side() -> None:
    nodes = [{"id": i} for i in "smab"]
    edges = [
        {"source": "s", "target": "m"},
        {"source": "m", "target": "a"},
        {"source": "m", "target": "b"},
    ]
    s, m, a, b = _places(nodes, edges)
    assert s["y"] < m["y"] < a["y"] == b["y"]
    assert a["x"] < m["x"] < b["x"]
    _places(
        [{"id": "a"}, {"id": "b"}], [{"source": "a", "target": "b"}, {"source": "b", "target": "a"}]
    )


# ------------------------------------------------------------------------------------------------------- what happened


def _record(minute: int, trigger: str, kind: str, name: str, **event: Any) -> LogRecord:
    at = dt.datetime(2026, 12, 30, 9, minute, tzinfo=dt.timezone.utc)
    row = {"trigger": trigger, "kind": kind, "name": name, **event}
    return LogRecord.model_validate({"kind": "event", "time": at, "event": row})


ROWS = [
    _record(50, "read-1", "read", "Text read", text="KA 51 MH 1234", captured=True),
    _record(40, "crossing-1", "crossing", "Crossing \u00b7 Gate", text="1 crossed"),
    _record(
        30,
        "answer-1",
        "answer",
        "Is this a taxi: Yes",
        answer={"question": "Is this a taxi?", "name": "Yes", "probability": 0.9},
        objects=[{"name": "car", "track_id": "7"}],
    ),
]
SUMMARY = LogSummary.model_validate(
    {
        "interval": "1h",
        "interval_seconds": 3600,
        "totals": {
            "events": 15,
            "captures": 4,
            "triggers": {"crossing-1": 12, "read-1": 2, "answer-1": 1},
        },
        "buckets": [
            {"start": "2026-12-30T08:00:00Z", "triggers": {}},
            {"start": "2026-12-30T09:00:00Z", "events": 15, "triggers": {"crossing-1": 12}},
        ],
    }
)


@pytest.fixture
def logged(there: Any, flows: WorkflowTools) -> WorkflowTools:
    answer(there.workflows.get, workflow("Gate", {"nodes": []}))
    answer(there.workflows.logs_summary, SUMMARY)
    answer(there.workflows.logs, lambda *_a, **_kw: iter(ROWS))
    return flows


def test_a_history_counts_what_happened_and_lists_the_latest(logged: WorkflowTools) -> None:
    said = logged.history("Gate", since="24h", by="hour")
    assert "Gate, since 24h ago, in Pictograph's log: 15 events, 4 pictures saved." in said
    assert "  Crossing \u00b7 Gate: 12\n  Text read: 2\n  Is this a taxi?: 1" in said
    assert said.count(":00: ") == 1  # an hour in which nothing happened is not a line
    assert "Text read: KA 51 MH 1234" in said
    assert "Is this a taxi: Yes: car #7" in said


def test_a_history_of_one_kind_of_event_counts_only_that(logged: WorkflowTools) -> None:
    said = logged.history("Gate", events=["line_crossing"], most=0)
    assert ": 12 events" in said
    assert "Text read" not in said
    assert "Latest" not in said


def test_a_history_asks_for_the_text_and_the_time_it_was_given(
    there: Any, logged: WorkflowTools
) -> None:
    asked: dict[str, Any] = {}
    answer(there.workflows.logs_summary, lambda _name, **kw: asked.update(kw) or SUMMARY)
    logged.history("Gate", since="yesterday", text="KA 51", by="day")
    assert (asked["interval"], asked["text"]) == ("1d", "KA 51")
    assert asked["until"] - asked["since"] in (  # a day, and an hour more or less twice a year
        dt.timedelta(days=1),
        dt.timedelta(hours=23),
        dt.timedelta(hours=25),
    )


def test_a_quiet_time_is_said_to_be_one(there: Any, logged: WorkflowTools) -> None:
    quiet = {"interval": "1d", "interval_seconds": 86_400}
    answer(there.workflows.logs_summary, LogSummary.model_validate(quiet))
    assert logged.history("Gate").endswith("nothing happened that was logged.")


def test_a_name_that_is_nothing_is_said_to_be_nothing(flows: WorkflowTools) -> None:
    with pytest.raises(ToldError, match="Nothing is named 'Gaet'"):
        flows.history("Gaet")


def test_times_as_a_person_says_them() -> None:
    now = dt.datetime(2026, 12, 31, 16, 20, tzinfo=dt.timezone.utc)
    midnight = dt.datetime(2026, 12, 31, tzinfo=dt.timezone.utc)
    assert _window("today", None, now) == (midnight, None)
    assert _window("Yesterday", None, now) == (midnight - dt.timedelta(days=1), midnight)
    assert _window("yesterday", "now", now) == (midnight - dt.timedelta(days=1), now)
    assert _window("7d", "2026-12-30", now) == ("7d", "2026-12-30")
