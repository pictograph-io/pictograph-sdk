"""The server, through a real MCP client: what an agent is offered, how it is answered, and that nothing paid starts
without the person's yes or their budget."""

from __future__ import annotations

import base64
import io
import json
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from mcp.client import Client
from mcp_types import ElicitResult
from PIL import Image as PILImages

from pictograph.mcp._desk import Desk
from pictograph.mcp._models import ModelTools
from pictograph.mcp._server import INSTRUCTIONS, build
from pictograph.models.auto_annotate import BatchJob, BatchQuote
from pictograph.models.credit import CreditEstimate
from tests.unit.mcp.platform import (
    JOB,
    ORG,
    answer,
    dataset,
    deployed,
    downloads,
    image,
    job,
    missing,
    model,
    picture,
)
from tests.unit.test_names_the_thing import vague

if TYPE_CHECKING:
    from collections.abc import Callable

LABEL = {"dataset": "yard", "classes": ["car"]}


def _talk(desk: Desk, talk: Callable[[Client], Any], says: str | None = None) -> Any:
    """``talk`` with a server over a desk. ``says``: what the person answers a question with (accept, decline,
    cancel); None: a client that cannot ask. The questions are kept in ``desk.asked``."""
    desk.asked = []  # type: ignore[attr-defined]

    async def ask(_ctx: Any, p: Any) -> ElicitResult:
        desk.asked.append(p.message)  # type: ignore[attr-defined]
        assert p.requested_schema.get("properties") == {}  # a yes or a no, no form to fill in
        return ElicitResult(action=says, content={} if says == "accept" else None)  # type: ignore[arg-type]

    async def main() -> Any:
        async with Client(build(desk), elicitation_callback=ask if says else None) as client:
            return await talk(client)

    return anyio.run(main)


def _call(desk: Desk, tool: str, says: str | None = None, /, **args: Any) -> Any:
    return _talk(desk, lambda c: c.call_tool(tool, args), says)


def _words(result: Any) -> str:
    return "\n".join(part.text for part in result.content if part.type == "text")


# -------------------------------------------------------------------------------------------------- what is offered


def test_what_an_agent_is_offered_fits_what_clients_take(desk: Desk) -> None:
    tools = _talk(desk, lambda c: c.list_tools()).tools
    assert len(tools) == 28
    for tool in tools:
        assert tool.description, tool.name
        assert len(tool.description) < 1000, tool.name  # a client may cut a longer one
        assert not vague(tool.description), tool.name  # an agent reads each tool's words alone
        assert tool.annotations is not None, tool.name
        schema = tool.input_schema
        assert schema["type"] == "object"
        assert not {"anyOf", "oneOf", "allOf"} & set(schema), tool.name
        for name, value in schema.get("properties", {}).items():
            assert re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", name)
            assert not vague(value.get("description", "")), f"{tool.name}.{name}"
            assert not any("anyOf" in way for way in value.get("anyOf", [])), (tool.name, name)
            assert name not in ("ctx", "approval"), tool.name  # the server's own, never the agent's
    assert len(INSTRUCTIONS) <= 4096
    # Codex shows its model the first 512 characters alone at first: they name where to begin and the tools that matter
    first = INSTRUCTIONS[:512]
    assert all(t in first for t in ("overview()", "predict", "stream(", "monitor(", "cost money"))
    # every tool's words are read at the start of every session: they stay few (an older mcp adds titles of its own)
    whole = json.dumps([t.model_dump(by_alias=True, exclude_none=True, mode="json") for t in tools])
    assert len(re.sub(r'"title": "[^"]*"(, )?', "", whole)) < 34_000  # some 9,000 tokens


@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_an_argument_a_tool_does_not_have_is_refused(there: Any, desk: Desk, mode: str) -> None:
    """Passed over, it would leave an agent sure its filter was applied, and train on more than it asked for."""

    async def main() -> Any:
        async with Client(build(desk), mode=mode) as client:  # type: ignore[arg-type]
            tools = {t.name: t for t in (await client.list_tools()).tools}
            asks = {
                "train": {"dataset": "yard", "class_names": ["car"], "dry_run": True},
                "dataset_look": {"dataset": "yard", "limit": 5, "only": "car"},
                "wait": {"job": "train-1a2b3c4d", "timeout": 5},
                "fix": {
                    "dataset": "yard",
                    "image": "1",
                    "add": [{"name": "car", "bbox": [0, 0, 1, 1]}],
                },
            }
            return tools, {name: await client.call_tool(name, a) for name, a in asks.items()}

    tools, said = anyio.run(main)
    assert all(t.input_schema["additionalProperties"] is False for t in tools.values())
    assert all(s.is_error for s in said.values())
    assert _words(said["train"]) == (
        "train has no class_names. Arguments: dataset, classes, task, size, epochs, name, reviewed, normal_tag, dry_run."
    )
    assert "dataset_look has no limit, only. Arguments: " in _words(said["dataset_look"])
    assert "wait has no timeout. Arguments: " in _words(said["wait"])
    assert "bbox" in _words(said["fix"])
    there.datasets.insights.assert_not_called()
    there.images.iter.assert_not_called()


def test_every_tool_the_instructions_name_is_there(desk: Desk) -> None:
    tools = {t.name: t for t in _talk(desk, lambda c: c.list_tools()).tools}
    named = set(re.findall(r"\b([a-z_]+)\(", INSTRUCTIONS)) - {"name"}
    assert named
    assert named <= set(tools)
    for words in re.findall(r"([a-z_]+)\(([a-z_]+)=", INSTRUCTIONS):
        assert words[1] in tools[words[0]].input_schema["properties"], words


def test_a_server_that_only_reads_offers_nothing_that_writes(
    there: Any, home: Any, tmp_path: Path
) -> None:
    desk = Desk(client=lambda: there, home=home, ledger=tmp_path / "s", read_only=True)
    tools = {t.name for t in _talk(desk, lambda c: c.list_tools()).tools}
    assert tools == {
        "overview",
        "stream",
        "monitor",
        "look",
        "stop",
        "predict",
        "explore",
        "dataset_overview",
        "dataset_look",
        "wait",
        "jobs",
        "budget",
        "workflow_look",
        "history",
    }
    # stop ends streams there, and nothing of the organization's
    said = _call(desk, "stop", name="train-1a2b3c4d")
    assert said.is_error
    assert "This server only reads: stopping train-1a2b3c4d changes" in _words(said)
    # and a public model is not added to the organization to be streamed
    deployed(there)
    for ask in (there.workflows.get, there.models.get):
        answer(ask, missing)
    answer(there.models.iter, [])
    said = _call(desk, "stream", name="pictograph-research/street", source="camera")
    assert "adding pictograph-research/street to it changes the organization" in _words(said)


def test_a_server_that_only_reads_spends_nothing_even_inside_a_budget(
    there: Any, home: Any, tmp_path: Path
) -> None:
    """predict reads, and with SAM3 costs: it says the price, and never starts."""
    desk = Desk(
        client=lambda: there, home=home, ledger=tmp_path / "s", read_only=True, budget_usd=50
    )
    (tmp_path / "a.jpg").write_bytes(picture())
    price = {"operation": "sam3_image", "quantity": 1, "unit": "call", "micro_usd_per_unit": 10_000}
    left = {"total_micro_usd": 10_000, "sufficient": True, "remaining_micro_usd": 1}
    answer(there.credits.estimate, CreditEstimate(**price, **left))
    ask = {"model": "sam3", "images": [str(tmp_path / "a.jpg")], "find": "car"}
    said = _words(_call(desk, "predict", **ask))
    assert said.startswith("Not started: this server only reads, and this costs ")
    assert "without --read-only" in said
    assert desk.purse.ledger.spent(ORG) == 0
    assert "Nothing was started." in _words(_call(desk, "predict", **ask, dry_run=True))


def test_the_prompts_say_what_to_do(desk: Desk) -> None:
    async def talk(client: Client) -> Any:
        names = [p.name for p in (await client.list_prompts()).prompts]
        said = [
            await client.get_prompt(name, arguments)
            for name, arguments in (
                ("watch", {"what": "forklifts", "source": "camera:1"}),
                ("teach", {"what": "scratches", "images": "./parts"}),
                ("improve", {"model": "gate", "dataset": "yard"}),
                ("improve", {"model": "gate", "dataset": "yard", "source": "camera"}),
            )
        ]
        return names, [p.messages[0].content.text for p in said]

    names, (watch, teach, improve, on_camera) = _talk(desk, talk)
    assert names == ["watch", "teach", "improve"]
    assert "Watch camera:1 with Pictograph and tell me about forklifts" in watch
    assert "a Pictograph model that finds scratches, from the images in ./parts" in teach
    assert "Run the model on the video it already watches" in improve
    assert "Run the model on camera," in on_camera


# ----------------------------------------------------------------------------------------------------------- answers


def test_words_and_pictures_reach_the_agent_as_such(there: Any, desk: Desk) -> None:
    answer(there.datasets.get, dataset("yard", "car"))
    answer(there.images.list, [image("a.jpg")])
    answer(there.images.get, image("a.jpg"))
    answer(there.annotations.get, [])
    answer(there.images.download, downloads(picture()))
    said = _call(desk, "dataset_look", dataset="yard")
    assert not said.is_error
    assert [part.type for part in said.content] == ["text", "image"]
    shown = said.content[1]
    assert shown.mime_type == "image/jpeg"
    assert PILImages.open(io.BytesIO(base64.b64decode(shown.data))).format == "JPEG"


def test_what_the_platform_refuses_is_said_with_a_way_on(there: Any, desk: Desk) -> None:
    answer(there.datasets.get, missing)
    said = _call(desk, "dataset_overview", dataset="yrad")
    assert said.is_error
    assert "There is nothing by that name." in _words(said)
    assert "Fix: overview() lists the names there are" in _words(said)
    assert "dataset_create makes a new dataset" in _words(said)


def test_what_is_still_under_way_is_no_error(there: Any, desk: Desk) -> None:
    """A model new to this device takes a minute or two to build: the agent is told how far, and to ask again."""
    desk.patience = 0.02
    go_on = threading.Event()
    answer(there.models.get, model("yard nano"))
    models_fetch = ModelTools.fetch

    def fetch(self: ModelTools, _kind: str, _ref: str, **_kw: Any) -> Any:
        return self._desk.within(
            "fetch", "Building the model for this device", lambda _say: go_on.wait(5)
        )

    ModelTools.fetch = fetch  # type: ignore[assignment,method-assign]
    try:
        said = _call(desk, "deploy", model="yard nano")
        assert not said.is_error
        assert "Building the model for this device. The work goes on by itself" in _words(said)
        go_on.set()
        desk.patience = 5
        said = _call(desk, "deploy", model="yard nano")
        assert _words(said).startswith("yard nano is ready on this device.")
    finally:
        ModelTools.fetch = models_fetch  # type: ignore[method-assign]


def test_a_fault_of_ours_is_said_to_be_one_and_kept_for_its_log(
    there: Any, desk: Desk, capfd: pytest.CaptureFixture[str]
) -> None:
    answer(there.datasets.get, RuntimeError("a bug"))
    said = _call(desk, "dataset_overview", dataset="yard")
    assert said.is_error
    assert "failed inside Pictograph (RuntimeError: a bug)" in _words(said)
    assert "Traceback" in capfd.readouterr().err


# ------------------------------------------------------------------------------------------------------- what is paid


@pytest.fixture
def labeling(there: Any) -> Any:
    """A dataset whose labeling costs 5 cents."""
    answer(there.datasets.get, dataset("yard", "car"))
    answer(there.images.iter, [image("a.jpg")])
    quote = {"total_images": 1, "estimated_credits": 50_000, "sufficient": True}
    answer(there.auto_annotate.quote, BatchQuote.model_validate(quote))
    answer(there.auto_annotate.batch, BatchJob(job_id=JOB, status="pending"))
    answer(there.credits.history, [])
    answer(there.jobs.get, job("auto_annotate"))
    return there


def test_a_price_starts_nothing(labeling: Any, desk: Desk) -> None:
    said = _words(_call(desk, "label", "accept", **LABEL, dry_run=True))
    assert said == (
        "Label 1 image of yard with SAM 3 (car). Cost: about $0.05. Nothing was started."
    )
    assert desk.asked == []  # type: ignore[attr-defined]
    labeling.auto_annotate.batch.assert_not_called()


def test_a_paid_step_starts_on_a_yes_and_is_held_in_the_ledger(labeling: Any, desk: Desk) -> None:
    said = _words(_call(desk, "label", "accept", **LABEL))
    assert "label-1a2b3c4d" in said
    assert desk.asked == [  # type: ignore[attr-defined]
        "Label 1 image of yard with SAM 3 (car). Cost: about $0.05. Start?"
    ]
    labeling.auto_annotate.batch.assert_called_once()
    labeling.auto_annotate.quote.assert_called_once()  # what was asked about is what started
    assert desk.purse.ledger.spent(desk.org.id) == 50_000


@pytest.mark.parametrize(("says", "why"), [("decline", "said no"), ("cancel", "did not answer")])
def test_without_a_yes_nothing_starts(labeling: Any, desk: Desk, says: str, why: str) -> None:
    said = _words(_call(desk, "label", says, **LABEL))
    assert f"Not started: the person {why}." in said
    labeling.auto_annotate.batch.assert_not_called()
    assert desk.purse.ledger.spent(desk.org.id) == 0


def test_a_client_that_cannot_ask_is_told_the_price_and_the_way(labeling: Any, desk: Desk) -> None:
    said = _words(_call(desk, "label", **LABEL))
    assert "Not started." in said
    assert "about $0.05" in said
    assert "pictograph mcp --budget 5" in said
    labeling.auto_annotate.batch.assert_not_called()


def test_inside_a_budget_nobody_is_asked_and_past_it_they_are(
    labeling: Any, home: Any, tmp_path: Path
) -> None:
    desk = Desk(client=lambda: labeling, home=home, ledger=tmp_path / "s", budget_usd=0.08)
    assert "label-1a2b3c4d" in _words(_call(desk, "label", "decline", **LABEL))
    assert desk.asked == []  # type: ignore[attr-defined]
    said = _words(_call(desk, "label", "decline", **LABEL))
    assert "Not started: the person said no." in said
    (asked,) = desk.asked  # type: ignore[attr-defined]
    assert "The agents' budget has $0.03 of $0.08 left this month." in asked
    labeling.auto_annotate.batch.assert_called_once()


def test_what_the_platform_would_refuse_is_never_asked_about(labeling: Any, desk: Desk) -> None:
    short = {"total_images": 1, "estimated_credits": 50_000, "sufficient": False}
    answer(labeling.auto_annotate.quote, BatchQuote.model_validate(short))
    said = _words(_call(desk, "label", "accept", **LABEL))
    assert "Not started: it costs $0.05 and the organization has" in said
    assert desk.asked == []  # type: ignore[attr-defined]


def test_a_tool_that_may_cost_answers_at_once_when_it_does_not(there: Any, desk: Desk) -> None:
    answer(there.models.get, model("yard nano"))
    answer(there.model_evaluations.list, [])
    said = _words(_call(desk, "evaluate", "decline", model="yard nano"))
    assert said.startswith("yard nano: object detection")
    assert desk.asked == []  # type: ignore[attr-defined]


def test_a_paid_step_that_cannot_be_priced_says_why(there: Any, desk: Desk) -> None:
    answer(there.images.iter, missing)
    said = _call(desk, "label", "accept", **LABEL)
    assert said.is_error
    assert "There is nothing by that name." in _words(said)
