"""``pictograph local models ...``, and what the CLI makes of a model that is here: a deployment and a workflow, with no
network. The platform's routes are mocked, the engine and its compiler stand-ins."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pytest_httpx import HTTPXMock
from typer.testing import CliRunner, Result

from pictograph.cli._app import app
from pictograph.cli._errors import ExitCode
from pictograph.local import LocalHome, _compiler, _library
from tests.unit.local.helpers import make_bundle
from tests.unit.local.test_builder import SHA, graph, keep
from tests.unit.local.test_hub import _model_row
from tests.unit.local.test_local_cli import BASE, runner  # noqa: F401 - the CLI's own fixture
from tests.unit.local.test_pull import ARTIFACT_URL, PROGRAM, _answer


def _run(runner: CliRunner, *words: str, **more: Any) -> Result:  # noqa: F811
    return runner.invoke(app, ["local", *words], **more)


def _platform_answers(httpx_mock: HTTPXMock, name: str, model_id: str = "m-1") -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/models/{name}/local",
        json=_answer(
            name=name, source={"type": "model", "id": model_id, "name": name}, model_id=model_id
        ),
        is_reusable=True,
    )
    httpx_mock.add_response(method="GET", url=ARTIFACT_URL, content=PROGRAM, is_reusable=True)


# ------------------------------------------------------------------------------------------------ models


def test_a_model_is_added_once_and_said_with_what_runs_it(
    runner: CliRunner,  # noqa: F811
    home: LocalHome,
    httpx_mock: HTTPXMock,
    compiler: Path,
) -> None:
    _platform_answers(httpx_mock, "street-detector")
    added = _run(runner, "models", "add", "street-detector")
    assert added.exit_code == 0, added.output
    assert "street-detector is on this device (v3; fp16 on silicon)" in added.stdout
    assert "Deploy the model: pictograph local deployments create street-detector" in added.stdout
    assert [(m.name, m.added) for m in _library.models(home)] == [("street-detector", True)]
    assert home.bundles() == [], "a model runs nothing itself"
    make_bundle(home, "workflow", "gate", model_id="m-9", sha256=SHA["m-2"])
    rows = json.loads(_run(runner, "models", "list", "--json").stdout)
    assert [(m["name"], m["added"]) for m in rows] == [
        ("street-detector", True),
        ("street-detector", False),
    ]
    table = _run(runner, "models", "list").stdout
    assert "Local models (2)" in table and "workflow gate" in table
    got = json.loads(_run(runner, "models", "get", "street-detector").stdout)
    assert got["model_id"] == "m-1" and len(got["versions"]) == 1
    assert Path(got["dir"]).is_dir()
    assert _run(runner, "models", "get", "nothing").exit_code == int(ExitCode.NOT_FOUND)


@pytest.mark.parametrize("has_copy", [False, True])
def test_a_public_model_is_added_as_the_organizations_copy(
    runner: CliRunner,  # noqa: F811
    home: LocalHome,
    httpx_mock: HTTPXMock,
    has_copy: bool,
) -> None:
    """The copy is made once: a second device of the same organization, or a second add, takes the one there is."""
    import re

    api = f"{BASE}/api/v1/developer"
    httpx_mock.add_response(
        method="GET", url=f"{api}/models/acme-vision%2Ftraffic-counter", status_code=404, json={}
    )
    httpx_mock.add_response(
        method="GET",
        url=f"{api}/public/models/acme-vision/traffic-counter",
        json={
            "data": {
                "id": "pm-1",
                "name": "Traffic counter",
                "slug": "traffic-counter",
                "model_type": "object_detection",
            }
        },
    )
    copy = {**_model_row("m-9", "Traffic-copy"), "forked_from_model_id": "pm-1"}
    httpx_mock.add_response(
        method="GET",
        url=re.compile(r".*/api/v1/developer/models/\?.*"),
        json={"data": [copy] if has_copy else [], "total": int(has_copy)},
    )
    if not has_copy:
        httpx_mock.add_response(
            method="POST",
            url=f"{api}/models/acme-vision/traffic-counter/fork",
            json={"data": copy},
        )
    _platform_answers(httpx_mock, "Traffic-copy", "m-9")
    added = _run(runner, "models", "add", "acme-vision/traffic-counter")
    assert added.exit_code == 0, added.output
    assert [m.name for m in _library.models(home)] == ["Traffic-copy"]


def test_one_of_your_own_with_a_slash_in_its_name_is_yours(
    runner: CliRunner,  # noqa: F811
    home: LocalHome,
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/models/night%2Fday",
        json={"data": _model_row("m-1", "night-day")},
    )
    _platform_answers(httpx_mock, "night-day")
    assert _run(runner, "models", "add", "night/day").exit_code == 0
    assert [m.name for m in _library.models(home)] == ["night-day"]


def test_offline_a_model_is_not_added_and_nothing_is_asked(
    runner: CliRunner,  # noqa: F811
    home: LocalHome,
    httpx_mock: HTTPXMock,
) -> None:
    home.set_mode("offline")
    for ref in ("street-detector", "acme-vision/traffic-counter"):
        refused = _run(runner, "models", "add", ref)
        assert refused.exit_code == int(ExitCode.CONFLICT), refused.output
        assert "offline" in refused.stderr
    assert httpx_mock.get_requests() == []


def test_a_model_refreshed_gets_its_newest_version_and_one_removed_leaves_what_was_made_of_it(
    runner: CliRunner,  # noqa: F811
    home: LocalHome,
    httpx_mock: HTTPXMock,
    compiler: Path,
) -> None:
    keep(home, "street-detector")
    assert (
        _run(runner, "deployments", "create", "street-detector", "--name", "porch").exit_code == 0
    )
    _platform_answers(httpx_mock, "street-detector")
    fresh = _run(runner, "models", "refresh", "street-detector")
    assert fresh.exit_code == 0 and "street-detector is at version " in fresh.stderr
    assert "rollback" not in fresh.stderr, "no command takes a model back"
    got = json.loads(_run(runner, "models", "get", "street-detector").stdout)
    assert len(got["versions"]) == 2
    asked = _run(runner, "models", "delete", "street-detector", input="n\n")
    assert asked.exit_code != 0 and "What was made with the model keeps working" in asked.output
    assert _library.find(home, "street-detector").added
    assert _run(runner, "models", "delete", "street-detector", "--yes").exit_code == 0
    assert (home.bundle("deployment", "porch").dir / "bundle.json").is_file()
    came = _run(runner, "models", "delete", "street-detector", "--yes")
    assert came.exit_code == int(ExitCode.CONFLICT)
    assert "came with the deployment porch" in came.stderr.replace("\n", " ")
    assert _run(runner, "models", "delete", "nothing", "-y").exit_code == int(ExitCode.NOT_FOUND)


# ------------------------------------------------------------------------------------------------ what is made of one


def test_a_deployment_is_made_of_this_devices_own_when_one_of_its_name_is_for_another(
    runner: CliRunner,  # noqa: F811
    home: LocalHome,
    compiler: Path,
) -> None:
    keep(home, "street", accelerator="cuda", pulled_at="2026-12-02T00:00:00Z")
    keep(home, "street (2)", sha256="d" * 64, pulled_at="2026-12-01T00:00:00Z")
    home.set_mode("offline")
    made = _run(runner, "deployments", "create", "street", "--name", "porch", "--json")
    assert made.exit_code == 0, made.output
    assert home.bundle("deployment", "porch").accelerator == "silicon"
    server = _run(
        runner, "deployments", "create", "street", "--name", "dock", "--accelerator", "cuda"
    )
    assert server.exit_code == 0, server.output
    assert home.bundle("deployment", "dock").accelerator == "cuda"


def test_a_deployment_is_made_of_a_model_here_offline(
    runner: CliRunner,  # noqa: F811
    home: LocalHome,
    httpx_mock: HTTPXMock,
    compiler: Path,
    fake_engine: Path,
) -> None:
    keep(home, "street-detector")
    home.set_mode("offline")
    made = _run(runner, "deployments", "create", "street-detector")
    assert made.exit_code == 0, made.output
    assert (
        "Made the deployment street-detector from street-detector, on this device." in made.stdout
    )
    named = _run(runner, "deployments", "create", "street-detector", "--name", "porch", "--json")
    assert json.loads(named.stdout)["name"] == "porch"
    again = _run(runner, "deployments", "create", "street-detector", "--name", "porch")
    assert again.exit_code == int(ExitCode.CONFLICT)
    assert "A deployment named 'porch' is on this device already." in again.stderr
    assert httpx_mock.get_requests() == []


def test_a_deployment_that_is_here_or_of_another_precision_is_the_platforms_to_give(
    runner: CliRunner,  # noqa: F811
    home: LocalHome,
    httpx_mock: HTTPXMock,
    compiler: Path,
) -> None:
    keep(home, "street-detector")
    _platform_answers(httpx_mock, "street-detector")
    assert _run(runner, "deployments", "create", "street-detector", "--name", "a").exit_code == 0
    assert httpx_mock.get_requests() == []
    # made again, connected: its newest version, as a pull again
    assert _run(runner, "deployments", "create", "street-detector", "--name", "a").exit_code == 0
    assert len(json.loads(_run(runner, "deployments", "get", "a").stdout)["versions"]) == 2
    other = _run(
        runner, "deployments", "create", "street-detector", "--name", "b", "--precision", "fp32"
    )
    assert other.exit_code == 0, other.output
    asked = [r for r in httpx_mock.get_requests() if r.method == "POST"]
    assert [json.loads(r.content).get("precision") for r in asked] == [None, "fp32"]


def test_a_workflow_is_made_from_a_graph_and_says_what_it_wants(
    runner: CliRunner,  # noqa: F811
    home: LocalHome,
    tmp_path: Path,
    compiler: Path,
) -> None:
    keep(home)
    home.set_mode("offline")
    file = tmp_path / "gate.json"
    file.write_text(json.dumps(graph("m-1")))
    made = _run(runner, "workflows", "create", "gate", "--graph", str(file))
    assert made.exit_code == 0, made.output
    assert json.loads(made.stdout)["why"] is None
    assert "Ready. Run the workflow: pictograph local workflows run gate" in made.stderr.replace(
        "\n", " "
    )
    bare = _run(runner, "workflows", "create", "bare", "-g", "-", input=json.dumps(graph()))
    assert bare.exit_code == 0 and "bare cannot run yet: Add a Model block" in bare.stderr.replace(
        "\n", " "
    )
    taken = _run(runner, "workflows", "create", "gate", "--graph", str(file))
    assert taken.exit_code == int(ExitCode.CONFLICT)
    assert _run(runner, "workflows", "create", "x", "-g", "nowhere.json").exit_code == int(
        ExitCode.INVALID
    )
    changed = _run(runner, "workflows", "update", "bare", "--graph", str(file), "--name", "yard")
    assert changed.exit_code == 0, changed.output
    assert (json.loads(changed.stdout)["name"], json.loads(changed.stdout)["why"]) == ("yard", None)
    renamed = _run(runner, "workflows", "update", "yard", "--name", "dock")
    assert json.loads(renamed.stdout)["name"] == "dock"
    # A setting, a secret and an export before its first run make its first version, as a run does: each said there was
    # no such workflow (until 2026-12-31).
    early = _run(runner, "workflows", "update", "gate", "--confidence", "0.4")
    assert early.exit_code == 0, early.output
    assert home.bundle("workflow", "gate").settings()["confidence"] == 0.4
    hook = _run(runner, "workflows", "secret", "set", "dock", "HOOK_SECRET", input="s3cret-value")
    assert hook.exit_code == 0, hook.output
    _run(runner, "workflows", "create", "spare", "--graph", str(file))
    packed = _run(runner, "workflows", "export", "spare", "--output", str(tmp_path / "spare.tar"))
    assert packed.exit_code == 0 and (tmp_path / "spare.tar").is_file(), packed.output
    empty = _run(runner, "workflows", "create", "empty", "-g", "-", input=json.dumps(graph()))
    assert empty.exit_code == 0
    unready = _run(runner, "workflows", "update", "empty", "--confidence", "0.4")
    assert unready.exit_code != 0 and "Add a Model block" in unready.output.replace("\n", " ")
    # A setting given beside the blocks is saved too: the captures were dropped without a word (until 2026-12-31).
    both = _run(
        runner,
        "workflows",
        "update",
        "dock",
        "--graph",
        str(file),
        "--captures",
        '{"passive_capture": {"every_s": 30}}',
    )
    assert both.exit_code == 0, both.output
    assert (
        home.bundle("workflow", "dock").settings()["captures"]["passive_capture"]["every_s"] == 30
    )


# ------------------------------------------------------------------------------------------------ the compiler's answers


def test_the_compiler_is_asked_once_for_what_it_was_asked_before(
    home: LocalHome, compiler: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep(home)
    models, asked = _library.models(home), []
    real = _compiler._here()
    monkeypatch.setattr(
        real,
        "compile_workflow",
        lambda g, kept, was=real.compile_workflow: asked.append(1) or was(g, kept),
    )

    def ask(*blocks: str) -> _compiler.Compiled:
        return _compiler.compile_workflow(graph(*blocks), models)

    first = ask("m-1")
    assert first.bundle is not None
    first.bundle["spec"]["name"] = "changed by its caller"
    second = ask("m-1")
    assert len(asked) == 1 and second.bundle is not None
    assert second.bundle["spec"]["name"] == "workflow", "each caller has its own"
    ask()  # another graph
    keep(home, "Dock detector", "m-2")  # another model on the device
    models = _library.models(home)
    ask("m-1")
    assert len(asked) == 3
    for i in range(_compiler.KEPT_ANSWERS + 5):
        _compiler.compile_workflow(graph(note=i), models)
    assert len(_compiler._answers) == _compiler.KEPT_ANSWERS
