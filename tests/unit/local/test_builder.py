"""Models on the device, and what is made of them here: deployments, and workflows from the local UI's builder - with no
network once a model was added. The engine and its workflow compiler are stand-ins (``fake_engine.py``, ``fake_compiler.py``)."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from pictograph.local import Hub, LocalHome, _engine, _library, _programs, _workflows
from pictograph.local._errors import (
    EngineNotFoundError,
    LocalConflictError,
    LocalInputError,
    LocalNotFoundError,
)
from pictograph.local._service import Services
from pictograph.local._versions import rollback
from tests.unit.local.helpers import make_bundle
from tests.unit.local.test_hub import Answer, call

SHA = {"m-1": "a" * 64, "m-2": "b" * 64, "m-3": "c" * 64}


@pytest.fixture
def hub(home: LocalHome, fake_engine: Path, compiler: Path) -> Any:
    with Hub(home, port=0) as made:
        yield made


def keep(
    home: LocalHome, name: str = "Street detector", model_id: str = "m-1", **over: Any
) -> Path:
    """A model on the device, as adding it leaves one."""
    return make_bundle(
        home,
        "model",
        name,
        model_id=model_id,
        sha256=over.pop("sha256", SHA[model_id]),
        extra={"source": {"type": "model", "id": model_id, "name": name}, **over},
    )


def graph(*models: str, **more: Any) -> dict[str, Any]:
    blocks = [
        {"id": f"n{i}", "type": "model", "config": {"model_id": m}} for i, m in enumerate(models)
    ]
    return {
        "version": 1,
        "nodes": [{"id": "source", "type": "source"}, *blocks],
        "edges": [],
        **more,
    }


def spec_of(home: LocalHome, name: str) -> dict[str, Any]:
    bundle = home.bundle("workflow", name)
    found: dict[str, Any] = json.loads(bundle.part("spec").read_text())
    return found


# ------------------------------------------------------------------------------------------------ models


def test_a_model_on_the_device_is_said_with_what_it_finds_and_what_runs_it(
    hub: Hub, home: LocalHome
) -> None:
    keep(home)
    make_bundle(home, "workflow", "gate", model_id="m-2", sha256=SHA["m-2"])
    make_bundle(home, "deployment", "porch", model_id="m-1")
    rows = call(hub, "GET", "/api/local/models").json()["data"]
    assert [(m["name"], m["added"]) for m in rows] == [
        ("Street detector", True),
        ("street-detector", False),
    ], "one added, then one that came with a workflow: a model here is a model here"
    own = rows[0]
    assert own["classes"] == [
        {"name": "car", "color": "#ed3e49"},
        {"name": "person", "color": "#00e5ff"},
    ]
    assert own["used_by"] == [{"kind": "deployment", "name": "porch"}]
    assert rows[1]["used_by"] == [{"kind": "workflow", "name": "gate"}]
    assert (own["model_id"], own["precision"], own["preparing"]) == ("m-1", "fp16", False)
    assert [b["name"] for b in call(hub, "GET", "/api/local/bundles").json()["data"]] == [
        "porch",
        "gate",
    ], "a model runs nothing itself"


def test_a_deployment_is_made_of_a_model_here_with_no_network_and_nothing_copied(
    hub: Hub, home: LocalHome
) -> None:
    folder = keep(home)
    weights = folder / "models" / "street-detector" / "model.mlpackage" / "weights.bin"
    weights.write_bytes(b"w" * 4096)
    home.set_mode("offline")
    made = call(hub, "POST", "/api/local/deployments", body={"model": "Street detector"})
    assert made.status == 201, made.body
    assert (made.json()["kind"], made.json()["name"]) == ("deployment", "Street detector")
    bundle = home.bundle("deployment", "Street detector")
    linked = bundle.dir / bundle.models[0]["dir"] / "model.mlpackage" / "weights.bin"
    assert linked.stat().st_ino == weights.stat().st_ino, "its files are the model's own"
    assert bundle.source == {"type": "model", "id": "m-1", "name": "Street detector"}
    assert json.loads(bundle.part("spec").read_text())["model"] == {"precision": "fp16"}
    assert bundle.settings()["confidence"] is None
    second = call(hub, "POST", "/api/local/deployments", body={"model": "m-1"}).json()
    assert second["name"] == "Street detector (2)", "numbered when its name is taken"
    named = call(
        hub, "POST", "/api/local/deployments", body={"model": "Street detector", "name": "porch"}
    )
    assert named.json()["name"] == "porch"
    taken = call(
        hub, "POST", "/api/local/deployments", body={"model": "Street detector", "name": "porch"}
    )
    assert taken.status == 409 and taken.json()["code"] == "name_taken"
    none = call(hub, "POST", "/api/local/deployments", body={"model": "Nothing"})
    assert none.status == 404 and "Nothing" in none.json()["detail"]
    for bad in ({}, {"model": 3}, {"model": "x", "source": "camera"}):
        assert call(hub, "POST", "/api/local/deployments", body=bad).status == 400, bad


def test_a_model_that_came_with_a_workflow_is_deployed_too(hub: Hub, home: LocalHome) -> None:
    make_bundle(home, "workflow", "gate", model_id="m-2", sha256=SHA["m-2"])
    made = call(hub, "POST", "/api/local/deployments", body={"model": "street-detector"})
    assert made.status == 201, made.body
    assert made.json()["source"] == {"type": "model", "id": "m-2", "name": "street-detector"}


def test_a_model_that_came_at_both_precisions_is_offered_at_the_default(home: LocalHome) -> None:
    def came(kind: str, name: str, precision: str, version: int, at: str) -> None:
        folder = make_bundle(home, kind, name, model_id="m-1", extra={"pulled_at": at})
        manifest = json.loads((folder / "bundle.json").read_text())
        manifest["models"][0] |= {"precision": precision, "version": version}
        (folder / "bundle.json").write_text(json.dumps(manifest))

    came("deployment", "porch", "fp16", 3, "2026-12-01T00:00:00Z")
    came("workflow", "gate", "fp32", 3, "2026-12-02T00:00:00Z")
    [model] = _library.models(home)
    assert (model.precision, model.bundle.name) == ("fp16", "porch")
    came("workflow", "yard", "fp32", 4, "2026-12-03T00:00:00Z")
    [model] = _library.models(home)
    assert (model.precision, model.bundle.name) == ("fp32", "yard"), "a newer version is that one"


@pytest.mark.parametrize("kind", _workflows.MODEL_BLOCKS)
def test_a_block_runs_at_the_one_precision_that_is_here(home: LocalHome, kind: str) -> None:
    """A Read block's model as a Model block's: a graph that names FP16 runs the FP32 program that came."""
    folder = make_bundle(home, "deployment", "porch", model_id="m-1")
    manifest = json.loads((folder / "bundle.json").read_text())
    manifest["models"][0]["precision"] = "fp32"
    (folder / "bundle.json").write_text(json.dumps(manifest))
    kept = {m.id: m for m in _library.models(home)}
    drawn = {
        "nodes": [{"id": "b", "type": kind, "config": {"model_id": "m-1", "precision": "fp16"}}]
    }
    [node] = _workflows._at_kept_precision(drawn, kept, {})["nodes"]
    assert node["config"]["precision"] == "fp32"


def test_a_block_runs_at_the_precision_it_names_when_that_program_is_here(
    home: LocalHome, compiler: Path, fake_engine: Path
) -> None:
    """A deployment brought the model at FP16 and a workflow at FP32: the workflow, changed here, is at FP32 still."""

    def came(kind: str, name: str, precision: str, sha: str, **extra: Any) -> Path:
        folder = make_bundle(home, kind, name, model_id="m-1", sha256=sha * 64, extra=extra)
        manifest = json.loads((folder / "bundle.json").read_text())
        manifest["models"][0]["precision"] = precision
        (folder / "bundle.json").write_text(json.dumps(manifest))
        return folder

    def block(precision: str | None) -> dict[str, Any]:
        g = graph("m-1")
        g["nodes"][1]["config"]["precision"] = precision
        return g

    came("deployment", "porch", "fp16", "a", pulled_at="2026-12-02T00:00:00Z")
    folder = came("workflow", "gate", "fp32", "b", graph="graph.json")
    (folder / "graph.json").write_text(json.dumps(block("fp32")))

    def runs(precision: str | None) -> tuple[str, str]:
        _workflows.save(home, "gate", {**block(precision), "note": str(precision)})
        [model] = _workflows.ready(home, "gate").models
        return model["precision"], model["sha256"][0]

    assert runs("fp32") == ("fp32", "b"), "as somebody chose"
    assert runs("fp16") == ("fp16", "a")
    assert runs(None) == ("fp16", "a"), "none named is the default"
    # added since, at the other precision: what it names is still here, so nothing is made again
    assert runs("fp32") == ("fp16", "a"), "its own FP32 program went with the version that had it"
    keep(home, sha256="c" * 64)
    made = _workflows.ready(home, "gate").local_version
    assert _workflows.ready(home, "gate").local_version == made, "made once, not at every run"


def test_a_model_kept_for_another_kind_of_device_never_stands_in_for_this_ones(
    hub: Hub, home: LocalHome
) -> None:
    keep(home, sha256="d" * 64, pulled_at="2026-12-01T00:00:00Z")
    keep(home, "For the server", accelerator="cuda", pulled_at="2026-12-02T00:00:00Z")
    made = call(hub, "POST", "/api/local/deployments", body={"model": "m-1"}).json()
    assert made["accelerator"] == "silicon" and made["name"] == "Street detector"
    named = call(hub, "POST", "/api/local/deployments", body={"model": "For the server"}).json()
    assert named["accelerator"] == "cuda", "asked for by its name, it is made for that device"


def test_a_model_removed_leaves_what_was_made_of_it(hub: Hub, home: LocalHome) -> None:
    keep(home)
    call(hub, "POST", "/api/local/deployments", body={"model": "Street detector", "name": "porch"})
    assert call(hub, "DELETE", "/api/local/models/Street%20detector").status == 200
    assert (home.bundle("deployment", "porch").dir / "bundle.json").is_file()
    left = call(hub, "GET", "/api/local/models").json()["data"]
    assert [(m["name"], m["added"]) for m in left] == [("street-detector", False)]
    assert call(hub, "DELETE", "/api/local/models/Street%20detector").status == 404


# ------------------------------------------------------------------------------------------------ workflows


def test_a_workflow_is_begun_saved_and_run_on_the_device(hub: Hub, home: LocalHome) -> None:
    """Saved whether or not it can run yet, its reason said; run, a version is made of it, over the models here."""
    keep(home)
    begun = call(
        hub, "POST", "/api/local/workflows", body={"name": "Gate counter", "graph": graph()}
    )
    assert begun.status == 201, begun.body
    assert begun.json()["why"] == "Add a Model block to run this workflow."
    assert (begun.json()["runs"], begun.json()["edited"]) == (False, True)
    [row] = call(hub, "GET", "/api/local/bundles?kind=workflow").json()["data"]
    assert (row["name"], row["draft"], row["why"]) == ("Gate counter", True, begun.json()["why"])
    early = call(hub, "POST", "/api/local/bundles/workflow/Gate%20counter/session")
    assert early.status == 409 and early.json()["code"] == "not_runnable"
    assert "Add a Model block" in early.json()["detail"]
    saved = call(
        hub, "PUT", "/api/local/workflows/Gate%20counter", body={"graph": graph("m-1")}
    ).json()
    assert saved["why"] is None and saved["graph"] == graph("m-1")
    ran = call(
        hub,
        "POST",
        "/api/local/bundles/workflow/Gate%20counter/session",
        body={"source": "camera"},
    )
    assert ran.status == 200, ran.body
    bundle = home.bundle("workflow", "Gate counter")
    assert bundle.models[0]["model_id"] == "m-1" and bundle.models[0]["id"] == "m0"
    assert spec_of(home, "Gate counter")["models"][0]["precision"] == "fp16", "as it is kept here"
    [row] = call(hub, "GET", "/api/local/bundles?kind=workflow").json()["data"]
    assert (row["draft"], row["running"]) == (False, True)
    opened = call(hub, "GET", "/api/local/workflows/Gate%20counter").json()
    assert (opened["graph"], opened["runs"], opened["edited"]) == (graph("m-1"), True, False)
    call(hub, "DELETE", "/api/local/bundles/workflow/Gate%20counter/session")


def test_a_workflow_is_made_of_the_models_kept_for_this_device(hub: Hub, home: LocalHome) -> None:
    """One kept for a Linux + CUDA device (to carry to it) is no model a Mac's workflow can run."""
    keep(home, "For the server", accelerator="cuda")
    said = call(hub, "POST", "/api/local/workflows", body={"name": "gate", "graph": graph("m-1")})
    assert said.json()["why"] == "m-1 is not on this device."
    keep(home, sha256="d" * 64)
    assert call(hub, "GET", "/api/local/workflows/gate").json()["why"] is None
    call(hub, "POST", "/api/local/workflows/gate/version")
    [model] = home.bundle("workflow", "gate").models
    assert model["sha256"] == "d" * 64, "the one this device runs"


def test_an_edit_never_touches_a_run_and_the_next_one_takes_it(hub: Hub, home: LocalHome) -> None:
    keep(home)
    keep(home, "Signs", "m-2")
    path = "/api/local/bundles/workflow/gate/session"
    call(hub, "POST", "/api/local/workflows", body={"name": "gate", "graph": graph("m-1")})
    call(hub, "POST", path, body={"source": "camera"})
    first, session = (
        home.bundle("workflow", "gate").local_version,
        hub.sessions.get("workflow", "gate"),
    )
    call(hub, "PUT", "/api/local/workflows/gate", body={"graph": graph("m-1", "m-2")})
    assert home.bundle("workflow", "gate").local_version == first
    assert session is not None and session.alive, "it runs on"
    again = call(hub, "POST", path, body={"source": "camera"})
    assert again.status == 200, again.body
    now = home.bundle("workflow", "gate")
    assert now.local_version != first and [m["model_id"] for m in now.models] == ["m-1", "m-2"]
    assert not session.alive and hub.sessions.get("workflow", "gate") is not session
    held = now.local_version
    call(hub, "POST", path, body={"source": "camera"})
    assert home.bundle("workflow", "gate").local_version == held, (
        "nothing changed: the same version"
    )
    call(hub, "DELETE", path)


def test_the_pages_run_asks_for_the_version_first(hub: Hub, home: LocalHome) -> None:
    keep(home)
    call(hub, "POST", "/api/local/workflows", body={"name": "gate", "graph": graph("m-9")})
    assert call(hub, "GET", "/api/local/bundles/workflow/gate").status == 404
    refused = call(hub, "POST", "/api/local/workflows/gate/version")
    assert refused.status == 409 and refused.json()["detail"] == "m-9 is not on this device."
    call(hub, "PUT", "/api/local/workflows/gate", body={"graph": graph("m-1")})
    made = call(hub, "POST", "/api/local/workflows/gate/version")
    assert made.status == 200 and made.json()["kind"] == "workflow", made.body
    assert call(hub, "GET", "/api/local/bundles/workflow/gate").status == 200


def test_a_workflow_that_runs_as_a_service_keeps_its_version_until_its_service_is_started(
    hub: Hub, home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep(home)
    keep(home, "Signs", "m-2")
    _workflows.create(home, "gate", graph("m-1"))
    first = _workflows.ready(home, "gate").local_version
    _workflows.save(home, "gate", graph("m-2"))
    monkeypatch.setattr(Services, "running", lambda *_a: True)
    assert hub.ready("workflow", "gate").local_version == first
    monkeypatch.setattr(Services, "describe", lambda *_a: None)
    assert hub.ready("workflow", "gate", serving=True).local_version != first


def test_a_persons_last_word_counts(home: LocalHome, compiler: Path) -> None:
    """A rollback runs the version it names, an edit after it runs what was saved, and a model refreshed meanwhile is
    taken by a workflow made here - but by none a person rolled back."""
    keep(home)
    keep(home, "Signs", "m-2")
    _workflows.create(home, "gate", graph("m-1"))
    one = _workflows.ready(home, "gate").local_version
    _workflows.save(home, "gate", graph("m-1", "m-2"))
    two = _workflows.ready(home, "gate").local_version
    assert one != two and _workflows.ready(home, "gate").local_version == two
    _workflows.save(home, "gate", graph("m-2"))  # changed again, and never run
    rollback(home, "workflow", "gate")
    assert _workflows.ready(home, "gate").local_version == one
    assert _workflows.get(home, "gate")["graph"] == graph("m-1"), "the builder shows what runs"
    keep_again = home.root / "models" / "Street detector" / "bundle.json"
    manifest = json.loads(keep_again.read_text())
    manifest["models"][0]["sha256"] = "d" * 64
    keep_again.write_text(json.dumps(manifest))
    assert _workflows.ready(home, "gate").local_version == one, "rolled back to, so it stays"
    _workflows.save(home, "gate", graph("m-1", "m-2"))
    three = _workflows.ready(home, "gate")
    assert three.local_version not in (one, two) and three.models[0]["sha256"] == "d" * 64
    manifest["models"][0]["sha256"] = "e" * 64
    keep_again.write_text(json.dumps(manifest))
    assert _workflows.ready(home, "gate").models[0]["sha256"] == "e" * 64, "the model as it is now"


def test_a_workflow_is_renamed_with_its_logs(hub: Hub, home: LocalHome) -> None:
    keep(home)
    call(hub, "POST", "/api/local/workflows", body={"name": "gate", "graph": graph("m-1")})
    _workflows.ready(home, "gate")
    (home.logs_dir("workflow", "gate") / "run-1").mkdir(parents=True)
    call(hub, "POST", "/api/local/workflows", body={"name": "dock", "graph": graph()})
    taken = call(hub, "PUT", "/api/local/workflows/gate", body={"name": "dock"})
    assert taken.status == 409 and taken.json()["code"] == "name_taken"
    renamed = call(
        hub, "PUT", "/api/local/workflows/gate", body={"name": "Gate 2", "graph": graph()}
    )
    assert renamed.status == 200 and renamed.json()["name"] == "Gate 2", renamed.body
    assert home.bundle("workflow", "Gate 2").name == "Gate 2"
    assert (home.logs_dir("workflow", "Gate 2") / "run-1").is_dir()
    assert _workflows.names(home) == ["Gate 2", "dock"]
    assert call(hub, "GET", "/api/local/workflows/gate").status == 404
    assert _workflows.rename(home, "Gate 2", "gate 2") == "gate 2", "a change of case alone"
    assert _workflows.names(home) == ["dock", "gate 2"]
    call(hub, "POST", "/api/local/bundles/workflow/gate%202/session")
    call(hub, "PUT", "/api/local/workflows/gate%202", body={"graph": graph("m-1")})
    call(hub, "POST", "/api/local/bundles/workflow/gate%202/session")
    opened = call(hub, "PUT", "/api/local/workflows/gate%202", body={"name": "other"})
    assert opened.status == 409, (
        "its Run view is open: its engine reads the version from where it is"
    )
    call(hub, "POST", "/api/local/bundles/workflow/gate%202/session", body={"source": "camera"})
    running = call(hub, "PUT", "/api/local/workflows/gate%202", body={"name": "other"})
    assert running.status == 409 and running.json()["code"] == "running"
    assert call(hub, "DELETE", "/api/local/workflows/gate%202").json()["code"] == "running"
    call(hub, "DELETE", "/api/local/bundles/workflow/gate%202/session")
    assert call(hub, "DELETE", "/api/local/workflows/gate%202").status == 200
    assert call(hub, "DELETE", "/api/local/workflows/dock").status == 200, "one never run, too"
    assert _workflows.names(home) == []


def test_a_folder_of_somebody_elses_is_never_taken_for_a_workflow_being_built(
    home: LocalHome, compiler: Path, fake_engine: Path
) -> None:
    keep(home)
    _workflows.create(home, "gate", graph("m-1"))
    notes = home.kind_dir("workflow") / "gate" / "notes.txt"
    notes.write_text("mine")
    with pytest.raises(LocalConflictError, match="is in the way"):
        _workflows.ready(home, "gate")
    assert notes.read_text() == "mine"


def test_what_is_no_workflow_is_refused_in_words(hub: Hub, home: LocalHome) -> None:
    keep(home)
    for body in (
        {"name": "gate"},
        {"name": "gate", "graph": []},
        {"name": "gate", "graph": {"nodes": 3}},
        {"name": "../gate", "graph": graph()},
        {"name": "gate", "graph": graph(), "source": "camera"},
    ):
        assert call(hub, "POST", "/api/local/workflows", body=body).status == 400, body
    assert _workflows.names(home) == []
    call(hub, "POST", "/api/local/workflows", body={"name": "gate", "graph": graph()})
    again = call(hub, "POST", "/api/local/workflows", body={"name": "gate", "graph": graph()})
    assert again.status == 409 and again.json()["code"] == "name_taken"
    big = {**graph(), "note": "x" * (_workflows.MAX_GRAPH_BYTES + 1)}
    with pytest.raises(LocalInputError, match="too large"):
        _workflows.save(home, "gate", big)
    with pytest.raises(LocalNotFoundError):
        _workflows.save(home, "nothing", graph())


def test_a_pulled_workflow_opens_in_the_builder_and_changed_is_this_devices_own(
    home: LocalHome, compiler: Path, fake_engine: Path
) -> None:
    from pictograph.local._pull import check_name_free

    keep(home)
    folder = make_bundle(
        home,
        "workflow",
        "gate",
        model_id="m-1",
        extra={"graph": "graph.json", "source": {"type": "workflow", "id": "w-1", "name": "gate"}},
    )
    theirs = {"type": "workflow", "id": "w-1", "name": "gate"}
    (folder / "graph.json").write_text(json.dumps(graph("m-1")))
    assert _workflows.get(home, "gate")["graph"] == graph("m-1")
    first = _workflows.ready(home, "gate")
    assert first.source["id"] == "w-1", "untouched, it is the platform's"
    check_name_free(home, "workflow", "gate", theirs)  # and a refresh of it goes ahead
    _workflows.save(home, "gate", graph("m-1"))
    check_name_free(
        home, "workflow", "gate", theirs
    )  # opened and saved as it was, it is theirs still
    _workflows.save(home, "gate", graph())
    for _ in range(2):  # changed and not run yet, then run
        with pytest.raises(LocalConflictError, match="made or changed here"):
            check_name_free(home, "workflow", "gate", theirs)
        _workflows.save(home, "gate", graph("m-1", "m-1"))
        own = _workflows.ready(home, "gate")
        assert not any(own.source.values()), "nothing on the platform to refresh it from"


def test_a_workflow_pulled_before_its_graph_came_with_it_runs_as_it_is(
    hub: Hub, home: LocalHome
) -> None:
    make_bundle(home, "workflow", "gate", model_id="m-1")
    opened = call(hub, "GET", "/api/local/workflows/gate").json()
    assert (opened["graph"], opened["runs"], opened["why"]) == (None, True, None)
    assert _workflows.ready(home, "gate").source["id"] == "dep-1"


# ------------------------------------------------------------------------------------------------ marks and stills


def raw(
    hub: Hub, method: str, path: str, data: bytes, content_type: str, *, name: str = ""
) -> Answer:
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", hub.port, timeout=10)
    conn.request(
        method,
        path,
        body=data,
        headers={
            "X-Pictograph-Local": hub.token,
            "X-Pictograph-Local-Name": name,
            "Content-Type": content_type,
        },
    )
    said = conn.getresponse()
    out = Answer(said.status, {k.lower(): v for k, v in said.getheaders()}, said.read())
    conn.close()
    return out


def test_a_workflow_draws_the_watermark_it_is_given_else_the_default(
    hub: Hub, home: LocalHome
) -> None:
    keep(home)
    png = b"\x89PNG\r\n\x1a\n" + b"mine" * 9
    kept = raw(hub, "POST", "/api/local/marks", png, "image/png")
    assert kept.status == 201, kept.body
    uri = kept.json()["uri"]
    file = uri.removeprefix("mark:")
    assert raw(hub, "GET", f"/api/local/marks/{file}", b"", "").body == png
    for bad in ("../config.json", "x.png", "a" * 64 + ".svg"):
        path = "/api/local/marks/" + bad.replace("/", "%2F")
        assert raw(hub, "GET", path, b"", "").status == 404, bad
        assert _workflows.mark_file(home, "mark:" + bad) is None
    assert raw(hub, "POST", "/api/local/marks", b"<svg/>", "image/svg+xml").status == 400
    assert raw(hub, "POST", "/api/local/marks", b"", "image/png").status == 413

    def drawn(**config: Any) -> bytes | None:
        g = graph("m-1")
        g["nodes"].append({"id": "v", "type": "visualize", "config": config})
        _workflows.save(home, "gate", g)
        bundle = _workflows.ready(home, "gate")
        mark = bundle.manifest.get("mark")
        return (bundle.dir / mark["file"]).read_bytes() if mark else None

    _workflows.create(home, "gate", graph("m-1"))
    assert _workflows.ready(home, "gate").manifest["mark"] is None, "no Visualize block, no mark"
    default = drawn()
    assert default is not None and default.startswith(b"\x89PNG") and default != png
    assert drawn(watermark_gcs_uri=uri) == png
    assert drawn(watermark_gcs_uri="gs://bucket/theirs.png", x=1) == png, "the one it came with"


def test_a_workflow_keeps_the_picture_its_lines_are_drawn_on(hub: Hub, home: LocalHome) -> None:
    keep(home)
    _workflows.create(home, "gate", graph("m-1"))
    path = "/api/local/workflows/gate/frame"
    assert call(hub, "GET", path).status == 404, "none yet"
    taken = call(hub, "POST", path, body={"source": "camera:1", "name": "Dock camera"})
    assert taken.status == 200 and taken.headers["content-type"] == "image/jpeg", taken.body
    assert taken.body.startswith(b"\xff\xd8") and b"camera:1" in taken.body
    assert taken.headers["x-pictograph-local-name"] == "Dock%20camera"
    first = home.bundle("workflow", _workflows.ready(home, "gate").name)
    assert call(hub, "GET", path).body == taken.body, "with its first version, too"
    assert first.dir.is_dir() and taken.headers["x-pictograph-local-at"]
    given = raw(hub, "PUT", path, b"\x89PNG mine", "image/png", name="r%C3%A9sum%C3%A9.png")
    assert given.status == 200 and given.headers["content-type"] == "image/png"
    assert call(hub, "GET", path).body == b"\x89PNG mine"
    assert call(hub, "GET", path).headers["x-pictograph-local-name"] == "r%C3%A9sum%C3%A9.png"
    none = call(hub, "POST", path, body={"source": "camera:9"})
    assert none.status == 502 and "camera:9 is not on this device" in none.json()["detail"]
    assert call(hub, "GET", path).body == b"\x89PNG mine", "what was there stays"
    secret = call(hub, "POST", path, body={"source": "rtsp://me:hunter2@cam/live"})
    assert secret.status == 200 and "hunter2" not in secret.headers["x-pictograph-local-name"]
    for bad in ({}, {"source": 3}, {"source": ""}, {"source": "camera", "out": "/tmp/x"}):
        assert call(hub, "POST", path, body=bad).status == 400, bad
    assert raw(hub, "PUT", path, b"<svg/>", "image/svg+xml").status == 400
    assert raw(hub, "PUT", path, b"", "image/png").status == 413
    assert (
        call(hub, "POST", "/api/local/workflows/no/frame", body={"source": "camera"}).status == 404
    )


def test_a_streams_address_is_never_a_word_of_the_engine(
    home: LocalHome, fake_engine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every user of the device can read a running program's words, and an address can carry a password."""
    from pictograph.local import _frames

    argv: list[list[str]] = []
    real = _frames.subprocess.run

    def run(words: list[str], **kw: Any) -> Any:
        argv.append(words)
        assert kw["env"][_engine.SOURCE_ENV] == "rtsp://me:hunter2@cam/live"
        return real(words, **kw)

    monkeypatch.setattr(_frames.subprocess, "run", run)
    assert _frames.frame_of(home, "rtsp://me:hunter2@cam/live").startswith(b"\xff\xd8")
    assert "hunter2" not in " ".join(argv[0])


# ------------------------------------------------------------------------------------------------ the compiler


def test_an_engine_with_no_compiler_says_what_to_do(
    home: LocalHome, fake_engine: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep(home)
    with pytest.raises(EngineNotFoundError, match="has no workflow compiler") as none:
        _workflows.create(home, "gate", graph("m-1"))
    assert "pip install -U" in str(none.value.fix)
    other = tmp_path / "sets" / "cpython-399"
    other.mkdir(parents=True)
    monkeypatch.setenv("PICTOGRAPH_LOCAL_COMPILER", str(tmp_path / "sets"))
    with pytest.raises(EngineNotFoundError, match="no workflow compiler for Python 3"):
        _workflows.get(home, "gate")


# ------------------------------------------------------------------------------------------------ programs


def test_after_an_update_every_model_is_made_ready_again_in_the_background(
    home: LocalHome, fake_engine: Path, compiler: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep(home)
    keep(home, "Signs", "m-2")
    make_bundle(home, "deployment", "porch", model_id="m-1")
    make_bundle(home, "deployment", "far", model_id="m-3", sha256=SHA["m-3"], accelerator="cuda")
    old = home.programs_dir / ("f" * 64)
    old.mkdir(parents=True)
    os.utime(old, (1, 1))
    monkeypatch.setenv("FAKE_ENGINE_VERSION", "0.1.7")
    with Hub(home, port=0) as hub:
        prepared: list[str] = []
        real, gate, busy = hub.prepare, threading.Event(), threading.Event()

        def prepare(bundle: Any) -> None:
            gate.wait(10)
            prepared.append(f"{bundle.kind}/{bundle.name}")
            real(bundle)

        hub.keeper._prepare = prepare
        hub.keeper._busy = busy.is_set
        monkeypatch.setattr(_programs, "WAIT_S", 0.01)
        hub.keep_ready()
        deadline = time.time() + 60
        while not hub.preparing():
            assert time.time() < deadline, "it never began"
            time.sleep(0.01)
        assert hub.preparing() == {SHA["m-1"], SHA["m-2"]}, "this device's alone, each once"
        rows = call(hub, "GET", "/api/local/bundles").json()["data"]
        assert {r["name"]: r["preparing"] for r in rows} == {"porch": True, "far": False}
        assert all(m["preparing"] for m in call(hub, "GET", "/api/local/models").json()["data"][:2])
        assert not old.exists(), "what nothing here names is let go"
        busy.set()  # something runs: nothing more is prepared until it ends
        gate.set()
        while not prepared:
            time.sleep(0.01)
        time.sleep(0.1)
        assert prepared == ["deployment/porch"], "what runs first, and one at a time"
        busy.clear()
        hub.keeper.wait(10)
        assert prepared == ["deployment/porch", "model/Signs"] and not hub.preparing()
        by = {"engine": "0.1.7", "os": "Version 27.2"}
        assert _programs.made_by(home, SHA["m-1"]) == by
        assert _programs.stale(home, by, "silicon") == [], "and nothing is left to do"
        monkeypatch.setenv("FAKE_ENGINE_ARGV", str(home.root / "argv.json"))
        _library.deploy(home, _library.find(home, "Signs"), prepare=hub.prepare)
        assert not (home.root / "argv.json").exists(), "a program that is ready is not made again"


def test_a_bundle_is_ready_when_each_of_its_programs_is(home: LocalHome) -> None:
    by, before = {"engine": "0.1.7", "os": "now"}, {"engine": "0.1.6", "os": "now"}
    folder = make_bundle(home, "workflow", "gate", sha256="a" * 64)
    manifest = json.loads((folder / "bundle.json").read_text())
    manifest["models"].append({**manifest["models"][0], "sha256": "b" * 64})
    (folder / "bundle.json").write_text(json.dumps(manifest))
    gate = home.bundle("workflow", "gate")
    for sha, made in (("a" * 64, by), ("b" * 64, before)):
        (home.programs_dir / sha).mkdir(parents=True)
        (home.programs_dir / sha / "prepared.json").write_text(json.dumps(made))
        assert not _programs.is_ready(home, gate, by), sha[0]
    (home.programs_dir / ("b" * 64) / "prepared.json").write_text(json.dumps(by))
    assert _programs.is_ready(home, gate, by)


def test_offline_the_platforms_models_are_not_asked_for(home: LocalHome) -> None:
    from pictograph.local._registry import registry

    home.set_mode("offline")
    with pytest.raises(LocalConflictError, match="offline"):
        registry(object(), home, "models")  # type: ignore[arg-type]  # (asked, it would fail as no client)


def test_a_program_is_kept_while_any_version_names_it(home: LocalHome) -> None:
    keep(home)
    for sha in (SHA["m-1"], SHA["m-2"]):
        (home.programs_dir / sha).mkdir(parents=True)
        os.utime(home.programs_dir / sha, (1, 1))
    fresh = home.programs_dir / SHA["m-3"]
    fresh.mkdir()
    assert _programs.prune(home) == [SHA["m-2"]], "one just made is being pulled now"
    assert fresh.is_dir()
    versions = home.root / "models" / "Street detector" / "versions.json"
    os.utime(fresh, (1, 1))
    versions.write_text("{not json")
    assert _programs.prune(home) == [], "what cannot be read may name any of them"
    versions.unlink()
    home.delete("model", "Street detector")
    assert list(home.programs_dir.iterdir()) == [], "gone with the last thing that named them"
