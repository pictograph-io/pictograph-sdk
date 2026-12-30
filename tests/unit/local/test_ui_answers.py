"""What the hub answers the local UI, held to the file the UI's own tests read (``hubAnswers.json``).

Both sides had their own idea of a run's log: the page's tests, its lab and its development hub answered a shape the
real hub never sends, so the page drew every logged frame empty and nothing failed (2026-12-22). Now one run, written
here with fixed inputs, is asked of the real hub in the page's own words; its answers are the file, whole. A change to
an answer fails here until the file is written again (``PICTOGRAPH_WRITE_UI_ANSWERS=1``), and the page's tests then
read what the hub says now. The file is developed beside the SDK, not in it: ``PICTOGRAPH_LOCAL_UI_ANSWERS_SOURCE``
names it (tests/conftest.py), and without that the test skips."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
from pytest_httpx import HTTPXMock

from pictograph.local import Hub, LocalHome, _workflows
from tests.conftest import ENV_LOCAL_UI_ANSWERS, companion_skip_reason, companion_source
from tests.unit.local.helpers import frame_record, make_bundle, write_run
from tests.unit.local.logwriter import envelope
from tests.unit.local.test_builder import SHA, graph, keep
from tests.unit.local.test_hub import (
    _model_row,
    call,
    platform_hub,  # noqa: F401 - a hub whose page may reach the platform
)
from tests.unit.local.test_pull import BASE

FILE = companion_source(ENV_LOCAL_UI_ANSWERS)
RUN = "1795969333-7c39d7a1"
#: This device's Pictograph local folder, wherever a test keeps one.
HOME = "/Users/you/.pictograph/local"
LOGS = f"/logs?run={RUN}&limit=50&order=asc"
#: Each answer by the name the page's tests ask for it, and the page's own request for it.
ASKED = {
    "bundle": "",
    "runs": "/runs",
    "frames": f"{LOGS}&stream=frames",
    "framesInFull": f"{LOGS}&stream=frames&full=true",
    "oneFrame": f"{LOGS}&stream=frames&full=true&engine_run={RUN}&seq=1&record_index=1",
    "events": f"{LOGS}&stream=events",
    "oneEvent": f"{LOGS}&stream=events&full=true&engine_run={RUN}&seq=1&record_index=0",
    "summary": f"/logs/summary?run={RUN}",
    "analytics": f"/analytics?run={RUN}",
}
#: What the page asks of the device itself: its models, everything made of them, a deployment that saves its frames and what
#: it has saved, and two workflows as the builder opens them - one still being built, and one kept without its graph.
OF_THE_DEVICE = {
    "models": "/api/local/models",
    "bundles": "/api/local/bundles",
    "deployment": "/api/local/bundles/deployment/dock",
    "captures": "/api/local/bundles/deployment/dock/captures",
    "workflow": "/api/local/workflows/yard",
    "workflowWithoutItsGraph": "/api/local/workflows/gate",
    "registry": "/api/local/registry/explore?q=vehicle",
}


#: Its line and its zone as the platform compiles them, drawn on a 1000 x 1000 frame, and what each of its four frames
#: counted.
LOOK = {"badge_inline": False, "badge_placement": "tc", "badge_scale": 0.7, "show_name": True}
LINE = {
    **LOOK,
    "id": "m0",
    "kind": "line",
    "name": "Gate",
    "color": "#38bdf8",
    "count_indicators": ["in", "out", "total"],
    "direction": "both",
    "flip": False,
    "frame": {"width": 1000, "height": 1000},
    "polyline": {"path": [{"x": 0, "y": 500}, {"x": 1000, "y": 500}]},
    "thickness": 1.0,
}
ZONE = {
    **LOOK,
    "id": "m1",
    "kind": "zone",
    "name": "Dock",
    "measure": "dwell",
    "color": "#a78bfa",
    "count_indicators": ["total", "avg_time"],
    "frame": {"width": 1000, "height": 1000},
    "min_dwell_s": 0.0,
    "polygon": {"paths": [[{"x": 100, "y": 100}, {"x": 400, "y": 100}, {"x": 400, "y": 400}]]},
    "thickness": 1.0,
}
#: How a pose model of it joins a person's joints.
SKELETON = {"nodes": [{"name": "neck"}, {"name": "hip"}], "edges": [[0, 1]]}
#: Its two captures, as the page's Output row saves them.
SAVES = {
    "passive_capture": {"every_s": 10, "directory": "/yard"},
    "active_capture": {
        "every_s": 2.5,
        "directory": "/people",
        "new_folder_each_run": True,
        "classes": ["car"],
    },
}
COUNTED = [
    {
        "m0": {"in": into, "out": 0, "total": into},
        "m1": {"total": 1, "avg_time": float(i), "total_time": float(i)},
    }
    for i, into in enumerate((0, 1, 1, 1))
]


def _gate(home: LocalHome) -> None:
    """A workflow with a line, a zone and a pose, and one ended run of it: four frames, a crossing, its end."""
    folder = make_bundle(
        home,
        "workflow",
        "gate",
        extra={
            "events": [
                {
                    "trigger": "crossing-1",
                    "name": "Crossing · Gate",
                    "kind": "crossing",
                    "measure": "m0",
                }
            ],
            "measures": [{"id": "m0", "name": "Gate"}],
        },
    )
    spec = json.loads((folder / "spec.json").read_text())
    spec["measures"] = [LINE, ZONE]
    (folder / "spec.json").write_text(json.dumps(spec))
    configs = json.loads((folder / "configs.json").read_text())
    configs[0]["training"] = {"keypoint_templates": {"person": SKELETON}}
    (folder / "configs.json").write_text(json.dumps(configs))

    def at(i: int) -> str:
        return f"2026-11-29T16:00:{i:02d}.000Z"

    frames = [frame_record(i, at(i), pts=float(i), measures=COUNTED[i]) for i in range(4)]
    happened = [
        {
            "type": "event",
            "ts": at(1),
            "trigger": "crossing-1",
            "event_id": "e1",
            "frame": 1,
            "pts": 1.0,
            "values": {"line_events:m0:in": 1},
            "source": "local",
        },
        {"type": "end", "ts": at(3), "source": "local", "reason": "its source ended"},
    ]
    write_run(
        home,
        RUN,
        [
            (envelope("frames", 1, frames, run=RUN), at(4)),
            (envelope("events", 1, happened, run=RUN), at(4)),
        ],
        kind="workflow",
        name="gate",
        summary={
            "run": RUN,
            "kind": "workflow",
            "name": "gate",
            "source": "/Users/you/street.mp4",
            "started_at": at(0),
            "ended_at": at(4),
            "frames": 4,
            "seconds": 4.0,
            "results_per_second": 1.0,
            "latency_ms": {"p50": 21.5, "p99": 23.0},
        },
    )


def _yard(home: LocalHome, httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch) -> None:
    """A model added, a deployment of it that saves its frames, a workflow of it still being built, and what Explore answers a
    search."""
    keep(home, "Dock vehicles", "m-1")
    dock = make_bundle(home, "deployment", "dock", model_id="m-1", sha256=SHA["m-1"])
    home.bundle("deployment", "dock").update_settings({"captures": SAVES})
    for at in ("people", "people/dock-1795969333", "yard"):
        into = dock / "outputs" / "captures" / at
        into.mkdir(parents=True, exist_ok=True)
        (into / "20261129T160001.000Z-000030.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    monkeypatch.setattr(_workflows, "_now", lambda: "2026-12-23T21:00:00Z")
    _workflows.create(home, "yard", graph("m-1", "m-3"))
    api = f"{BASE}/api/v1/developer"
    row = {
        **_model_row("m-1", "Dock vehicles"),
        "class_mapping": {"classes": ["car", "person"]},
        "metrics": {"mAP": 0.742, "note": "words"},
    }
    poses = {
        "id": "pm-1",
        "name": "Vehicle poses",
        "slug": "vehicle-poses",
        "organization": {"id": "o-2", "name": "Acme Vision", "slug": "acme-vision"},
        "model_type": "keypoint_detection",
        "architecture": "RF-DETR Keypoint",
        "class_mapping": {"classes": ["hitch", "wheel"]},
        "metrics": {"OKS": 0.81},
        "training_config": {
            "keypoint_templates": {
                "trailer": {"nodes": [{"name": "hitch"}, {"name": "wheel"}], "edges": [[0, 1]]}
            }
        },
    }
    httpx_mock.add_response(
        method="GET",
        url=re.compile(re.escape(api) + r"/models/\?.*"),
        json={"data": [row], "total": 1},
    )
    httpx_mock.add_response(
        method="GET",
        url=re.compile(re.escape(api) + r"/public/models\?.*"),
        json={"data": [poses], "total": 1},
    )


@pytest.mark.skipif(not FILE.exists(), reason=companion_skip_reason(ENV_LOCAL_UI_ANSWERS))
def test_the_uis_tests_read_what_the_hub_answers(
    platform_hub: Hub,  # noqa: F811
    home: LocalHome,
    compiler: Path,
    httpx_mock: HTTPXMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _gate(home)
    _yard(home, httpx_mock, monkeypatch)
    said: dict[str, Any] = {}
    asked = {name: f"/api/local/bundles/workflow/gate{path}" for name, path in ASKED.items()}
    for name, path in (asked | OF_THE_DEVICE).items():
        answer = call(platform_hub, "GET", path)
        assert answer.status == 200, (name, answer.body)
        said[name] = json.loads(json.dumps(answer.json()).replace(str(home.root), HOME))
    if os.environ.get("PICTOGRAPH_WRITE_UI_ANSWERS"):
        FILE.write_text(json.dumps(said, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    kept = json.loads(FILE.read_text())
    assert list(kept) == sorted(said)
    for name in said:
        assert said[name] == kept[name], (
            f"{name}: the hub answers something else now (this module's docstring)"
        )
