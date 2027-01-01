"""``pictograph deployments stream``: live video through a deployment, each frame's result one JSON
line, and the stream stopped when the command ends.

These drive the REAL client: the open, the stop and the account lookup over a mocked HTTP
transport, and the results over a real local WebSocket (``tests/unit/stream_server.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from pictograph.cli._app import app
from pictograph.cli._errors import ExitCode
from pictograph.resources import _deployment_stream
from tests.unit.stream_server import (
    SESSION_PATH,
    Connection,
    ResultsServer,
    box,
    frame,
    opened,
    serve_results,
    stats_message,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pytest_httpx import HTTPXMock

BASE = "https://api.test.local"
DEP = "d1111111-1111-1111-1111-111111111111"
TOKEN = "pk_deploy_tok"  # noqa: S105 - test fixture, not a real secret


@pytest.fixture
def results() -> Iterator[ResultsServer]:
    with serve_results() as server:
        yield server


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setenv("PICTOGRAPH_API_KEY", "pk_live_test")
    monkeypatch.setenv("PICTOGRAPH_BASE_URL", BASE)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_deployment_stream, "_backoff", lambda _drops: 0.0)
    runner = CliRunner()
    return lambda *args: runner.invoke(app, ["deployments", "stream", *args])


def _open_and_stop(httpx_mock: HTTPXMock, results: ResultsServer, kind: str = "rtsp") -> None:
    httpx_mock.add_response(method="POST", url=results.sessions, status_code=201, json=opened(kind))
    httpx_mock.add_response(
        method="DELETE", url=f"{results.origin}{SESSION_PATH}", json={"stopped": True}
    )


def _lines(stdout: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stdout.splitlines() if line.strip()]


def test_it_prints_each_frame_as_a_json_line_and_stops_the_stream(
    httpx_mock: HTTPXMock, results: ResultsServer, run: Any
) -> None:
    _open_and_stop(httpx_mock, results)
    stats = {"type": "stats", "sources": [{"frames": 1}]}
    results.script = [
        Connection(
            messages=[stats, frame(0, box("car", 0.9)), frame(1), frame(2)],
            reason="no request for 30 s",
        )
    ]
    res = run(
        DEP,
        "rtsp://cam.example.com/live",
        "--token",
        TOKEN,
        "--endpoint",
        results.endpoint,
        "--frames",
        "2",
    )
    assert res.exit_code == 0, res.output
    lines = _lines(res.stdout)
    assert [m["frame"] for m in lines] == [0, 1]
    assert lines[0]["pictograph"]["annotations"][0]["name"] == "car"
    assert "Watch at" in res.stderr and f"{SESSION_PATH}/whep" in res.stderr
    requests = httpx_mock.get_requests()
    assert [r.method for r in requests] == ["POST", "DELETE"]
    assert json.loads(requests[0].content) == {
        "source": {"kind": "rtsp", "uri": "rtsp://cam.example.com/live"},
        "overlay": True,
        "stream": True,
    }
    assert all(r.headers["Authorization"] == f"Bearer {TOKEN}" for r in requests)


def test_an_rtsp_cameras_transport_and_buffer_mode_go_with_its_open(
    httpx_mock: HTTPXMock, results: ResultsServer, run: Any
) -> None:
    # B579 slice 2b: a recording streamed over a TCP-only tunnel, timed by its sender's clock.
    _open_and_stop(httpx_mock, results)
    results.script = [Connection(messages=[frame(0)], reason="no request for 30 s")]
    res = run(
        DEP,
        "rtsp://recorder.example.com:8554/clip",
        "--token",
        TOKEN,
        "--endpoint",
        results.endpoint,
        "--frames",
        "1",
        "--transport",
        "tcp",
        "--buffer-mode",
        "none",
        "--reconnect",
        "never",
    )
    assert res.exit_code == 0, res.output
    assert json.loads(httpx_mock.get_requests()[0].content)["source"] == {
        "kind": "rtsp",
        "uri": "rtsp://recorder.example.com:8554/clip",
        "transport": "tcp",
        "buffer_mode": "none",
        "reconnect": "never",
    }


def test_a_stalled_stream_fails_with_its_exit_code_and_is_stopped(
    httpx_mock: HTTPXMock, results: ResultsServer, run: Any
) -> None:
    _open_and_stop(httpx_mock, results)
    results.script = [
        Connection(
            messages=[frame(0), stats_message(quiet=3.0, heartbeat=True), 2.0],
            reason="its source ended",
        )
    ]
    res = run(
        DEP,
        "rtsp://camera.example.com/live",
        "--token",
        TOKEN,
        "--endpoint",
        results.endpoint,
        "--idle-timeout",
        "0.5",
        "--json",
    )
    assert res.exit_code == ExitCode.UNAVAILABLE, res.output
    assert [m["frame"] for m in _lines(res.stdout)] == [0], "its frames printed until it stalled"
    error = json.loads(res.stderr.strip().splitlines()[-1])["error"]
    assert error["code"] == "stream_stalled"
    assert error["type"] == "StreamStalledError"
    assert error["details"]["alive"] is True
    assert 3.4 <= error["details"]["quiet_s"] < 5.0
    assert "the camera sends nothing" in error["message"]
    # The stream was stopped on the way out (it is billed while it runs).
    deletes = [r for r in httpx_mock.get_requests() if r.method == "DELETE"]
    assert len(deletes) == 1


def test_without_an_idle_timeout_a_stall_is_waited_through(
    httpx_mock: HTTPXMock, results: ResultsServer, run: Any
) -> None:
    _open_and_stop(httpx_mock, results)
    results.script = [
        Connection(
            messages=[frame(0), stats_message(quiet=3.0, heartbeat=True), frame(1)],
            reason="its source ended",
        )
    ]
    res = run(
        DEP, "rtsp://camera.example.com/live", "--token", TOKEN, "--endpoint", results.endpoint
    )
    assert res.exit_code == 0, res.output
    assert [m["frame"] for m in _lines(res.stdout)] == [0, 1]


def test_all_prints_every_message(httpx_mock: HTTPXMock, results: ResultsServer, run: Any) -> None:
    _open_and_stop(httpx_mock, results)
    stats = {"type": "stats", "sources": [{"frames": 1}]}
    results.script = [Connection(messages=[stats, frame(0)], reason="its source ended")]
    res = run(
        DEP,
        "rtsp://cam.example.com/live",
        "--token",
        TOKEN,
        "--endpoint",
        results.endpoint,
        "--all",
    )
    assert res.exit_code == 0, res.output
    assert [m["type"] for m in _lines(res.stdout)] == ["stats", "frame"]
    assert "the camera stopped sending" in res.stderr


def test_a_whip_stream_says_where_to_send_the_video(
    httpx_mock: HTTPXMock, results: ResultsServer, run: Any
) -> None:
    _open_and_stop(httpx_mock, results, kind="whip")
    results.script = [Connection(messages=[frame(0)], reason="its source ended")]
    res = run(DEP, "whip", "--token", TOKEN, "--endpoint", results.endpoint, "--no-overlay")
    assert res.exit_code == 0, res.output
    assert f"Send the video to {results.origin}{SESSION_PATH}/whip" in res.stderr
    assert json.loads(httpx_mock.get_requests()[0].content) == {
        "source": {"kind": "whip"},
        "overlay": False,
        "stream": True,
    }


def test_no_stream_opens_it_with_its_live_view_off(
    httpx_mock: HTTPXMock, results: ResultsServer, run: Any
) -> None:
    """B607: --no-stream - its results come, no picture is drawn or encoded."""
    _open_and_stop(httpx_mock, results)
    results.script = [Connection(messages=[frame(0)], reason="its source ended")]
    res = run(
        DEP,
        "rtsp://cam.example.com/live",
        "--token",
        TOKEN,
        "--endpoint",
        results.endpoint,
        "--no-stream",
    )
    assert res.exit_code == 0, res.output
    assert json.loads(httpx_mock.get_requests()[0].content) == {
        "source": {"kind": "rtsp", "uri": "rtsp://cam.example.com/live"},
        "overlay": True,
        "stream": False,
    }
    assert [m["frame"] for m in _lines(res.stdout)] == [0]


def test_a_name_is_resolved_with_the_account_key(
    httpx_mock: HTTPXMock, results: ResultsServer, run: Any
) -> None:
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/deployments/{DEP}",
        json={
            "deployment": {
                "id": DEP,
                "organization_id": "org",
                "model_id": "m",
                "name": "shelf",
                "status": "active",
                "region": "us-west",
                "compute_type": "gpu",
                "gpu_type": "t4",
                "precision": "fp32",
                "min_containers": 0,
                "max_containers": 1,
                "scaledown_window": 60,
                "endpoint_url": results.endpoint,
            }
        },
    )
    _open_and_stop(httpx_mock, results)
    results.script = [Connection(messages=[frame(0)], reason="its source ended")]
    res = run(DEP, "rtsp://cam.example.com/live", "--token", TOKEN)
    assert res.exit_code == 0, res.output
    assert [m["frame"] for m in _lines(res.stdout)] == [0]


def test_a_full_deployment_is_a_rate_limit_with_what_to_do(
    httpx_mock: HTTPXMock, results: ResultsServer, run: Any
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=results.sessions,
        status_code=429,
        json={"error": "stream_limit", "stream_limit": 4},
    )
    res = run(DEP, "whip", "--token", TOKEN, "--endpoint", results.endpoint)
    assert res.exit_code == ExitCode.RATE_LIMITED
    assert "max_containers" in res.output


def test_a_source_that_is_not_a_camera_is_refused_before_any_request(
    httpx_mock: HTTPXMock, results: ResultsServer, run: Any
) -> None:
    res = run(
        DEP,
        "http://user:secret@cam.example.com/x",
        "--token",
        TOKEN,
        "--endpoint",
        results.endpoint,
    )
    assert res.exit_code != 0
    assert "secret" not in res.output
    assert httpx_mock.get_requests() == []


def test_confidence_opens_the_stream_at_it(
    httpx_mock: HTTPXMock, results: ResultsServer, run: Any
) -> None:
    """pictograph-prt D-104: --confidence - the model's confidence as the stream opens."""
    httpx_mock.add_response(
        method="POST",
        url=results.sessions,
        status_code=201,
        json={**opened(), "confidence": 0.65},
    )
    httpx_mock.add_response(
        method="DELETE", url=f"{results.origin}{SESSION_PATH}", json={"stopped": True}
    )
    results.script = [Connection(messages=[frame(0)], reason="its source ended")]
    res = run(
        DEP,
        "rtsp://cam.example.com/live",
        "--token",
        TOKEN,
        "--endpoint",
        results.endpoint,
        "--confidence",
        "0.65",
    )
    assert res.exit_code == 0, res.output
    assert json.loads(httpx_mock.get_requests()[0].content)["confidence"] == 0.65
    assert "Confidence: 0.65." in res.stderr


# ── a deployment's stream writes its Passive capture (2026-11-15) ────────────────────────────────────────────────


def test_a_streams_passive_capture_goes_with_its_open_and_it_says_what_it_writes(
    httpx_mock: HTTPXMock, results: ResultsServer, run: Any
) -> None:
    """Noah: "Deployments - add identical "Output" section / support for passive capture" - --outputs, as a
    workflow's stream takes it, held to what a deployment writes; its open answers what it writes."""
    asked = {
        "passive_capture": {"dataset": "Yard", "every_s": 10},
        "active_capture": {"dataset": "Seen", "every_s": 2, "classes": ["person"]},
    }
    httpx_mock.add_response(
        method="POST",
        url=results.sessions,
        status_code=201,
        json={
            **opened("rtsp"),
            "outputs": {
                "passive_capture": {
                    "dataset": "p-1",
                    "dataset_name": "Yard",
                    "directory": "/",
                    "folder": "/",
                    "every_s": 10,
                },
                "active_capture": {
                    "dataset": "p-2",
                    "dataset_name": "Seen",
                    "directory": "/",
                    "folder": "/people",
                    "every_s": 2,
                    "classes": ["person"],
                },
            },
        },
    )
    httpx_mock.add_response(
        method="DELETE", url=f"{results.origin}{SESSION_PATH}", json={"stopped": True}
    )
    results.script = [Connection(messages=[frame(0)], reason="its source ended")]
    res = run(
        DEP,
        "rtsp://cam.example.com/live",
        "--token",
        TOKEN,
        "--endpoint",
        results.endpoint,
        "--outputs",
        json.dumps(asked),
    )
    assert res.exit_code == 0, res.output
    sent = json.loads(httpx_mock.get_requests()[0].content)["outputs"]
    assert sent["passive_capture"]["dataset"] == "Yard" and sent["passive_capture"]["every_s"] == 10
    assert sent["active_capture"]["classes"] == ["person"]
    assert {k for k, v in sent.items() if v} == set(asked), "nothing else on"
    said = " ".join(res.stderr.split())
    assert "The stream writes: Passive capture -> Yard /, Active capture -> Seen /people" in said


@pytest.mark.parametrize(
    ("outputs", "name"),
    [
        ({"event_capture": {"dataset": "p-1", "events": ["condition"]}}, "Event capture"),
        ({"webhook": {"endpoint": "e-1"}}, "Send to a webhook"),
        ({"annotated_video": True}, "Write annotated video"),
    ],
)
def test_what_only_a_workflow_writes_is_a_usage_error_before_any_request(
    httpx_mock: HTTPXMock, run: Any, outputs: dict[str, Any], name: str
) -> None:
    res = run(
        DEP,
        "rtsp://cam.example.com/live",
        "--token",
        TOKEN,
        "--endpoint",
        "https://gw.test/us-east/abcd/predict",
        "--outputs",
        json.dumps(outputs),
    )
    assert res.exit_code == ExitCode.INVALID, res.output
    assert f"{name} is a workflow's" in res.output
    assert httpx_mock.get_requests() == []
