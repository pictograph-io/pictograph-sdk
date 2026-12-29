"""``pictograph local ...``: every command, the fake engine for the engine and the platform's routes mocked - pulls
and creates, list, get, delete, a headless run relaying the engine's lines, a run with the UI, the log read and followed
in the cloud log's record shape, the UI alone, a bench and doctor."""

from __future__ import annotations

import _thread
import hashlib
import http.client
import json
import os
import signal
import socket
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pytest_httpx import HTTPXMock
from typer.testing import CliRunner

from pictograph.cli._app import app
from pictograph.cli._errors import ExitCode
from pictograph.local import LocalHome, _records as records_module
from tests.unit.local.helpers import frame_record, make_bundle, write_run
from tests.unit.local.logwriter import RunWriter, envelope
from tests.unit.local.test_pull import ARTIFACT_URL, PROGRAM, _answer

BASE = "https://api.test.local"


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> CliRunner:
    fake_home = tmp_path / "user"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr("pictograph.cli._config.CONFIG_DIR", fake_home / ".pictograph")
    monkeypatch.setattr(
        "pictograph.cli._config.CONFIG_PATH", fake_home / ".pictograph" / "config.toml"
    )
    monkeypatch.setenv("PICTOGRAPH_API_KEY", "pk_live_test")
    monkeypatch.setenv("PICTOGRAPH_BASE_URL", BASE)
    monkeypatch.setenv("PICTOGRAPH_MAX_RETRIES", "0")
    monkeypatch.setenv("COLUMNS", "200")
    return CliRunner()


def _lines(text: str) -> list[dict[str, Any]]:
    return [json.loads(x) for x in text.splitlines() if x.startswith("{")]


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "street.mp4"
    path.write_bytes(b"not really a video")
    return path


# ------------------------------------------------------------------------------------------------------- pull / create


def test_pull_a_deployment_and_its_words(
    runner: CliRunner, home: LocalHome, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/deployments/Swift%20Falcon/local",
        json=_answer(),
    )
    httpx_mock.add_response(method="GET", url=ARTIFACT_URL, content=PROGRAM)
    result = runner.invoke(app, ["local", "deployments", "pull", "Swift Falcon"])
    assert result.exit_code == 0, result.output
    assert "Pulled Swift Falcon (Street detector v3; fp16 on silicon)" in result.stdout
    assert 'pictograph local deployments run "Swift Falcon" --source FILE' in result.stdout
    assert (
        home.bundle("deployment", "Swift Falcon").models[0]["sha256"]
        == hashlib.sha256(PROGRAM).hexdigest()
    )


def test_pull_again_keeps_the_version_before_and_rollback_goes_back_to_it(
    runner: CliRunner, home: LocalHome, httpx_mock: HTTPXMock
) -> None:
    route = f"{BASE}/api/v1/developer/deployments/Swift%20Falcon/local"
    for spec in ("first", "second", "third"):
        httpx_mock.add_response(
            method="POST", url=route, json=_answer(spec={"version": 1, "name": spec})
        )
    httpx_mock.add_response(method="GET", url=ARTIFACT_URL, content=PROGRAM)
    assert runner.invoke(app, ["local", "deployments", "pull", "Swift Falcon"]).exit_code == 0
    again = runner.invoke(app, ["local", "deployments", "pull", "Swift Falcon", "--keep", "3"])
    assert again.exit_code == 0, again.output
    assert 'is kept: `pictograph local deployments rollback "Swift Falcon"` goes back.' in (
        again.stderr.replace("\n", " ")
    )
    got = json.loads(runner.invoke(app, ["local", "deployments", "get", "Swift Falcon"]).stdout)
    first, second = (v["version"] for v in got["versions"])
    assert got["version"] == second and [v["current"] for v in got["versions"]] == [False, True]
    back = runner.invoke(app, ["local", "deployments", "rollback", "Swift Falcon", "--json"])
    assert back.exit_code == 0, back.output
    answer = json.loads(back.stdout)
    assert (answer["version"], answer["previous"]) == (first, second)
    assert home.bundle("deployment", "Swift Falcon").spec()["name"] == "first"
    words = runner.invoke(app, ["local", "deployments", "rollback", "Swift Falcon"])
    assert words.exit_code == 0 and f"runs version {second}" in words.stdout
    missing = runner.invoke(
        app, ["local", "deployments", "rollback", "Swift Falcon", "--version", "nope"]
    )
    assert missing.exit_code == int(ExitCode.NOT_FOUND)
    assert runner.invoke(app, ["local", "deployments", "pull", "x", "--keep", "0"]).exit_code == 6
    third = runner.invoke(app, ["local", "deployments", "pull", "Swift Falcon", "--keep", "1"])
    assert third.exit_code == 0 and "Removed versions" in third.stderr
    assert (
        len(
            json.loads(runner.invoke(app, ["local", "deployments", "get", "Swift Falcon"]).stdout)[
                "versions"
            ]
        )
        == 1
    )


def test_create_from_a_model_waits_and_prints_json(
    runner: CliRunner, home: LocalHome, httpx_mock: HTTPXMock
) -> None:
    route = f"{BASE}/api/v1/developer/models/street-detector/local"
    httpx_mock.add_response(
        method="POST",
        url=route,
        status_code=409,
        headers={"Retry-After": "1"},
        json={"error": {"code": "model_preparing", "message": "Building its program."}},
    )
    httpx_mock.add_response(method="POST", url=route, json=_answer())
    httpx_mock.add_response(method="GET", url=ARTIFACT_URL, content=PROGRAM)
    result = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "create",
            "street-detector",
            "--name",
            "street",
            "--precision",
            "fp16",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    detail = json.loads(result.stdout)
    assert detail["name"] == "street" and detail["models"][0]["version"] == 3
    assert "Asking again in 1 s" in result.stderr
    sent = json.loads(httpx_mock.get_requests()[0].content)
    # The model's effective version (none asked for); its name, as a deployment's create names one.
    assert sent == {"accelerator": "silicon", "precision": "fp16", "name": "street"}
    refused = runner.invoke(app, ["local", "deployments", "create", "m", "--version", "3"])
    assert (
        refused.exit_code == 6
    )  # there is no --version: a deployment serves its model's effective version
    # the model is the command's argument, as `pictograph deployments create MODEL` takes it
    assert runner.invoke(app, ["local", "deployments", "create", "--model", "m"]).exit_code == 6


def test_a_pull_prepares_the_bundle_so_its_first_run_starts_at_once(
    runner: CliRunner,
    home: LocalHome,
    httpx_mock: HTTPXMock,
    fake_engine: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Core ML makes the Neural Engine's program where a model is first loaded (7-9 s): the pull asks the engine to
    `prepare` the bundle where it is kept, so its first run starts at once; a failure is said, and the bundle kept."""
    said = tmp_path / "argv.json"
    monkeypatch.setenv("FAKE_ENGINE_ARGV", str(said))
    route = f"{BASE}/api/v1/developer/models/street-detector/local"
    for _ in range(2):
        httpx_mock.add_response(method="POST", url=route, json=_answer())
    # fetched once: the second time its program is here already, and is linked
    httpx_mock.add_response(method="GET", url=ARTIFACT_URL, content=PROGRAM)
    done = runner.invoke(
        app, ["local", "deployments", "create", "street-detector", "--name", "street"]
    )
    assert done.exit_code == 0, done.output
    argv = json.loads(said.read_text())["argv"]
    version = home.bundle("deployment", "street").local_version
    assert version is not None
    assert argv[1:3] == ["prepare", "--bundle"] and argv[3] == str(
        home.root / "deployments" / "street" / "versions" / version
    ), "the version prepared where it stays: the path every run loads its models from"
    assert "proven here (3 of 3 sure detections)" in done.stderr
    assert "Ready: the first run starts at once (prepared in 6.9 s)." in done.stderr
    monkeypatch.setenv("FAKE_ENGINE_PREPARE", "fail")
    failed = runner.invoke(
        app, ["local", "deployments", "create", "street-detector", "--name", "street2"]
    )
    assert failed.exit_code == 0, "the bundle is kept: its first run prepares it"
    assert (
        "street2 could not be prepared here" in failed.stderr and "did not answer" in failed.stderr
    )
    assert (home.root / "deployments" / "street2" / "bundle.json").is_file()


def test_a_model_that_cannot_be_built_exits_conflict(
    runner: CliRunner, home: LocalHome, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/workflows/gate/local",
        status_code=409,
        json={
            "error": {
                "code": "model_unavailable",
                "message": "Its SAM3 stage has no Core ML program.",
            }
        },
    )
    result = runner.invoke(app, ["local", "workflows", "pull", "gate", "--json"])
    assert result.exit_code == 5
    error = json.loads(result.stderr.strip().splitlines()[-1])["error"]
    assert error["code"] == "model_unavailable" and "SAM3" in error["message"]


def test_a_bad_accelerator_or_precision_is_a_usage_error(
    runner: CliRunner, home: LocalHome
) -> None:
    assert (
        runner.invoke(app, ["local", "deployments", "pull", "x", "--accelerator", "tpu"]).exit_code
        == 6
    )
    assert (
        runner.invoke(app, ["local", "deployments", "pull", "x", "--precision", "int8"]).exit_code
        == 6
    )


def test_mode_switches_the_device_and_offline_a_pull_asks_the_platform_nothing(
    runner: CliRunner, home: LocalHome, httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pictograph local mode`: the mode now, offline or connected to set it. Offline, `create` and `pull` are refused
    before anything is sent (no request at all, and no API key looked for), and the refusal says how to connect."""
    monkeypatch.delenv("PICTOGRAPH_LOCAL_MODE", raising=False)
    monkeypatch.delenv("PICTOGRAPH_API_KEY", raising=False)
    now = runner.invoke(app, ["local", "mode", "--json"])
    assert now.exit_code == 0 and json.loads(now.stdout) == {
        "mode": "connected",
        "locked": False,
        "services": [],
    }
    went = runner.invoke(app, ["local", "mode", "offline"])
    assert went.exit_code == 0 and "nothing leaves this device" in went.stdout
    for argv in (
        ["local", "deployments", "create", "street-detector"],
        ["local", "deployments", "pull", "street"],
        ["local", "workflows", "pull", "gate"],
    ):
        refused = runner.invoke(app, [*argv, "--json"])
        assert refused.exit_code == int(ExitCode.CONFLICT), refused.output
        error = json.loads(refused.stderr.strip().splitlines()[-1])["error"]
        assert error["code"] == "offline" and "pictograph local mode connected" in error["fix"]
    assert not httpx_mock.get_requests(), "offline: nothing reached the platform"
    bad = runner.invoke(app, ["local", "mode", "sideways"])
    assert bad.exit_code == int(ExitCode.INVALID)
    back = runner.invoke(app, ["local", "mode", "connected", "--json"])
    assert json.loads(back.stdout)["mode"] == "connected"


def test_the_accelerator_is_this_devices_own_unless_one_is_named(
    runner: CliRunner, home: LocalHome, httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bundle for the device it is pulled on: a Mac's Core ML, a Linux + CUDA device's CUDA; one with neither names
    the device it pulls for (a bundle carried to another), and a named one is what is asked for, wherever."""
    from pictograph.cli.commands import local as local_cli
    from pictograph.local import _doctor

    # what a pull prepares is its own test's: never a real Docker here
    monkeypatch.setattr(local_cli, "_prepare", lambda _bundle, _home: None)
    route = f"{BASE}/api/v1/developer/models/street-detector/local"
    linux = {
        "system": "Linux",
        "macos": None,
        "arch": "x86_64",
        "chip": None,
        "apple_silicon": False,
    }
    monkeypatch.setattr(_doctor, "device", lambda: dict(linux))
    monkeypatch.setattr(_doctor, "cuda_present", lambda: True)
    graph = b"onnx bytes"
    model = {
        **_answer()["bundle"]["models"][0],
        "artifact": None,
        "graph": {
            "url": "https://files.test/g.onnx",
            "bytes": len(graph),
            "sha256": hashlib.sha256(graph).hexdigest(),
        },
    }
    httpx_mock.add_response(
        method="POST", url=route, json=_answer(accelerator="cuda", models=[model])
    )
    httpx_mock.add_response(method="GET", url="https://files.test/g.onnx", content=graph)
    nvidia = runner.invoke(app, ["local", "deployments", "create", "street-detector", "--json"])
    assert nvidia.exit_code == 0, nvidia.output
    assert json.loads(httpx_mock.get_requests()[-2].content)["accelerator"] == "cuda"
    monkeypatch.setattr(_doctor, "cuda_present", lambda: False)
    neither = runner.invoke(app, ["local", "deployments", "pull", "street", "--json"])
    assert neither.exit_code == 6 and "name the target device's accelerator" in neither.output
    httpx_mock.add_response(method="POST", url=route, json=_answer())
    httpx_mock.add_response(method="GET", url=ARTIFACT_URL, content=PROGRAM)
    named = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "create",
            "street-detector",
            "--name",
            "mac",
            "--accelerator",
            "silicon",
        ],
    )
    assert named.exit_code == 0, named.output
    assert json.loads(httpx_mock.get_requests()[-2].content)["accelerator"] == "silicon"


# ------------------------------------------------------------------------------------------------------- list / get / delete


def test_list_get_and_delete(runner: CliRunner, home: LocalHome) -> None:
    make_bundle(home, "deployment", "street")
    make_bundle(home, "workflow", "gate")
    table = runner.invoke(app, ["local", "deployments", "list"])
    assert table.exit_code == 0 and "street" in table.stdout and "gate" not in table.stdout
    listed = json.loads(runner.invoke(app, ["local", "workflows", "list", "--json"]).stdout)
    assert [b["name"] for b in listed] == ["gate"]
    got = json.loads(runner.invoke(app, ["local", "deployments", "get", "street"]).stdout)
    assert (
        got["dir"].endswith("deployments/street")
        and got["runs"] == 0
        and got["classes"][0]["name"] == "car"
    )
    assert runner.invoke(app, ["local", "workflows", "get", "nothing"]).exit_code == 4
    declined = runner.invoke(app, ["local", "deployments", "delete", "street"], input="n\n")
    assert declined.exit_code != 0 and home.bundle("deployment", "street")
    deleted = runner.invoke(
        app, ["local", "deployments", "delete", "street", "--yes", "--keep-logs"]
    )
    assert json.loads(deleted.stdout) == {
        "kind": "deployment",
        "name": "street",
        "deleted": True,
        "logs_deleted": False,
    }
    assert (
        json.loads(runner.invoke(app, ["local", "workflows", "delete", "gate", "-y"]).stdout)[
            "deleted"
        ]
        is True
    )
    assert runner.invoke(app, ["local", "deployments", "list", "--json"]).stdout.strip() == "[]"


# ------------------------------------------------------------------------------------------------------- run


def test_a_headless_run_relays_the_engines_lines(
    runner: CliRunner,
    home: LocalHome,
    bundle: Path,
    fake_engine: Path,
    video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "6")
    result = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "run",
            "street",
            "--source",
            str(video),
            "--headless",
            "--frames",
            "--confidence",
            "0.4",
            "--max-rate",
            "30",
        ],
    )
    assert result.exit_code == 0, result.output
    lines = _lines(result.stdout)
    kinds = [x["type"] for x in lines]
    assert kinds.count("frame") == 6 and kinds.count("run_stats") == 3 and kinds[0] == "run"
    assert lines[-1]["state"] == "ended" and lines[-1]["summary"]["frames"] == 6
    assert "Running" in result.stderr and "ended: 6 frames" in result.stderr
    run = home.run("deployment", "street")
    assert run.ended and len(run.batches()) >= 2  # the run's log, under the home


def test_a_run_hands_the_engine_its_camera_format(
    runner: CliRunner,
    home: LocalHome,
    bundle: Path,
    fake_engine: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    said = tmp_path / "argv.json"
    monkeypatch.setenv("FAKE_ENGINE_ARGV", str(said))
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "2")
    result = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "run",
            "street",
            "--source",
            "camera",
            "--headless",
            "--camera-format",
            "1920x1080@60",
        ],
    )
    assert result.exit_code == 0, result.output
    argv = json.loads(said.read_text())["argv"]
    assert argv[argv.index("--camera-format") + 1] == "1920x1080@60"
    # none named: the engine's own default, nothing passed
    said.unlink()
    assert (
        runner.invoke(
            app, ["local", "deployments", "run", "street", "--source", "camera", "--headless"]
        ).exit_code
        == 0
    )
    assert "--camera-format" not in json.loads(said.read_text())["argv"]
    # one the engine would refuse: refused here, no engine started
    said.unlink()
    wrong = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "run",
            "street",
            "--source",
            "camera",
            "--headless",
            "--camera-format",
            "720p",
        ],
    )
    assert wrong.exit_code == ExitCode.INVALID and "WIDTHxHEIGHT@RATE" in wrong.output
    assert not said.exists(), "no engine was started"


def test_a_headless_run_says_why_it_cannot(
    runner: CliRunner,
    home: LocalHome,
    bundle: Path,
    fake_engine: Path,
    video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_source = runner.invoke(
        app, ["local", "deployments", "run", "street", "--headless", "--json"]
    )
    assert (
        no_source.exit_code == 6
        and json.loads(no_source.stderr.splitlines()[-1])["error"]["code"] == "no_source"
    )
    frames_alone = runner.invoke(app, ["local", "deployments", "run", "street", "--frames"])
    assert frames_alone.exit_code == 6
    monkeypatch.setenv("FAKE_ENGINE_FAIL", "run")
    failed = runner.invoke(
        app, ["local", "deployments", "run", "street", "--source", str(video), "--headless"]
    )
    assert failed.exit_code == 1 and "no such file" in failed.output
    monkeypatch.setenv("FAKE_ENGINE_FAIL", "open")
    refused = runner.invoke(
        app, ["local", "workflows", "run", "gate", "--source", str(video), "--headless"]
    )
    assert refused.exit_code == 4  # no local workflow named gate
    make_bundle(home, "workflow", "gate")
    unrunnable = runner.invoke(
        app, ["local", "workflows", "run", "gate", "--source", str(video), "--headless"]
    )
    assert unrunnable.exit_code == 1 and "cannot run yet" in unrunnable.output
    make_bundle(home, "deployment", "gpu", accelerator="cuda")
    cuda = runner.invoke(
        app, ["local", "deployments", "run", "gpu", "--source", str(video), "--headless"]
    )
    assert cuda.exit_code == 5 and "for an NVIDIA GPU with Docker" in cuda.output


def test_a_run_says_each_programs_proof(
    runner: CliRunner,
    home: LocalHome,
    bundle: Path,
    fake_engine: Path,
    video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine proves a platform's program against the trained model's answer as it opens it: proven, inconclusive
    (it runs), or refused in its words. Each verdict is relayed and said."""
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "2")
    run = ["local", "deployments", "run", "street", "--source", str(video), "--headless"]
    monkeypatch.setenv("FAKE_ENGINE_PROOF", "passed")
    proven = runner.invoke(app, run)
    assert proven.exit_code == 0, proven.output
    assert _lines(proven.stdout)[0] == {
        "type": "proof",
        "model": "Street detector",
        "passed": True,
        "kind": "answer",
        "words": "100.0% of the reference's boxes within 5%",
    }
    assert (
        "Street detector: proven here (100.0% of the reference's boxes within 5%)." in proven.stderr
    )
    monkeypatch.setenv("FAKE_ENGINE_PROOF", "tensors")
    inconclusive = runner.invoke(app, run)
    assert inconclusive.exit_code == 0 and "the proof is inconclusive" in inconclusive.stderr
    assert "ended: 2 frames" in inconclusive.stderr  # said, and run
    monkeypatch.setenv("FAKE_ENGINE_PROOF", "answer")
    refused = runner.invoke(app, run)
    assert refused.exit_code == 1
    assert "does not answer here as the trained model does" in refused.stderr
    assert "2 of 9 boxes where the trained model put them" in refused.output
    monkeypatch.setenv("FAKE_ENGINE_PROOF", "passed")
    bench = runner.invoke(
        app, ["local", "deployments", "bench", "street", "--source", str(video), "--seconds", "1"]
    )
    assert bench.exit_code == 0 and "proven here" in bench.stderr


def test_the_engines_words_are_text_never_markup(
    runner: CliRunner,
    home: LocalHome,
    bundle: Path,
    fake_engine: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file named `clip [red] [1].mp4` and a proof's words with a stray `[/]` are said as they are: Rich markup would
    swallow the one and stop the CLI at the other."""
    video = tmp_path / "clip [red] [1].mp4"
    video.write_bytes(b"x")
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "2")
    monkeypatch.setenv("FAKE_ENGINE_PROOF", "tensors")
    monkeypatch.setenv("FAKE_ENGINE_PROOF_WORDS", "[/] held [bold]by[/bold] its tensors")
    result = runner.invoke(
        app, ["local", "deployments", "run", "street", "--source", str(video), "--headless"]
    )
    assert result.exit_code == 0, result.output
    said = " ".join(result.stderr.split())  # its soft wraps undone
    assert "([/] held [bold]by[/bold] its tensors); the model runs." in said
    assert f"on {video.resolve()}. Ctrl-C ends the run." in said


def test_a_headless_run_takes_the_bundles_own_source(
    runner: CliRunner, home: LocalHome, fake_engine: Path, video: Path
) -> None:
    make_bundle(home, settings={"source": str(video)})
    result = runner.invoke(app, ["local", "deployments", "run", "street", "--headless"])
    assert result.exit_code == 0, result.output
    assert _lines(result.stdout)[0]["source"] == str(video)


def test_a_cameras_password_is_never_printed_and_its_settings_keep_it_whole(
    runner: CliRunner,
    home: LocalHome,
    bundle: Path,
    fake_engine: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run's lines the CLI relays, its words for a person, the update table, `get` and the JSON
    outputs show an address's password hidden; the bundle's settings file keeps it whole."""
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "3")
    address = "rtsp://admin:s3cret@cam.local/live"
    hidden = "rtsp://admin:***@cam.local/live"
    result = runner.invoke(
        app, ["local", "deployments", "run", "street", "--source", address, "--headless"]
    )
    assert result.exit_code == 0, result.output
    assert "s3cret" not in result.stdout and "s3cret" not in result.stderr
    lines = _lines(result.stdout)
    ended = next(x for x in reversed(lines) if x.get("state") == "ended")
    assert lines[0]["source"] == hidden and ended["summary"]["source"] == hidden
    assert f"on {hidden}" in result.stderr
    updated = runner.invoke(app, ["local", "deployments", "update", "street", "--source", address])
    assert updated.exit_code == 0, updated.output
    assert "s3cret" not in updated.output and "admin:***@cam.local" in updated.stdout
    assert json.loads((bundle / "settings.json").read_text())["source"] == address
    got = json.loads(runner.invoke(app, ["local", "deployments", "get", "street"]).stdout)
    assert got["settings"]["source"] == hidden
    as_json = runner.invoke(
        app, ["local", "deployments", "update", "street", "--confidence", "0.5", "--json"]
    )
    assert json.loads(as_json.stdout)["settings"]["source"] == hidden
    assert json.loads((bundle / "settings.json").read_text())["source"] == address


def test_a_run_with_the_ui_until_its_session_ends(
    runner: CliRunner,
    home: LocalHome,
    bundle: Path,
    fake_engine: Path,
    video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url))
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "4")
    monkeypatch.setenv(
        "FAKE_ENGINE_PROOF", "passed"
    )  # said before the server listens: the session kept it
    result = runner.invoke(
        app, ["local", "deployments", "run", "street", "--source", str(video), "--seconds", "1"]
    )
    assert result.exit_code == 0, result.output
    # the browser opened at a one-time code (its command line is every user's to read); the link printed for a person
    # to click carries the token (this terminal's own)
    assert len(opened) == 1 and "/?bundle=deployment/street&view=run#code=" in opened[0]
    assert "#token=" not in opened[0]
    assert "/?bundle=deployment/street&view=run#token=" in result.stderr.replace("\n", "")
    assert (
        "Pictograph local: http://127.0.0.1:" in result.stderr
        and "ended: 4 frames" in result.stderr
        and "Street detector: proven here" in result.stderr
    )
    monkeypatch.delenv("FAKE_ENGINE_PROOF")
    quiet = runner.invoke(
        app, ["local", "deployments", "run", "street", "--seconds", "0.5", "--no-open"]
    )
    assert quiet.exit_code == 0 and len(opened) == 1


def test_a_run_with_the_ui_whose_engine_dies_fails(
    runner: CliRunner,
    home: LocalHome,
    bundle: Path,
    fake_engine: Path,
    video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # it exited 0 (the 2026-11-29 review): a service manager that starts a failed deployment again never would have
    monkeypatch.setattr("webbrowser.open", lambda _url: None)
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "100000")
    monkeypatch.setenv("FAKE_ENGINE_CRASH_S", "1.5")
    result = runner.invoke(app, ["local", "deployments", "run", "street", "--source", str(video)])
    assert result.exit_code == 1, result.output
    assert "The engine stopped" in result.output


# ---------------------------------------------------------------------------------------------------- service


@pytest.fixture
def system(home: LocalHome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """launchctl as its answers (the service tests' stand-in), behind every Services the CLI makes."""
    from pictograph.cli.commands import local as local_cli
    from pictograph.local import _service
    from tests.unit.local.test_service import FakeSystem

    fake = FakeSystem()
    monkeypatch.setattr(_service, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    monkeypatch.setattr(_service, "SETTLE_S", 0.3)
    monkeypatch.setattr(
        local_cli,
        "_services",
        lambda h: _service.Services(h, manager_name="launchd", runner=fake),
    )
    return fake


def test_a_deployment_started_as_a_service_runs_its_engine_headless_and_is_stopped(
    runner: CliRunner, home: LocalHome, bundle: Path, fake_engine: Path, video: Path, system: Any
) -> None:
    started = runner.invoke(
        app,
        ["local", "deployments", "start", "street", "--source", str(video), "--confidence", "0.6"],
    )
    assert started.exit_code == 0, started.output
    assert (
        "street runs as a service (pid 4242)" in started.stdout
        and "again at each login" in started.stdout
    )
    record = json.loads(runner.invoke(app, ["local", "deployments", "get", "street"]).stdout)[
        "service"
    ]
    argv = record["argv"]
    assert argv[0] == str(fake_engine) and argv[1] == "run" and "--headless" in argv
    assert "--exit-on-stdin-close" not in argv  # nothing holds a service's stdin
    # the source is never one of its words (M4): a file of this user's own, which its unit names
    assert "--source" not in argv and str(video) not in argv
    assert argv[argv.index("--confidence") + 1] == "0.6"
    assert record["state"] == "running" and record["source"] == str(video)
    listed = json.loads(runner.invoke(app, ["local", "deployments", "list", "--json"]).stdout)
    assert listed[0]["service"]["state"] == "running"
    table = runner.invoke(app, ["local", "deployments", "list"])
    assert "running" in table.stdout
    # a run of it is refused while the service holds its camera and its log
    refused = runner.invoke(
        app,
        ["local", "deployments", "run", "street", "--source", str(video), "--headless", "--json"],
    )
    assert refused.exit_code == 5
    assert json.loads(refused.stderr.splitlines()[-1])["error"]["code"] == "running_as_service"
    stopped = runner.invoke(app, ["local", "deployments", "stop", "street", "--json"])
    assert stopped.exit_code == 0 and json.loads(stopped.stdout)["state"] == "stopped"
    assert any(c[:2] == ["launchctl", "bootout"] for c in system.calls)
    again = runner.invoke(app, ["local", "deployments", "stop", "street", "--json"])
    assert again.exit_code == 4
    assert json.loads(again.stderr.splitlines()[-1])["error"]["code"] == "no_service"


def test_a_service_needs_a_source_and_deleting_its_bundle_stops_it_first(
    runner: CliRunner, home: LocalHome, bundle: Path, fake_engine: Path, video: Path, system: Any
) -> None:
    no_source = runner.invoke(app, ["local", "deployments", "start", "street", "--json"])
    assert no_source.exit_code == 6
    assert json.loads(no_source.stderr.splitlines()[-1])["error"]["code"] == "no_source"
    assert (
        runner.invoke(
            app, ["local", "deployments", "start", "street", "--source", str(video)]
        ).exit_code
        == 0
    )
    deleted = runner.invoke(app, ["local", "deployments", "delete", "street", "--yes"])
    assert deleted.exit_code == 0, deleted.output
    assert any(c[:2] == ["launchctl", "bootout"] for c in system.calls)
    assert not list((home.root / "services").glob("*.json"))


def test_a_service_is_never_started_beside_a_run_going_now(
    runner: CliRunner, home: LocalHome, bundle: Path, fake_engine: Path, video: Path, system: Any
) -> None:
    run = home.logs_dir("deployment", "street") / "1795968000-cccccccc"
    run.mkdir(parents=True)
    (run / "batches.jsonl").write_text("")  # a run of it writing its log now
    refused = runner.invoke(
        app, ["local", "deployments", "start", "street", "--source", str(video), "--json"]
    )
    assert refused.exit_code == 5
    assert json.loads(refused.stderr.splitlines()[-1])["error"]["code"] == "running"
    assert system.calls == []


# ------------------------------------------------------------------------------------------------------- logs


def _logged(home: LocalHome, run: str = "1795968000-aaaaaaaa") -> None:
    batches = [
        (
            envelope("frames", s, [frame_record(s, f"2026-11-29T16:00:0{s}Z")], run=run),
            f"2026-11-29T16:00:0{s}.500Z",
        )
        for s in range(1, 4)
    ]
    batches.append(
        (
            envelope(
                "stats",
                1,
                [
                    {
                        "type": "stats",
                        "ts_ns": 1_795_968_003_000_000_000,
                        "sources": [{"id": "local", "frames": 3, "track_fps": 30.0}],
                    }
                ],
                run=run,
            ),
            "2026-11-29T16:00:03.600Z",
        )
    )
    write_run(home, run, batches, summary={"run": run, "started_at": "2026-11-29T16:00:00Z"})


def test_logs_live_never_follow_a_run_whose_engine_is_gone(
    runner: CliRunner, home: LocalHome, bundle: Path
) -> None:
    # its engine killed outright: no summary, and nothing written for ten minutes. --live followed it until Ctrl-C (the
    # 2026-11-29 review); it now says nothing is running
    run = "1795968000-bbbbbbbb"
    write_run(
        home,
        run,
        [
            (
                envelope("frames", 1, [frame_record(1, "2026-11-29T16:00:01Z")], run=run),
                "2026-11-29T16:00:01.500Z",
            )
        ],
        summary=None,
    )
    folder = home.run("deployment", "street", run)
    assert not folder.ended
    old = time.time() - 600
    for path in (folder.path / "batches.jsonl", folder.path):
        os.utime(path, (old, old))
    result = runner.invoke(app, ["local", "deployments", "logs", "street", "--live", "--json"])
    assert result.exit_code == 4, result.output
    assert json.loads(result.stderr.splitlines()[-1])["error"]["code"] == "nothing_running"


def test_logs_print_like_the_clouds(runner: CliRunner, home: LocalHome, bundle: Path) -> None:
    _logged(home)
    table = runner.invoke(app, ["local", "deployments", "logs", "street"])
    assert table.exit_code == 0, table.output
    assert "Log of street, run 1795968000-aaaaaaaa" in table.stdout
    assert "car, person" in table.stdout and "30 fps, 3 frames" in table.stdout
    lines = _lines(
        runner.invoke(
            app,
            [
                "local",
                "deployments",
                "logs",
                "street",
                "--json",
                "--kind",
                "frame",
                "--class",
                "car",
                "--min-confidence",
                "0.5",
            ],
        ).stdout
    )
    assert [x["frame"]["number"] for x in lines] == [1, 2, 3]
    assert all([a["name"] for a in x["annotations"]] == ["car"] for x in lines)
    assert lines[0]["source"]["device"] == "local" and lines[0]["deployment"] == "street"
    limited = runner.invoke(app, ["local", "deployments", "logs", "street", "--limit", "1"])
    assert "The first 1 records" in limited.stdout
    assert (
        runner.invoke(app, ["local", "deployments", "logs", "street", "--run", "nothing"]).exit_code
        == 4
    )
    # the noun is the command's own: there is no `local models`, and a workflow of that name is not here
    assert runner.invoke(app, ["local", "models", "logs", "street"]).exit_code == ExitCode.INVALID
    assert runner.invoke(app, ["local", "workflows", "logs", "street"]).exit_code == 4
    assert (
        runner.invoke(app, ["local", "deployments", "logs", "street", "--kind", "frames"]).exit_code
        == 6
    )


def test_follow_tails_the_running_run(
    runner: CliRunner, home: LocalHome, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _logged(home)
    nothing = runner.invoke(app, ["local", "deployments", "logs", "street", "--follow"])
    assert nothing.exit_code == 4
    ended = runner.invoke(
        app, ["local", "deployments", "logs", "street", "--follow", "--run", "1795968000-aaaaaaaa"]
    )
    assert ended.exit_code == 6
    writer = RunWriter(home.logs_dir("deployment", "street") / "1795968100-bbbbbbbb")
    writer.append(
        envelope("frames", 1, [frame_record(10, "2026-11-29T17:00:00Z")], run="1795968100-bbbbbbbb")
    )

    # The engine writes while the follow waits between its looks (deterministic: no race with the CLI's start).
    polls = iter(
        [
            lambda: writer.append(
                envelope(
                    "frames",
                    2,
                    [frame_record(11, "2026-11-29T17:00:01Z")],
                    run="1795968100-bbbbbbbb",
                )
            ),
            lambda: writer.close({"run": "1795968100-bbbbbbbb"}),
        ]
    )
    real = records_module.follow_records

    def follow(*args: Any, **kwargs: Any) -> Any:
        kwargs["sleep"] = lambda _s: next(polls)()
        return real(*args, **kwargs)

    monkeypatch.setattr(records_module, "follow_records", follow)
    followed = runner.invoke(app, ["local", "deployments", "logs", "street", "-f", "--json"])
    assert followed.exit_code == 0, followed.output
    assert [x["frame"]["number"] for x in _lines(followed.stdout)] == [11]  # only what came next
    history = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "logs",
            "street",
            "--run",
            "1795968100-bbbbbbbb",
            "-f",
            "--since",
            # just before its first record, as a time (a duration from now passed it once the date moved on)
            "2026-11-29T16:59:00Z",
            "--json",
        ],
    )
    assert [x["frame"]["number"] for x in _lines(history.stdout)] == [
        10,
        11,
    ]  # --since: its history first


def test_a_followed_log_prints_its_words_as_text(
    runner: CliRunner, home: LocalHome, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live row is the record's words as they are: a class named `car [red] [/]` is neither swallowed nor the end
    of the command (the shared printer `pictograph deployments logs --live` prints through too)."""
    run_id = "1795968300-dddddddd"
    writer = RunWriter(home.logs_dir("deployment", "street") / run_id)
    odd = [
        {
            "id": "a1",
            "name": "car [red] [/]",
            "type": "bbox",
            "bounding_box": {"x": 1, "y": 2, "w": 3, "h": 4},
            "confidence": 0.9,
        }
    ]
    writer.append(
        envelope(
            "frames", 1, [frame_record(1, "2026-11-29T17:00:00Z", annotations=odd)], run=run_id
        )
    )
    polls = iter([lambda: writer.close({"run": run_id})])
    real = records_module.follow_records

    def follow(*args: Any, **kwargs: Any) -> Any:
        kwargs["sleep"] = lambda _s: next(polls)()
        return real(*args, **kwargs)

    monkeypatch.setattr(records_module, "follow_records", follow)
    monkeypatch.setenv("COLUMNS", "200")
    result = runner.invoke(
        app, ["local", "deployments", "logs", "street", "-f", "--since", "2026-11-29T16:59:00Z"]
    )
    assert result.exit_code == 0, result.output
    assert "car [red] [/]" in result.stdout


# ------------------------------------------------------------------------------------------------------- ui / bench / doctor


@pytest.fixture
def python_ctrl_c() -> Iterator[None]:
    """Python's own Ctrl-C on the main thread, for a test that simulates one: `_thread.interrupt_main` does nothing
    while SIGINT is ignored, and a job a non-interactive shell starts in the background inherits it ignored (the suite
    hung there, 2026-12-04)."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


def test_the_ui_alone_until_ctrl_c(
    runner: CliRunner, home: LocalHome, monkeypatch: pytest.MonkeyPatch, python_ctrl_c: None
) -> None:
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url))
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    assert runner.invoke(app, ["local", "ui", "--port", "0"]).exit_code == 6  # a port is 1 to 65535
    started = threading.Event()

    def interrupt_once_up() -> None:
        started.wait(10)
        time.sleep(0.3)
        _thread.interrupt_main()

    exchanged: list[Any] = []

    def browser(url: str) -> None:
        # the page as it opens: its one-time code exchanged for the hub's token, while the hub runs
        opened.append(url)
        code = url.split("#code=", 1)[-1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request(
            "POST",
            "/api/local/token",
            body=json.dumps({"code": code}),
            headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
        )
        answer = conn.getresponse()
        exchanged.append((answer.status, json.loads(answer.read())))
        conn.close()
        started.set()

    monkeypatch.setattr("webbrowser.open", browser)
    timer = threading.Thread(target=interrupt_once_up)
    timer.start()
    result = runner.invoke(app, ["local", "ui", "--port", str(port)])
    timer.join()
    assert result.exit_code == 0, result.output
    # the browser opened at a one-time code (its command line is every user's to read), which the page
    # exchanges for the token; the link printed for a person to click carries the token (this terminal's own)
    assert len(opened) == 1 and opened[0].startswith(f"http://127.0.0.1:{port}/#code=")
    printed = result.stderr.replace("\n", "")
    token = printed.split(f"http://127.0.0.1:{port}/#token=", 1)[1].split(" ", 1)[0]
    assert token and token not in opened[0]
    assert exchanged == [(200, {"token": token})]


def test_on_windows_every_local_command_says_where_it_runs(
    runner: CliRunner, home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pictograph local's engines, services and cameras are a Mac's or a Linux device's: on Windows each command says
    so before it starts anything, never a failure of its own further on."""
    monkeypatch.setattr(sys, "platform", "win32")
    for words in (
        ["local", "deployments", "list"],
        ["local", "doctor"],
        ["local", "ui", "--no-open"],
    ):
        got = runner.invoke(app, words)
        assert got.exit_code == 9, (words, got.output)
        said = got.stderr.replace("\n", " ")
        assert "not on Windows" in said and "Apple silicon" in said and "NVIDIA" in said, said


def test_the_ui_takes_no_key_on_its_command_line(
    runner: CliRunner, home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The UI runs for hours and every user of the device can read a running program's arguments: `--api-key` is
    refused with the way that works, before any hub (or browser) is started."""
    from pictograph.local import _hub

    started: list[Any] = []

    def no_hub(
        self: Any,
    ) -> Any:  # a regression fails here at once, never hangs in the UI's wait for Ctrl-C
        started.append(self)
        raise RuntimeError("a hub was started")

    monkeypatch.setattr(_hub.Hub, "__enter__", no_hub)
    monkeypatch.setattr("webbrowser.open", lambda url: started.append(url))
    result = runner.invoke(app, ["local", "ui", "--api-key", "pk_live_planted", "--no-open"])
    assert result.exit_code == 2, result.output
    said = result.stderr.replace("\n", " ")
    assert (
        "PICTOGRAPH_API_KEY" in said
        and "pictograph login" in said
        and "pk_live_planted" not in said
    )
    assert started == []
    assert "--api-key" not in runner.invoke(app, ["local", "ui", "--help"]).output


def test_bench_prints_its_rate(
    runner: CliRunner,
    home: LocalHome,
    bundle: Path,
    fake_engine: Path,
    video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "8")
    table = runner.invoke(
        app, ["local", "deployments", "bench", "street", "--source", str(video), "--seconds", "1"]
    )
    assert table.exit_code == 0, table.output
    assert "results/s" in table.stdout and "street on street.mp4" in table.stdout
    result = json.loads(
        runner.invoke(
            app, ["local", "deployments", "bench", "street", "--source", str(video), "--json"]
        ).stdout
    )
    assert (
        result["frames"] == 8
        and result["results_per_second"] > 0
        and result["latency_ms"]["p50"] == 20.5
    )
    assert result["times_ms"]["network"] == 18.0
    assert not list(home.logs_dir("deployment", "street").glob("*"))  # a bench keeps no run
    camera = runner.invoke(app, ["local", "deployments", "bench", "street", "--source", "camera"])
    assert camera.exit_code == 6 and "video file" in camera.output
    assert (
        runner.invoke(
            app, ["local", "deployments", "bench", "nothing", "--source", str(video)]
        ).exit_code
        == 4
    )


def test_doctor(
    runner: CliRunner, home: LocalHome, fake_engine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = runner.invoke(app, ["local", "doctor"])
    assert table.exit_code == 0, table.output
    assert "Apple M2 Pro" in table.stdout and "Saved" in table.stdout
    report = json.loads(runner.invoke(app, ["local", "doctor", "--json"]).stdout)
    assert report["ok"] is True and report["checks"][0]["check"] == "system"
    license_row = next(c for c in report["checks"] if c["check"] == "device")
    assert (
        license_row["status"] == "info"
        and "pictograph local device enroll" in license_row["detail"]
    ), (
        "not enrolled: said with what to do, never a failure (everything but outputs and heartbeats runs)"
    )
    monkeypatch.delenv("PICTOGRAPH_LOCAL_ENGINE")
    monkeypatch.delenv("PICTOGRAPH_API_KEY")
    failing = runner.invoke(app, ["local", "doctor", "--json"])
    assert failing.exit_code == 1 and json.loads(failing.stdout)["ok"] is False


def test_update_saves_a_deployments_settings_and_says_where_they_apply(
    runner: CliRunner, home: LocalHome, bundle: Path
) -> None:
    """`update` writes the bundle's settings.json - the file the engine reads as it starts and watches while it runs,
    the local UI's Configuration's too - and says whether a running run takes them now."""
    done = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "update",
            "street",
            "--confidence",
            "0.6",
            "--max-rate",
            "12",
            "--source",
            "camera:1",
            "--camera-format",
            "1920x1080@30",
            "--log-budget",
            "2GB",
            "--json",
        ],
    )
    assert done.exit_code == 0, done.output
    said = json.loads(done.stdout)
    assert said["settings"] == {
        "confidence": 0.6,
        "max_rate": 12.0,
        "source": "camera:1",
        "camera_format": "1920x1080@30",
        "log_budget_bytes": 2_000_000_000,
        "outputs": None,
        "health": None,
        "captures": None,
    }
    assert said["applied_to"] is None, "nothing runs: its next run starts with them"
    on_disk = json.loads((bundle / "settings.json").read_text())
    assert on_disk["confidence"] == 0.6 and on_disk["camera_format"] == "1920x1080@30"
    reset = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "update",
            "street",
            "--reset",
            "confidence",
            "--reset",
            "camera-format",
            "--json",
        ],
    )
    assert reset.exit_code == 0, reset.output
    assert json.loads(reset.stdout)["settings"]["confidence"] is None
    assert json.loads(reset.stdout)["settings"]["camera_format"] is None
    assert json.loads(reset.stdout)["settings"]["max_rate"] == 12.0, "only what was named changes"
    table = runner.invoke(
        app, ["local", "deployments", "update", "street", "--log-budget", "1.5GiB"]
    )
    assert (
        table.exit_code == 0
        and "1.61 GB" in table.stdout
        and "next run starts with these settings" in table.stderr
    )


def test_update_refuses_what_it_cannot_save(
    runner: CliRunner, home: LocalHome, bundle: Path
) -> None:
    def code(*words: str) -> int:
        return runner.invoke(app, ["local", "deployments", "update", "street", *words]).exit_code

    assert code() == ExitCode.INVALID, "nothing named to change"
    assert code("--confidence", "1.5") == ExitCode.INVALID
    assert code("--camera-format", "720p") == ExitCode.INVALID
    assert code("--log-budget", "lots") == ExitCode.INVALID
    small = runner.invoke(app, ["local", "deployments", "update", "street", "--log-budget", "10MB"])
    assert small.exit_code == ExitCode.INVALID and "at least 16777216" in small.output
    assert code("--reset", "colour") == ExitCode.INVALID
    assert code("--confidence", "0.4", "--reset", "confidence") == ExitCode.INVALID, (
        "both set and reset"
    )
    assert code("--source", "ftp://nowhere") == ExitCode.INVALID
    assert not (bundle / "settings.json").exists(), "a refused change writes nothing"
    assert (
        runner.invoke(
            app, ["local", "workflows", "update", "street", "--confidence", "0.5"]
        ).exit_code
        == 4
    )


def test_update_says_a_running_run_takes_the_change_now(
    runner: CliRunner, home: LocalHome, bundle: Path
) -> None:
    run = home.logs_dir("deployment", "street") / "1795968000-aaaaaaaa"
    run.mkdir(parents=True)
    (run / "batches.jsonl").write_text("")  # its log being written: no run.json yet
    said = runner.invoke(
        app, ["local", "deployments", "update", "street", "--confidence", "0.5", "--json"]
    )
    assert json.loads(said.stdout)["applied_to"] == "1795968000-aaaaaaaa"
    old = time.time() - 60
    os.utime(
        run / "batches.jsonl", (old, old)
    )  # a run that stopped without its summary is not running
    said = runner.invoke(
        app, ["local", "deployments", "update", "street", "--confidence", "0.6", "--json"]
    )
    assert json.loads(said.stdout)["applied_to"] is None


def test_cameras_lists_what_camera_n_names(
    runner: CliRunner, home: LocalHome, fake_engine: Path
) -> None:
    listed = runner.invoke(app, ["local", "cameras", "--json"])
    assert listed.exit_code == 0, listed.output
    assert json.loads(listed.stdout)["cameras"][0]["name"] == "Fake Camera"
    table = runner.invoke(app, ["local", "cameras"])
    assert table.exit_code == 0 and "Fake Camera" in table.stdout and "camera" in table.stdout


def test_a_linux_devices_cameras_are_its_v4l2_devices(tmp_path: Path) -> None:
    from pictograph.local._engine import v4l2_cameras

    dev, sys_root = tmp_path / "dev", tmp_path / "sys"
    dev.mkdir()
    for n in (0, 1, 10, 2):
        (dev / f"video{n}").write_text("")
    (dev / "video-loopback").write_text("")
    (sys_root / "video0").mkdir(parents=True)
    (sys_root / "video0" / "name").write_text("HD Pro Webcam C920\n")
    found = v4l2_cameras(dev, sys_root)
    assert [c["index"] for c in found["cameras"]] == [0, 1, 2, 10], "by number, never as text"
    assert (
        found["cameras"][0]["name"] == "HD Pro Webcam C920"
        and found["cameras"][1]["name"] == "video1"
    )
    assert found["access"] == "authorized"


def test_delete_takes_several_names_and_finds_each_first(
    runner: CliRunner, home: LocalHome, bundle: Path
) -> None:
    from tests.unit.local.helpers import make_bundle

    make_bundle(home, name="other")
    missing = runner.invoke(app, ["local", "deployments", "delete", "street", "nothing", "--yes"])
    assert missing.exit_code == 4 and (home.root / "deployments" / "street").is_dir(), (
        "nothing deleted"
    )
    both = runner.invoke(app, ["local", "deployments", "delete", "street", "other", "--yes"])
    assert both.exit_code == 0, both.output
    assert [x["name"] for x in json.loads(both.stdout)] == ["street", "other"]
