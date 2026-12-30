"""What the local UI's cards and its device page read of the hub: what runs of each bundle now, whoever started it, and
the device itself - its facts, what is kept on it and its checks."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from pictograph.local import (
    Hub,
    LocalHome,
    _engine,
    _facts,
    _hub as hub_module,
    _logfiles,
    _service,
)
from tests.unit.local.helpers import frame_record, write_run
from tests.unit.local.logwriter import RunWriter, envelope
from tests.unit.local.test_hub import call
from tests.unit.local.test_service import FakeSystem

STREET = "/api/local/bundles/deployment/street"


@pytest.fixture
def hub(home: LocalHome) -> Hub:
    with Hub(home, port=0) as started:
        yield started


def _live(hub: Hub) -> dict[str, Any] | None:
    """What runs of the one bundle now, as the list says it."""
    return call(hub, "GET", "/api/local/bundles").json()["data"][0]["live"]


def _until(hub: Hub, wanted: Callable[[dict[str, Any] | None], bool]) -> dict[str, Any] | None:
    deadline = time.time() + 15
    while time.time() < deadline:
        found = _live(hub)
        if wanted(found):
            return found
        time.sleep(0.05)
    pytest.fail(f"never so: {_live(hub)}")


def _writing(home: LocalHome, run: str, batches: int, *, frames: int = 30) -> RunWriter:
    """A run another process writes: a batch of ``frames`` each second, no summary."""
    writer = RunWriter(home.logs_dir("deployment", "street") / run)
    for seq in range(1, batches + 1):
        stamp = f"2026-11-29T17:{seq // 60:02d}:{seq % 60:02d}"
        records = [frame_record(seq * frames + i, f"{stamp}Z") for i in range(frames)]
        writer.append(envelope("frames", seq, records, run=run), f"{stamp}.000Z")
    return writer


# ------------------------------------------------------------------------------------------------------- what runs now


def test_a_bundle_at_rest_runs_nothing(hub: Hub, home: LocalHome, bundle: Path) -> None:
    assert _live(hub) is None
    write_run(home, "1795968000-aaaaaaaa", [], summary={"run": "1795968000-aaaaaaaa"})
    assert _live(hub) is None, "a run that ended is not running"


def test_a_run_another_process_writes_says_its_rate_and_its_beginning(
    hub: Hub, home: LocalHome, bundle: Path
) -> None:
    _writing(home, "1795968100-bbbbbbbb", 15)
    found = _live(hub)
    assert found is not None and set(found) == set(hub_module.LIVE_KEYS)
    assert (found["state"], found["run"]) == ("running", "1795968100-bbbbbbbb")
    assert found["results_per_second"] == 30.0, "thirty a second, each second"
    assert found["started_at"].endswith("Z") and found["error"] is None
    assert found["source"] is None, "nothing here says what another process runs on"
    assert call(hub, "GET", STREET).json()["live"]["run"] == found["run"], (
        "the bundle's own page too"
    )
    old = time.time() - 60
    index = home.logs_dir("deployment", "street") / "1795968100-bbbbbbbb" / "batches.jsonl"
    os.utime(index, (old, old))
    assert _live(hub) is None, "nothing written for a minute: it stopped"


def test_a_running_runs_analytics_have_its_rows_time_and_rate(
    hub: Hub, home: LocalHome, bundle: Path
) -> None:
    """Its log says what it found and its summary, written as it ends, the rest: until then they are its row's."""
    run = "1795968100-bbbbbbbb"
    _writing(home, run, 15)
    said = call(hub, "GET", f"{STREET}/analytics?run={run}").json()
    row = call(hub, "GET", f"{STREET}/runs").json()["data"][0]
    assert (said["state"], said["ended"], said["frames"]) == ("running", False, 450)
    assert said["seconds"] == pytest.approx(row["seconds"], abs=5) and said["seconds"] > 0
    assert said["results_per_second"] == pytest.approx(450 / said["seconds"])
    assert said["latency_ms"]["p50"] >= 20, "its frames' own, though another process runs it"
    index = home.logs_dir("deployment", "street") / run / "batches.jsonl"
    old = time.time() - 60
    os.utime(index, (old, old))
    said = call(hub, "GET", f"{STREET}/analytics?run={run}").json()
    row = call(hub, "GET", f"{STREET}/runs").json()["data"][0]
    assert (said["state"], said["ended"]) == ("incomplete", False), "it stopped with no summary"
    assert (said["seconds"], said["results_per_second"]) == (
        row["seconds"],
        row["results_per_second"],
    )
    summary = {"run": run, "frames": 450, "seconds": 15.0, "results_per_second": 30.0}
    (index.parent / "run.json").write_text(
        json.dumps({**summary, "latency_ms": {"p50": 9.0, "p99": 11.0}})
    )
    said = call(hub, "GET", f"{STREET}/analytics?run={run}").json()
    assert (said["state"], said["ended"], said["seconds"]) == ("ended", True, 15.0)
    assert said["results_per_second"] == 30.0 and said["latency_ms"] == {"p50": 9.0, "p99": 11.0}


def test_the_rate_is_the_last_seconds_read_from_the_end_of_the_index(
    home: LocalHome, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = _writing(home, "1795968100-bbbbbbbb", 900, frames=1)
    for seq in range(901, 921):  # twenty seconds at ten a second, after fifteen minutes at one
        records = [frame_record(seq * 10 + i, "2026-11-29T18:00:00Z") for i in range(10)]
        writer.append(
            envelope("frames", seq, records, run="1795968100-bbbbbbbb"),
            f"2026-11-29T18:00:{seq - 901:02d}.000Z",
        )
    index = home.logs_dir("deployment", "street") / "1795968100-bbbbbbbb" / "batches.jsonl"
    assert index.stat().st_size > _logfiles.TAIL_BYTES
    parsed: list[int] = []
    real = _logfiles._entry
    monkeypatch.setattr(
        _logfiles, "_entry", lambda raw, *a: (parsed.append(raw["seq"]), real(raw, *a))[1]
    )
    rate, last = _logfiles.recent(index)
    assert rate == 10.0
    assert last is not None and last.isoformat() == "2026-11-29T18:00:19+00:00"
    assert 0 < len(parsed) < 600 and parsed[-1] == 920, "its end alone, the cut line left out"
    assert parsed == sorted(parsed)


@pytest.mark.parametrize("batches", [0, 1])
def test_a_run_that_just_began_has_no_rate_yet(
    hub: Hub, home: LocalHome, bundle: Path, batches: int
) -> None:
    _writing(home, "1795968100-bbbbbbbb", batches)
    index = home.logs_dir("deployment", "street") / "1795968100-bbbbbbbb" / "batches.jsonl"
    index.touch()
    found = _live(hub)
    assert found is not None and found["state"] == "running"
    assert found["results_per_second"] is None


def test_whether_it_runs_is_told_without_reading_a_run(
    home: LocalHome, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A camera that drops begins a run each time, for weeks: the page asks every few seconds."""
    for n in range(5):
        run = f"179596800{n}-aaaaaaaa"
        write_run(home, run, [], summary={"run": run, "started_at": "2026-11-29T17:00:00.000Z"})
    _writing(home, "1795968100-bbbbbbbb", 2)
    read: list[Path] = []
    real = _logfiles._read_json
    monkeypatch.setattr(_logfiles, "_read_json", lambda p: (read.append(p), real(p))[1])
    assert home.live_run("deployment", "street") == "1795968100-bbbbbbbb"
    assert {p.parent.name for p in read} <= {"1795968100-bbbbbbbb"}


def test_a_pages_own_run_says_its_source_and_rate_and_nothing_once_it_ends(
    hub: Hub,
    fake_engine: Path,
    bundle: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video = tmp_path / "street.mp4"
    video.write_bytes(b"x")
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "100000")
    monkeypatch.setenv("FAKE_ENGINE_FPS", "100")
    assert call(hub, "POST", f"{STREET}/session", body={"source": str(video)}).status == 200
    found = _until(hub, lambda w: w is not None and w["results_per_second"] is not None)
    assert found is not None and found["state"] == "running"
    assert found["source"] == str(video.resolve()) and found["started_at"].endswith("Z")
    assert found["results_per_second"] > 0
    assert call(hub, "DELETE", f"{STREET}/session").status == 200
    _until(hub, lambda w: w is None)


def test_a_source_that_dropped_is_waiting_with_why_its_password_hidden(
    hub: Hub, fake_engine: Path, bundle: Path
) -> None:
    session = hub.sessions.start("deployment", "street")
    assert _live(hub) is None, "open and idle: nothing runs"
    camera = "rtsp://viewer:hunter2@10.0.0.7/front"
    session._on_line({"type": "run", "state": "running", "run": "r1", "source": camera})
    session._on_line(
        {"type": "run", "state": "waiting", "source": camera, "attempt": 1, "retry_in_s": 2,
         "error": f"{camera} stopped answering."}
    )  # fmt: skip
    found = _live(hub)
    assert found is not None and found["state"] == "waiting"
    assert found["source"] == "rtsp://viewer:***@10.0.0.7/front"
    assert found["error"] == "rtsp://viewer:***@10.0.0.7/front stopped answering."
    assert "hunter2" not in json.dumps(call(hub, "GET", "/api/local/bundles").json())
    session._on_line({"type": "run", "state": "idle"})
    assert _live(hub) is None


def test_a_service_says_whether_it_runs_opens_or_waits(
    hub: Hub,
    home: LocalHome,
    fake_engine: Path,
    bundle: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(_service, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    monkeypatch.setattr(_service, "SETTLE_S", 0.3)
    system = FakeSystem()
    monkeypatch.setattr(
        hub_module,
        "Services",
        lambda h: _service.Services(h, manager_name="launchd", runner=system),
    )
    write_run(
        home, "1795968000-aaaaaaaa", [],
        summary={"run": "1795968000-aaaaaaaa", "ended_at": "2026-11-29T17:00:00.000Z",
                 "error": "the camera of a week ago"},
    )  # fmt: skip
    camera = "rtsp://10.0.0.7/front"
    began = call(hub, "POST", f"{STREET}/service", body={"source": camera})
    assert began.status == 201, began.body
    found = _live(hub)
    assert found is not None and (found["state"], found["source"]) == ("opening", camera)
    assert found["error"] is None, "an error from before the service began is not its own"
    _writing(home, "1795968100-bbbbbbbb", 12)
    found = _live(hub)
    assert found is not None and (found["state"], found["source"]) == ("running", camera)
    assert found["results_per_second"] == 30.0
    folder = home.logs_dir("deployment", "street") / "1795968100-bbbbbbbb"
    (folder / "run.json").write_text(
        json.dumps(
            {"run": folder.name, "ended_at": "2099-01-01T00:00:00.000Z", "error": "It dropped."}
        )
    )
    found = _live(hub)
    assert found is not None and (found["state"], found["error"]) == ("waiting", "It dropped.")
    assert call(hub, "DELETE", f"{STREET}/service").status == 200
    assert _live(hub) is None


def test_the_runs_route_reads_its_pages_runs_alone(
    hub: Hub, home: LocalHome, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that stopped without its summary is counted from its whole index: never for a row nobody asked for."""
    for n in range(4):
        run = f"179596800{n}-aaaaaaaa"
        write_run(
            home, run, [],
            summary={"run": run, "started_at": f"2026-11-29T17:00:0{n}.000Z", "frames": n},
        )  # fmt: skip
    made: list[str] = []
    real = hub.run_row
    monkeypatch.setattr(hub, "run_row", lambda b, f: (made.append(f.id), real(b, f))[1])
    page = call(hub, "GET", f"{STREET}/runs?limit=1&offset=1").json()
    assert [r["run"] for r in page["data"]] == ["1795968002-aaaaaaaa"] == made
    assert page["pagination"] == {"total": 4, "limit": 1, "offset": 1, "has_more": True}


# ------------------------------------------------------------------------------------------------------- this device


def test_the_status_names_the_device_and_its_guide(hub: Hub, home: LocalHome) -> None:
    status = call(hub, "GET", "/api/local/status").json()
    assert status["device"] == {"name": _facts.name_of(home), "platform": "silicon"}
    assert status["docs_url"] == "https://pictograph.io/docs/pictograph-local"


def test_the_device_says_what_it_is_and_what_is_kept_on_it(
    hub: Hub, home: LocalHome, fake_engine: Path, bundle: Path
) -> None:
    before = call(hub, "GET", "/api/local/device").json()
    model = bundle / "models" / "street-detector" / "weights.bin"
    model.write_bytes(b"w" * 5000)
    os.link(model, bundle / "models" / "street-detector" / "again.bin")
    (bundle / "models" / "elsewhere").symlink_to("/")
    write_run(home, "1795968000-aaaaaaaa", [], summary={"run": "x" * 700})
    # the frames its runs saved are no part of what a bundle is: counted by themselves
    saved = bundle / "outputs" / "captures" / "people"
    saved.mkdir(parents=True)
    (saved / "20261226T180001.000Z-000001.jpg").write_bytes(b"j" * 900)
    # a deployment whose captures a person keeps on another disk: none of what this home holds
    elsewhere = home.root.parent / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "20261226T180002.000Z-000002.jpg").write_bytes(b"j" * 7000)
    linked = home.kind_dir("deployment") / "linked" / "outputs"
    linked.mkdir(parents=True)
    (linked / "captures").symlink_to(elsewhere)
    # a model added, and the program made of it, are what models take too; one file however many bundles share it
    added = home.kind_dir("model") / "Dock"
    added.mkdir(parents=True)
    os.link(model, added / "weights.bin")
    (added / "own.bin").write_bytes(b"w" * 40)
    program = home.programs_dir / ("a" * 64)
    program.mkdir(parents=True)
    (program / "made.bin").write_bytes(b"p" * 60)
    media = home.root / "media" / "ab"
    media.mkdir(parents=True)
    (media / "street.mp4").write_bytes(b"v" * 300)
    found = call(hub, "GET", "/api/local/device").json()
    assert (found["system"], found["chip"], found["arch"]) == (
        "macOS 27.2",
        "Apple M2 Pro",
        "arm64",
    )
    assert found["platform"] == "silicon" and found["gpus"] == [] and found["memory_bytes"] > 0
    assert (
        found["home"] == str(home.root) and found["version"] and found["engine"]["state"] == "ready"
    )
    kept, was = found["storage"], before["storage"]
    assert kept["bundles_bytes"] - was["bundles_bytes"] == 5100, (
        "two names of one file, counted once"
    )
    assert (was["captures_bytes"], kept["captures_bytes"]) == (0, 900)
    assert kept["logs_bytes"] >= 700 and (was["media_bytes"], kept["media_bytes"]) == (0, 300)
    assert 0 < kept["free_bytes"] <= kept["total_bytes"]
    assert found["license"]["state"] == "missing" and "device enroll" in found["license"]["detail"]


def test_an_enrolled_device_has_the_name_it_was_enrolled_with(home: LocalHome) -> None:
    assert _facts.name_of(home) == _facts._device.default_name()
    home.device_dir.mkdir(parents=True)
    (home.device_dir / "device.json").write_text(json.dumps({"schema": 1, "name": "Front door"}))
    assert _facts.name_of(home) == "Front door"
    (home.device_dir / "device.json").write_text("{nope")
    assert _facts.name_of(home) == _facts._device.default_name(), "one it cannot read names nothing"


def test_a_linux_devices_gpus_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    said = (
        "GPU 0: NVIDIA L4 (UUID: GPU-6d1f0d3c-8a1c-4b55-9d1c-0a1b2c3d4e5f)\n"
        "  MIG 1g.5gb Device 0: (UUID: MIG-6d1f0d3c-8a1c-4b55-9d1c-0a1b2c3d4e5f)\n"
        "GPU 1: Orin (nvgpu)\n"
    )
    monkeypatch.setattr(_engine, "host_gpus", lambda: said)
    assert _facts.gpus() == ["NVIDIA L4", "Orin (nvgpu)"]
    monkeypatch.setattr(_engine, "host_gpus", lambda: None)
    assert _facts.gpus() == []


def test_the_devices_checks_are_doctors(home: LocalHome, fake_engine: Path) -> None:
    class Client:
        closed = 0

        def close(self) -> None:
            Client.closed += 1

    def key(checks: dict[str, Any]) -> str:
        return next(c["status"] for c in checks["data"] if c["check"] == "api_key")

    with Hub(home, port=0) as alone:
        answer = call(alone, "GET", "/api/local/device/checks").json()
        names = [c["check"] for c in answer["data"]]
        assert names[:2] == ["system", "engine"] and {"disk", "mode", "device"} <= set(names)
        for c in answer["data"]:  # its words, and where it is kept apart from them
            assert set(c) - {"path"} == {"check", "status", "detail"}
            # a sentence, or a figure first ("23.2 GB free"); a system by its own name ("macOS ...")
            assert c["check"] == "system" or not c["detail"][0].islower(), c
            assert ("path" in c) is (c["check"] in ("engine", "disk")), c
        assert answer["pagination"]["total"] == len(names) and key(answer) != "ok"
        assert call(alone, "GET", "/api/local/device/other").status == 404
        assert call(alone, "GET", "/api/local/device?x=1").status == 400
        assert call(alone, "GET", "/api/local/device", token=None).status == 401
    with Hub(home, port=0, client=lambda: Client()) as keyed:  # type: ignore[arg-type, return-value]
        assert key(call(keyed, "GET", "/api/local/device/checks").json()) == "ok"
    assert Client.closed >= 1
