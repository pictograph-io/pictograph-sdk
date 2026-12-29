"""A Linux + CUDA run pinned to one of the device's NVIDIA GPUs (`--gpu`; ROADMAP Program P, E2: "GPU pinning"). On a
device of several GPUs every container saw all of them and PRT ran on the first, so every deployment shared GPU 0:
a pinned run is given its GPU alone (Docker's `--gpus device=...`), which it sees as its first. A service keeps its pin
across a restart and an upgrade; a Mac, a Jetson and a GPU the device does not have are refused in words."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pictograph.cli._app import app
from pictograph.local import _engine, _service
from pictograph.local._engine import check_gpu, cuda_words, engine_command
from pictograph.local._errors import LocalInputError
from pictograph.local._service import (
    Services,
    record_flags,
    restart_plan,
    service_id,
    start_service,
)
from pictograph.local._store import LocalHome
from tests.unit.local.helpers import make_bundle
from tests.unit.local.test_service import FakeSystem

SMI = (
    "GPU 0: NVIDIA L4 (UUID: GPU-1b6f0d0a-6f43-4a1e-9b2f-0c8a5d3e2f10)\n"
    "GPU 1: NVIDIA L4 (UUID: GPU-7c2e9a41-2d5b-4f6c-8e3a-1f4b6c8d0e22)\n"
)
SECOND = "GPU-7c2e9a41-2d5b-4f6c-8e3a-1f4b6c8d0e22"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalHome:
    """test_service.py's: units written under tmp_path, never this device's; Linux with two L4s and Docker, no
    Jetson."""
    monkeypatch.setattr(_service, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    monkeypatch.setattr(_service, "systemd_user_dir", lambda: tmp_path / "systemd-user")
    monkeypatch.setattr(_service, "LAUNCH_DAEMONS_DIR", tmp_path / "LaunchDaemons")
    monkeypatch.setattr(_service, "is_root", lambda: False)
    monkeypatch.setattr(_service, "SETTLE_S", 0.3)
    monkeypatch.setattr(_engine, "docker_rootless", lambda _docker: False, raising=False)
    monkeypatch.setattr(_engine, "TEGRA_RELEASE", tmp_path / "missing")
    monkeypatch.setattr(_engine, "host_gpus", lambda: SMI)
    # a restart finds Docker again: this machine's, which the machine running the test may not have
    monkeypatch.setattr(_engine, "find_docker", lambda: Path("/usr/bin/docker"))
    (tmp_path / "clip.mp4").write_bytes(b"\0" * 64)
    return LocalHome(tmp_path / "home")


def _gpus_words(words: list[str]) -> str:
    return words[words.index("--gpus") + 1]


def test_a_pinned_container_is_given_its_gpu_alone_and_an_unpinned_one_every_gpu(
    tmp_path: Path,
) -> None:
    pinned, _ = cuda_words(["run", "--headless"], bundle_dir=tmp_path / "b", gpu="1")
    every, _ = cuda_words(["run", "--headless"], bundle_dir=tmp_path / "b")
    by_uuid, _ = cuda_words(["run", "--headless"], bundle_dir=tmp_path / "b", gpu=SECOND)
    assert _gpus_words(pinned) == "device=1" and pinned.count("--gpus") == 1
    assert _gpus_words(every) == "all"
    assert _gpus_words(by_uuid) == f"device={SECOND}"


def test_docker_keeps_no_copy_of_what_an_engine_says(tmp_path: Path) -> None:
    """Every engine container runs with Docker's `none` log driver: a service's stats line a second would otherwise grow
    the json-file log without a cap for weeks. The attached stream still carries the engine's lines to the SDK."""
    for args in (
        ["run", "--headless"],
        ["run", "--keep-open"],
        ["prepare", "--bundle", str(tmp_path / "b")],
    ):
        words, _ = cuda_words(args, bundle_dir=tmp_path / "b")
        assert words[words.index("--log-driver") + 1] == "none", args
    service, _ = cuda_words(
        ["run", "--headless"], bundle_dir=tmp_path / "b", container="pictograph-local-x"
    )
    assert service[service.index("--log-driver") + 1] == "none"


def test_a_pin_is_an_index_or_a_uuid_the_device_has(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert check_gpu(None, accelerator="cuda") is None
    assert check_gpu(" 1 ", accelerator="cuda") == "1"
    assert check_gpu(SECOND.upper().replace("GPU-", "GPU-"), accelerator="cuda") == SECOND.upper()
    for bad in ("1,2", "all", "device=1", "-1", "GPU-1", "0; rm -rf /", ""):
        with pytest.raises(LocalInputError) as refused:
            check_gpu(bad, accelerator="cuda")
        assert refused.value.code == "bad_gpu"
    with pytest.raises(LocalInputError, match=r"no GPU 2\. GPUs here: GPU 0: NVIDIA L4") as absent:
        check_gpu("2", accelerator="cuda")
    assert absent.value.code == "no_such_gpu"
    with pytest.raises(LocalInputError) as gone:
        check_gpu("GPU-00000000-0000-0000-0000-000000000000", accelerator="cuda")
    assert gone.value.code == "no_such_gpu"
    monkeypatch.setattr(_engine, "host_gpus", lambda: None)
    assert check_gpu("7", accelerator="cuda") == "7", (
        "a device that cannot say leaves the pin to Docker to refuse"
    )


def test_a_mac_and_a_jetson_refuse_a_pin_in_words(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(LocalInputError) as mac:
        check_gpu("0", accelerator="silicon")
    assert mac.value.code == "gpu_not_cuda" and "macOS + Apple silicon" in str(mac.value)
    with pytest.raises(LocalInputError) as words:
        engine_command(
            Path("/e"),
            ["run"],
            accelerator="silicon",
            bundle_dir=Path("/b"),
            offline=False,
            gpu="0",
        )
    assert words.value.code == "gpu_not_cuda"
    monkeypatch.setattr(_engine, "jetson_release", lambda: "R36.4.0")
    with pytest.raises(LocalInputError) as jetson:
        check_gpu("0", accelerator="cuda")
    assert jetson.value.code == "gpu_on_jetson"


def test_a_pinned_service_keeps_its_gpu_through_a_restart(home: LocalHome, tmp_path: Path) -> None:
    """Its unit gives the container its GPU alone, its record keeps the pin, and the restart an upgrade or a mode switch
    makes (restart_plan, from the record) gives the same GPU again."""
    make_bundle(home, name="street-cuda", accelerator="cuda")
    system = FakeSystem()
    services = Services(home, manager_name="systemd", runner=system)
    start_service(
        home,
        home.bundle("deployment", "street-cuda"),
        Path("/usr/bin/docker"),
        source=str(tmp_path / "clip.mp4"),
        services=services,
        gpu="1",
    )
    sid = service_id(home, "deployment", "street-cuda")
    unit = tmp_path / "systemd-user" / f"pictograph-local-{sid}.service"
    exec_start = next(ln for ln in unit.read_text().splitlines() if ln.startswith("ExecStart="))
    assert " --gpus device=1 " in exec_start and "--gpus all" not in exec_start
    record = services.record("deployment", "street-cuda")
    assert record is not None and record_flags(record) == {"gpu": "1"}
    unit.unlink()
    plan = restart_plan(home, "deployment", "street-cuda", services=services)
    assert plan is not None
    plan()
    again = next(ln for ln in unit.read_text().splitlines() if ln.startswith("ExecStart="))
    assert " --gpus device=1 " in again


def test_a_service_started_without_a_pin_is_given_every_gpu_as_before(
    home: LocalHome, tmp_path: Path
) -> None:
    make_bundle(home, name="street-cuda", accelerator="cuda")
    services = Services(home, manager_name="systemd", runner=FakeSystem())
    start_service(
        home,
        home.bundle("deployment", "street-cuda"),
        Path("/usr/bin/docker"),
        source=str(tmp_path / "clip.mp4"),
        services=services,
    )
    sid = service_id(home, "deployment", "street-cuda")
    unit = (tmp_path / "systemd-user" / f"pictograph-local-{sid}.service").read_text()
    assert " --gpus all " in unit
    record = services.record("deployment", "street-cuda")
    assert record is not None and "gpu" not in record_flags(record)


def test_the_cli_pins_a_service_and_refuses_a_gpu_this_device_lacks(
    home: LocalHome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_bundle(home, name="street-cuda", accelerator="cuda")
    monkeypatch.setenv("PICTOGRAPH_LOCAL_HOME", str(home.root))
    system = FakeSystem()
    monkeypatch.setattr(
        "pictograph.cli.commands.local._services",
        lambda h: Services(h, manager_name="systemd", runner=system),
    )
    monkeypatch.setattr(
        "pictograph.cli.commands.local._check_runs_here", lambda _b: Path("/usr/bin/docker")
    )
    runner = CliRunner()
    clip = str(tmp_path / "clip.mp4")
    refused = runner.invoke(
        app,
        ["local", "deployments", "start", "street-cuda", "--source", clip, "--gpu", "5", "--json"],
    )
    assert refused.exit_code != 0
    assert json.loads(refused.stderr.splitlines()[-1])["error"]["code"] == "no_such_gpu"
    started = runner.invoke(
        app,
        ["local", "deployments", "start", "street-cuda", "--source", clip, "--gpu", "0", "--json"],
    )
    assert started.exit_code == 0, started.output
    record = Services(home, manager_name="systemd", runner=system).record(
        "deployment", "street-cuda"
    )
    assert record is not None and record_flags(record) == {"gpu": "0"}
    assert "device=0" in record["argv"]
