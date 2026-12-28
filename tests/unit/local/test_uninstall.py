"""Pictograph local taken off a device (`pictograph local uninstall`), an upgrade's services moved onto the SDK's engine
(`pictograph local restart`) and doctor's word for a service on another engine image (ROADMAP Program P: "uninstall and
upgrade"). Services on the scripted launchd / systemd of test_service.py; Docker answered here."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from pictograph.cli._app import app
from pictograph.local import LocalHome, _captures, _doctor as doctor, _service, _workflows
from pictograph.local._errors import LocalConflictError, LocalInputError
from pictograph.local._service import Services, image_of
from pictograph.local._uninstall import CUDA_REPOSITORY, check_removable, strangers, uninstall
from tests.unit.local.helpers import make_bundle
from tests.unit.local.test_service import FakeSystem

OLD = f"{CUDA_REPOSITORY}:0.1.1@sha256:" + "1" * 64


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalHome:
    """test_service.py's: units written under tmp_path, never this device's, and no root."""
    monkeypatch.setattr(_service, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    monkeypatch.setattr(_service, "systemd_user_dir", lambda: tmp_path / "systemd-user")
    monkeypatch.setattr(_service, "LAUNCH_DAEMONS_DIR", tmp_path / "LaunchDaemons")
    monkeypatch.setattr(_service, "is_root", lambda: False)
    return LocalHome(tmp_path / "home")


class WithDocker:
    """The scripted service manager, and Docker: two engine images of the CUDA repository and the plans volume."""

    def __init__(self, system: FakeSystem) -> None:
        self.system = system
        self.docker: list[list[str]] = []

    def __call__(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        if argv[:1] == ["/usr/bin/docker"] and argv[1:3] in (
            ["image", "ls"],
            ["image", "rm"],
            ["volume", "rm"],
        ):
            self.docker.append(argv)
            out = "a1b2\nc3d4\n" if argv[1:3] == ["image", "ls"] else ""
            return subprocess.CompletedProcess(argv, 0, out, "")
        return self.system(argv)


def _home_with_runs(home: LocalHome) -> None:
    for folder in ("deployments/street", "logs/deployment/street", "services", "media"):
        (home.root / folder).mkdir(parents=True, exist_ok=True)
    (home.root / "config.json").write_text('{"mode": "connected"}')


def _start(services: Services, name: str, *, image: str | None = None) -> None:
    argv = (
        ["/usr/bin/docker", "run", "--rm", "--name", f"c-{name}", image, "run", "--bundle", "/b"]
        if image
        else ["/e", "run", "--bundle", "/b"]
    )
    services.install(
        "deployment",
        name,
        argv=argv,
        source="clip.mp4",
        docker="/usr/bin/docker" if image else None,
        settle_s=0.3,
    )


def test_uninstall_takes_every_service_the_engines_images_its_volume_and_the_home(
    home: LocalHome,
) -> None:
    _home_with_runs(home)
    runner = WithDocker(FakeSystem())
    services = Services(home, manager_name="systemd", runner=runner)  # type: ignore[arg-type]
    _start(services, "street")
    _start(services, "gate", image=OLD)
    done = uninstall(home, keep_data=False, services=services, docker="/usr/bin/docker")
    assert sorted(s["name"] for s in done["services"]) == ["gate", "street"]
    assert services.records() == [] and runner.system.loaded == set(), "every unit stopped and gone"
    assert (
        runner.docker[0][:3] == ["/usr/bin/docker", "image", "ls"]
        and runner.docker[0][-1] == CUDA_REPOSITORY
    )
    assert done["images"] == ["a1b2", "c3d4"] and done["plans_volume"]
    assert done["home"] == str(home.root) and not home.root.exists()


def test_with_its_data_kept_the_home_stays(home: LocalHome) -> None:
    _home_with_runs(home)
    services = Services(home, manager_name="systemd", runner=WithDocker(FakeSystem()))  # type: ignore[arg-type]
    _start(services, "street")
    done = uninstall(home, keep_data=True, services=services, docker="/usr/bin/docker")
    assert done["home"] is None and (home.root / "deployments" / "street").is_dir()
    assert services.records() == []


def test_a_folder_that_is_no_home_is_never_removed_and_nothing_changes_first(
    home: LocalHome,
    tmp_path: Path,
) -> None:
    """PICTOGRAPH_LOCAL_HOME set to the wrong place must remove nothing: a folder holding what Pictograph local never
    makes is refused before any service is touched."""
    _home_with_runs(home)
    (home.root / "thesis.docx").write_text("years of work")
    runner = WithDocker(FakeSystem())
    services = Services(home, manager_name="systemd", runner=runner)  # type: ignore[arg-type]
    _start(services, "street")
    with pytest.raises(LocalInputError, match=r"thesis\.docx") as refused:
        uninstall(home, keep_data=False, services=services, docker="/usr/bin/docker")
    assert refused.value.code == "not_a_home"
    assert services.records() != [] and runner.docker == [] and (home.root / "thesis.docx").exists()
    assert strangers(home.root) == ["thesis.docx"]
    for root in (Path.home(), Path("/"), Path.home().parent):
        with pytest.raises(LocalInputError, match="no Pictograph local home"):
            check_removable(root)
    (home.root / ".config.json.3fa2.tmp").write_text("")  # its own file mid-write is no stranger
    assert strangers(home.root) == ["thesis.docx"]


def test_a_home_that_holds_all_it_may_is_a_home(home: LocalHome) -> None:
    """Every folder Pictograph local makes in its home is its own: a home with a model on it was refused as a stranger's until
    2026-12-26."""
    make_bundle(home, "model", "Dock vehicles")
    make_bundle(home)
    make_bundle(home, "workflow", "gate")
    for made in (
        home.programs_dir,
        home.device_dir,
        home.root / _workflows.MARKS_DIR,
        home.root / "logs",
        home.root / "media",
    ):
        made.mkdir(parents=True, exist_ok=True)
    assert strangers(home.root) == []
    check_removable(home.root)


def test_an_uninstall_says_the_captured_frames_go_too(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PICTOGRAPH_LOCAL_HOME", str(home.root))
    top = _captures.root(make_bundle(home))
    top.mkdir(parents=True)
    ask = ["local", "uninstall", "--json"]
    said = " ".join(CliRunner().invoke(app, ask).output.split())
    assert "every model, deployment, workflow and log kept in" in said
    for i in range(2):
        (top / f"20261226T18000{i}.000Z-00000{i}.jpg").write_bytes(b"x")
    said = " ".join(CliRunner().invoke(app, ask).output.split())
    assert "every model, deployment, workflow and log, and 2 captured frames kept in" in said


def test_a_service_that_cannot_be_removed_stops_the_uninstall_before_anything_else_goes(
    home: LocalHome,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _home_with_runs(home)
    system = FakeSystem()
    runner = WithDocker(system)
    services = Services(home, manager_name="launchd", runner=runner)  # type: ignore[arg-type]
    services.install(
        "deployment", "street", argv=["/e", "run"], source="clip.mp4", at_boot=True, settle_s=0.3
    )
    system.administrator = False
    monkeypatch.setattr(_service.sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(LocalConflictError, match="administrator's password"):
        uninstall(home, keep_data=False, services=services, docker="/usr/bin/docker")
    assert services.records() != [] and runner.docker == [] and home.root.exists()


def test_restart_moves_every_service_onto_this_sdks_engine_and_doctor_says_which_are_not(
    home: LocalHome,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Linux + CUDA service's unit names the image it was started with, so an upgrade of the SDK moves none of them:
    doctor names each one on another image, with `pictograph local restart` as its fix."""
    system = FakeSystem()
    services = Services(home, manager_name="systemd", runner=system)
    _start(services, "gate", image=OLD)
    record = services.record("deployment", "gate")
    assert record is not None and image_of(record) == OLD
    assert image_of({"argv": ["/e", "run"], "container": None}) is None, (
        "a Mac's service runs the engine at its path"
    )
    monkeypatch.setattr(doctor, "Services", Services, raising=False)
    monkeypatch.setattr(
        _service, "Services", lambda h, **_kw: Services(h, manager_name="systemd", runner=system)
    )
    rows = doctor._services_rows(home.root)
    assert (
        rows[0]["status"] == "warn"
        and OLD in rows[0]["detail"]
        and "pictograph local restart" in rows[0]["detail"]
    )
    monkeypatch.setattr(doctor._engine, "cuda_image", lambda: OLD)
    assert doctor._services_rows(home.root)[0] == {
        "check": "services",
        "status": "ok",
        "detail": "1 service installed",
    }
    services.uninstall("deployment", "gate")
    assert doctor._services_rows(home.root) == [], "no service: no row"


def test_the_cli_asks_before_it_removes_a_home_and_restarts_what_runs(
    home: LocalHome,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _home_with_runs(home)
    monkeypatch.setenv("PICTOGRAPH_LOCAL_HOME", str(home.root))
    system = WithDocker(FakeSystem())
    made: list[Any] = []

    def services_here(h: LocalHome) -> Services:
        made.append(h)
        return Services(h, manager_name="systemd", runner=system)  # type: ignore[arg-type]

    monkeypatch.setattr("pictograph.cli.commands.local._services", services_here)
    monkeypatch.setattr(
        "pictograph.local._uninstall.shutil.which", lambda _name: None
    )  # no Docker on this device
    runner = CliRunner()
    nothing = runner.invoke(app, ["local", "restart"])
    assert nothing.exit_code == 0 and "No service runs" in nothing.stdout
    refused = runner.invoke(app, ["local", "uninstall", "--json"])
    assert refused.exit_code == 6, refused.output
    assert json.loads(refused.stderr.splitlines()[-1])["error"]["code"] == "confirm_required"
    assert home.root.exists(), "nothing removed without a yes"
    gone = runner.invoke(app, ["local", "uninstall", "--yes", "--json"])
    assert gone.exit_code == 0, gone.output
    assert json.loads(gone.stdout)["home"] == str(home.root) and not home.root.exists()


def test_an_enrolled_device_is_told_it_stays_enrolled_before_and_after_its_home_goes(
    home: LocalHome,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The license is kept in the home, so the home's removal takes it; the device stays enrolled in its organization
    (and counted among its devices). Said in the refusal that asks for --yes, and again once it is done, by name and id
    - never found out on an invoice. --keep-data keeps the license with the rest."""
    from pictograph.local import _device

    _home_with_runs(home)
    folder = _device.make_folder(home)
    (folder / "device.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "id": "11111111-1111-4111-8111-111111111111",
                "name": "studio",
                "token": "x",
            }
        )
    )
    monkeypatch.setenv("PICTOGRAPH_LOCAL_HOME", str(home.root))
    monkeypatch.setattr(
        "pictograph.cli.commands.local._services",
        lambda h: Services(h, manager_name="systemd", runner=WithDocker(FakeSystem())),  # type: ignore[arg-type]
    )
    monkeypatch.setattr("pictograph.local._uninstall.shutil.which", lambda _name: None)
    runner = CliRunner()
    refused = runner.invoke(app, ["local", "uninstall", "--json"])
    said = json.loads(refused.stderr.splitlines()[-1])["error"]["message"]
    assert refused.exit_code == 6 and 'stays enrolled in its organization as "studio"' in said
    assert "`pictograph local device remove` first ends both" in said
    kept = runner.invoke(app, ["local", "uninstall", "--keep-data", "--json"])
    assert kept.exit_code == 0 and json.loads(kept.stdout)["still_enrolled"] is None
    assert (folder / "device.json").exists(), "--keep-data keeps the license with the rest"
    gone = runner.invoke(app, ["local", "uninstall", "--yes"])
    assert gone.exit_code == 0, gone.output
    assert (
        'still enrolled in its organization as "studio" (11111111-1111-4111-8111-111111111111)'
        in gone.stderr
    )
    assert not home.root.exists()
