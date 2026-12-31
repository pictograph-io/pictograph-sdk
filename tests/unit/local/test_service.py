"""A local deployment kept running by the operating system (``pictograph.local._service``): launchd's agent and
systemd's user unit as written, the system's answers read, and a service installed, watched, replaced and removed -
against a stand-in for launchctl / systemctl that keeps the state they would."""

from __future__ import annotations

import getpass
import json
import plistlib
import stat
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from pictograph.local import _service
from pictograph.local._errors import EngineError, LocalConflictError
from pictograph.local._service import (
    RESTART_S,
    SOURCE_FILE_ENV,
    Services,
    ServiceStatus,
    launchd_plist,
    parse_launchctl_print,
    parse_systemctl_show,
    service_id,
    systemd_unit,
    systemd_word,
)
from pictograph.local._store import LocalHome

if TYPE_CHECKING:
    from collections.abc import Sequence

RUNNING_PRINT = """gui/501/io.pictograph.local.deployment-street-1a2b3c4d = {
\tactive count = 1
\tpath = /Users/x/Library/LaunchAgents/io.pictograph.local.deployment-street-1a2b3c4d.plist
\ttype = LaunchAgent
\tstate = running

\tprogram = /opt/engine
\targuments = {
\t\t/opt/engine
\t\trun
\t}

\tdomain = gui/501 [100020]
\truns = 1
\tpid = 4242
\tlast exit code = (never exited)
}
"""

ENDED_PRINT = """gui/501/io.pictograph.local.deployment-street-1a2b3c4d = {
\tstate = not running
\truns = 3
\tlast exit code = 2
}
"""


class FakeSystem:
    """launchctl, systemctl, journalctl, loginctl and docker as their answers: a loaded job runs (``pid``) unless it
    was told to end at once (``ends_with`` its exit code)."""

    def __init__(
        self,
        *,
        ends_with: int | None = None,
        refuse_load: str | None = None,
        exiting_prints: int = 0,
        administrator: bool = True,
    ) -> None:
        self.calls: list[list[str]] = []
        #: what ran as root (`sudo -n ...`), as it was asked
        self.privileged: list[list[str]] = []
        #: whether `sudo -n` finds an administrator's password given (a terminal asked it before)
        self.administrator = administrator
        self.loaded: set[str] = set()
        self.ends_with = ends_with
        self.refuse_load = refuse_load
        self.prints = 0
        #: prints that still find a job booted out (its engine ending its run), as launchd answers
        self.exiting_prints = exiting_prints
        self.exiting: dict[str, int] = {}

    def __call__(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        argv = list(argv)
        self.calls.append(argv)
        out, code, err = "", 0, ""
        if argv[:2] == [_service.SUDO, "-n"]:
            if not self.administrator:
                return subprocess.CompletedProcess(argv, 1, "", "sudo: a password is required")
            argv = argv[2:]
            self.privileged.append(argv)
            if argv == ["true"]:
                return subprocess.CompletedProcess(argv, 0, "", "")
        if argv[:1] == [_service.LAUNCHCTL]:
            argv = ["launchctl", *argv[1:]]
        if argv[:2] == ["launchctl", "bootstrap"]:
            if self.refuse_load:
                code, err = 5, self.refuse_load
            else:
                self.loaded.add(Path(argv[3]).stem)
        elif argv[:2] == ["launchctl", "bootout"]:
            label = argv[2].rsplit("/", 1)[1]
            self.loaded.discard(label)
            if self.exiting_prints:
                self.exiting[label] = self.exiting_prints
        elif argv[:2] == ["launchctl", "print"]:
            label = argv[2].rsplit("/", 1)[1]
            if self.exiting.get(label):
                self.exiting[label] -= 1
                out = RUNNING_PRINT
            elif label not in self.loaded:
                code, err = 113, "Could not find service"
            else:
                self.prints += 1
                out = ENDED_PRINT if self.ends_with is not None else RUNNING_PRINT
        elif argv[:3] == ["systemctl", "--user", "enable"]:
            self.loaded.add(argv[-1])
        elif argv[:3] == ["systemctl", "--user", "disable"]:
            self.loaded.discard(argv[-1])
        elif argv[:3] == ["systemctl", "--user", "show"]:
            unit = argv[3]
            if unit not in self.loaded:
                out = "LoadState=not-found\nActiveState=inactive\nSubState=dead\nMainPID=0\n"
            elif self.ends_with is not None:
                out = (
                    f"LoadState=loaded\nActiveState=activating\nSubState=auto-restart\nMainPID=0\n"
                    f"NRestarts=2\nExecMainStatus={self.ends_with}\n"
                )
            else:
                out = "LoadState=loaded\nActiveState=active\nSubState=running\nMainPID=777\nNRestarts=0\n"
        elif argv[0] == "journalctl":
            out = "engine: the source is not there\n"
        return subprocess.CompletedProcess(argv, code, out, err)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalHome:
    monkeypatch.setattr(_service, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    monkeypatch.setattr(_service, "systemd_user_dir", lambda: tmp_path / "systemd-user")
    monkeypatch.setattr(_service, "LAUNCH_DAEMONS_DIR", tmp_path / "LaunchDaemons")
    monkeypatch.setattr(_service, "is_root", lambda: False)
    return LocalHome(tmp_path / "home")


def test_a_service_is_named_by_its_kind_slug_and_a_hash_of_its_home_kind_and_name(
    tmp_path: Path,
) -> None:
    a = LocalHome(tmp_path / "a")
    sid = service_id(a, "deployment", "Swift Falcon")
    assert sid.startswith("deployment-swift-falcon-") and len(sid.rsplit("-", 1)[1]) == 8
    assert sid == service_id(a, "deployment", "Swift Falcon")
    assert sid != service_id(a, "deployment", "swift falcon")  # one slug, two names
    assert sid != service_id(
        LocalHome(tmp_path / "b"), "deployment", "Swift Falcon"
    )  # one name, two homes
    assert service_id(a, "workflow", "Ünïcødé 日本").startswith("workflow-n-c-d-")
    assert service_id(a, "workflow", "日本語").startswith("workflow-bundle-")
    assert all(c.isalnum() or c in "-." for c in _service.launchd_label(sid))


def test_the_launchd_agent_runs_at_load_is_kept_alive_and_drops_its_stdout(tmp_path: Path) -> None:
    argv = [
        "/opt/pictograph-local-engine",
        "run",
        "--bundle",
        "/h/deployments/Swift Falcon",
        "--headless",
    ]
    plist = plistlib.loads(
        launchd_plist(
            "io.pictograph.local.x", argv, error_path=tmp_path / "x.err", workdir=tmp_path
        )
    )
    assert plist["ProgramArguments"] == argv  # a name's space stays one argument
    assert plist["RunAtLoad"] is True and plist["KeepAlive"] is True
    assert plist["ThrottleInterval"] == RESTART_S
    assert plist["ProcessType"] == "Interactive"
    assert plist["StandardOutPath"] == "/dev/null"
    assert plist["StandardErrorPath"] == str(tmp_path / "x.err")


def test_a_systemd_command_lines_words_are_quoted_and_its_specifiers_doubled() -> None:
    assert systemd_word("/usr/bin/docker") == "/usr/bin/docker"
    assert systemd_word("/h/deployments/Swift Falcon") == '"/h/deployments/Swift Falcon"'
    assert systemd_word("50%") == "50%%"
    assert systemd_word("$HOME") == "$$HOME"
    assert systemd_word('say "hi"') == '"say \\"hi\\""'
    assert systemd_word("a\\b") == '"a\\\\b"'
    assert systemd_word(";") == '";"'
    assert systemd_word("") == '""'


def test_the_systemd_unit_starts_again_however_often_and_stops_its_container_by_name() -> None:
    unit = systemd_unit(
        'Pictograph local deployment "100% street"',
        [
            "/usr/bin/docker",
            "run",
            "--rm",
            "--name",
            "pictograph-local-x",
            "img",
            "run",
            "--bundle",
            "/a b",
        ],
        docker="/usr/bin/docker",
        container="pictograph-local-x",
    )
    assert 'Description=Pictograph local deployment "100%% street"' in unit
    assert (
        "StartLimitIntervalSec=0" in unit
        and "Restart=always" in unit
        and f"RestartSec={RESTART_S}" in unit
    )
    assert "ExecStartPre=-/usr/bin/docker rm -f pictograph-local-x" in unit
    assert (
        'ExecStart=/usr/bin/docker run --rm --name pictograph-local-x img run --bundle "/a b"'
        in unit
    )
    assert (
        "ExecStop=-/usr/bin/docker stop -t 15 pictograph-local-x" in unit
    )  # an ended container is no failure
    assert "StandardOutput=null" in unit and "WantedBy=default.target" in unit


def test_the_systems_answers_are_read() -> None:
    assert parse_launchctl_print(RUNNING_PRINT) == ServiceStatus(
        "running", pid=4242, starts=1, last_exit=None
    )
    assert parse_launchctl_print(ENDED_PRINT) == ServiceStatus(
        "restarting", pid=None, starts=3, last_exit=2
    )
    shown = "LoadState=loaded\nActiveState=active\nSubState=running\nMainPID=777\nNRestarts=4\nExecMainStatus=0\n"
    assert parse_systemctl_show(shown) == ServiceStatus("running", pid=777, starts=5, last_exit=0)
    assert parse_systemctl_show("LoadState=not-found\n").state == "absent"


def test_a_launchd_service_is_installed_watched_described_and_removed(
    home: LocalHome, tmp_path: Path
) -> None:
    system = FakeSystem()
    services = Services(home, manager_name="launchd", runner=system)
    argv = ["/opt/pictograph-local-engine", "run", "--bundle", "/b", "--headless"]
    got = services.install("deployment", "Street", argv=argv, source="camera", settle_s=0.3)
    sid = service_id(home, "deployment", "Street")
    plist = tmp_path / "LaunchAgents" / f"io.pictograph.local.{sid}.plist"
    assert plist.is_file() and plistlib.loads(plist.read_bytes())["ProgramArguments"] == argv
    assert got["state"] == "running" and got["pid"] == 4242 and got["source"] == "camera"
    assert ["launchctl", "bootstrap", f"gui/{_service.os.getuid()}", str(plist)] in system.calls
    described = services.describe("deployment", "Street")
    assert described is not None and described["state"] == "running" and described["argv"] == argv
    assert [r["name"] for r in services.records()] == ["Street"]
    assert services.uninstall("deployment", "Street") is True
    assert not plist.exists() and services.record("deployment", "Street") is None
    assert services.describe("deployment", "Street") is None
    assert services.uninstall("deployment", "Street") is False


def test_stopping_waits_until_launchd_no_longer_has_the_job(home: LocalHome) -> None:
    # launchctl bootout returns while the engine still ends its run: found live, a print right after still saw the job
    system = FakeSystem(exiting_prints=3)
    services = Services(home, manager_name="launchd", runner=system)
    services.install("deployment", "Street", argv=["/e", "run"], source="camera", settle_s=0.3)
    sid = service_id(home, "deployment", "Street")
    assert services.uninstall("deployment", "Street")
    assert system.exiting[f"io.pictograph.local.{sid}"] == 0  # every exiting print was waited out
    assert services.status(sid).state == "absent"


def test_starting_a_running_service_again_replaces_it(home: LocalHome) -> None:
    system = FakeSystem()
    services = Services(home, manager_name="launchd", runner=system)
    services.install(
        "deployment",
        "Street",
        argv=["/e", "run", "--source", "camera"],
        source="camera",
        settle_s=0.3,
    )
    services.install(
        "deployment",
        "Street",
        argv=["/e", "run", "--source", "camera:1"],
        source="camera:1",
        settle_s=0.3,
    )
    verbs = [c[1] for c in system.calls if c[0] == "launchctl" and c[1] in ("bootstrap", "bootout")]
    assert verbs == ["bootstrap", "bootout", "bootstrap"]
    found = services.record("deployment", "Street")
    assert found is not None and found["source"] == "camera:1"


def test_an_engine_that_ends_as_its_service_starts_is_said_and_the_service_removed(
    home: LocalHome,
) -> None:
    system = FakeSystem(ends_with=2)
    services = Services(home, manager_name="launchd", runner=system)
    sid = service_id(home, "deployment", "Street")

    def say_it(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if list(argv[:2]) == ["launchctl", "bootstrap"]:
            services.error_path(sid).write_text("error: the file /nope.mp4 is not there\n")
        return system(argv)

    services.run = say_it
    with pytest.raises(EngineError, match=r"exit 2.*the file /nope.mp4 is not there"):
        services.install(
            "deployment", "Street", argv=["/e", "run"], source="/nope.mp4", settle_s=0.3
        )
    assert services.record("deployment", "Street") is None
    assert not services.unit_path(sid).exists()
    assert [
        "launchctl",
        "bootout",
        f"gui/{_service.os.getuid()}/io.pictograph.local.{sid}",
    ] in system.calls


def test_a_unit_the_system_refuses_is_said_and_removed(home: LocalHome) -> None:
    services = Services(
        home,
        manager_name="launchd",
        runner=FakeSystem(refuse_load="Bootstrap failed: 5: Input/output error"),
    )
    with pytest.raises(EngineError, match="Input/output error"):
        services.install("deployment", "Street", argv=["/e", "run"], source="camera", settle_s=0.3)
    assert services.records() == []


def test_a_systemd_service_of_a_cuda_bundle_names_its_container_and_clears_it(
    home: LocalHome, tmp_path: Path
) -> None:
    system = FakeSystem()
    services = Services(home, manager_name="systemd", runner=system)
    argv = ["/usr/bin/docker", "run", "--rm", "--name", "c", "img", "run", "--headless"]
    got = services.install(
        "deployment",
        "Street",
        argv=argv,
        source="rtsp://cam/live",
        docker="/usr/bin/docker",
        settle_s=0.3,
    )
    sid = service_id(home, "deployment", "Street")
    unit = tmp_path / "systemd-user" / f"pictograph-local-{sid}.service"
    assert (
        unit.is_file()
        and f"ExecStartPre=-/usr/bin/docker rm -f pictograph-local-{sid}" in unit.read_text()
    )
    assert (
        got["state"] == "running"
        and got["pid"] == 777
        and got["container"] == f"pictograph-local-{sid}"
    )
    assert [
        "systemctl",
        "--user",
        "enable",
        "--now",
        f"pictograph-local-{sid}.service",
    ] in system.calls
    assert services.uninstall("deployment", "Street")
    assert ["/usr/bin/docker", "rm", "-f", f"pictograph-local-{sid}"] in system.calls
    assert [
        "systemctl",
        "--user",
        "disable",
        "--now",
        f"pictograph-local-{sid}.service",
    ] in system.calls
    assert not unit.exists()


def test_a_systemd_service_that_keeps_ending_is_said_from_the_journal(home: LocalHome) -> None:
    services = Services(home, manager_name="systemd", runner=FakeSystem(ends_with=1))
    with pytest.raises(EngineError, match="the source is not there"):
        services.install("deployment", "Street", argv=["/e", "run"], source="camera", settle_s=0.3)
    assert services.records() == []


def test_a_device_with_no_service_manager_is_said(home: LocalHome) -> None:
    services = Services(home, manager_name="", runner=FakeSystem())
    with pytest.raises(LocalConflictError) as e:
        services.install("deployment", "Street", argv=["/e"], source="camera")
    assert e.value.code == "no_service_manager"
    assert services.describe("deployment", "Street") is None


def test_the_manager_is_launchd_on_a_mac_and_systemd_on_linux(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_service.sys, "platform", "darwin")
    assert _service.manager() == "launchd"
    monkeypatch.setattr(_service.sys, "platform", "linux")
    monkeypatch.setattr(
        _service.shutil, "which", lambda name: "/usr/bin/systemctl" if name == "systemctl" else None
    )
    assert _service.manager() == "systemd"
    monkeypatch.setattr(_service.shutil, "which", lambda _name: None)
    assert _service.manager() is None
    monkeypatch.setattr(_service.sys, "platform", "win32")
    assert _service.manager() is None


def _record_shape(found: dict[str, Any]) -> set[str]:
    return set(found)


def test_what_a_service_runs_is_kept_beside_it(home: LocalHome) -> None:
    services = Services(home, manager_name="launchd", runner=FakeSystem())
    services.install("workflow", "Gate", argv=["/e", "run"], source="camera:1", settle_s=0.3)
    found = services.record("workflow", "Gate")
    assert found is not None
    assert _record_shape(found) == {
        "id",
        "kind",
        "name",
        "source",
        "manager",
        "unit",
        "container",
        "argv",
        "flags",
        "at_boot",
        "started_at",
    }
    assert found["started_at"].endswith("Z") and found["container"] is None


@pytest.mark.parametrize("word", ["a\x00b", "a\nb", "a\rb", "\x1b[2J", "a\x7fb"])
def test_a_word_with_a_control_character_is_never_written_into_a_unit(word: str) -> None:
    """systemd's reader ends a line at a NUL as at a line break: what followed would be a directive of its own."""
    with pytest.raises(ValueError, match="no control characters"):
        systemd_word(word)
    with pytest.raises(ValueError, match="no control characters"):
        systemd_unit("Pictograph local", ["/e", "run", "--source", word])


def test_an_environment_line_is_quoted_as_systemd_unquotes_it() -> None:
    from pictograph.local._service import systemd_environment

    assert systemd_environment("A", "rtsp://u:p@h/x") == 'Environment="A=rtsp://u:p@h/x"'
    # a specifier doubled, a quote and a backslash escaped; `$` is plain in Environment= (no expansion there)
    assert systemd_environment("A", '50% "q" \\ $HOME') == 'Environment="A=50%% \\"q\\" \\\\ $HOME"'
    for bad in ("a\nb", "a\x00ExecStart=/bin/sh", "a\rb"):
        with pytest.raises(ValueError, match="no control characters"):
            systemd_environment("A", bad)


def test_a_cuda_services_source_is_in_its_units_environment_never_in_any_words(
    home: LocalHome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For a service, the CUDA engine's source travels in the unit's Environment= (the unit 0600), Docker
    passing it on by name - no process's words hold it; what the service is shown as hides its password, and its record
    keeps it whole."""
    from pictograph.local import _engine
    from pictograph.local._service import start_service
    from tests.unit.local.helpers import make_bundle

    monkeypatch.setattr(_engine, "docker_rootless", lambda _docker: False, raising=False)
    monkeypatch.setattr(_engine, "TEGRA_RELEASE", tmp_path / "missing")
    address = "rtsp://admin:s3cret@cam.local/live"
    make_bundle(home, name="street-cuda", accelerator="cuda")
    system = FakeSystem()
    services = Services(home, manager_name="systemd", runner=system)
    monkeypatch.setattr(_service, "SETTLE_S", 0.3)
    got = start_service(
        home,
        home.bundle("deployment", "street-cuda"),
        Path("/usr/bin/docker"),
        source=address,
        services=services,
    )
    sid = service_id(home, "deployment", "street-cuda")
    unit = (tmp_path / "systemd-user" / f"pictograph-local-{sid}.service").read_text()
    assert f'Environment="PICTOGRAPH_LOCAL_SOURCE={address}"' in unit
    exec_start = next(line for line in unit.splitlines() if line.startswith("ExecStart="))
    assert "s3cret" not in exec_start and " -e PICTOGRAPH_LOCAL_SOURCE " in exec_start
    assert "--user" in exec_start and "--read-only" in exec_start and "--network" not in exec_start
    # this device's folder - its license - given read-write at its own path, and named to the engine
    assert f" -e PICTOGRAPH_LOCAL_DEVICE_DIR={home.device_dir} " in exec_start
    assert f" --mount type=bind,src={home.device_dir},dst={home.device_dir} " in exec_start
    assert got["source"] == "rtsp://admin:***@cam.local/live" and "s3cret" not in json.dumps(got)
    described = services.describe("deployment", "street-cuda")
    assert described is not None and described["source"] == "rtsp://admin:***@cam.local/live"
    kept = services.record("deployment", "street-cuda")
    assert kept is not None and kept["source"] == address, (
        "the record beside the unit keeps it whole"
    )


def test_a_cuda_services_unit_reaches_its_camera_by_its_stable_name(
    home: LocalHome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A service runs for weeks across reboots, and Linux numbers /dev/video* afresh at each: its unit names the camera
    it was started on by its /dev/v4l/by-id name (mapped to /dev/video2, what `camera:2` opens in the container), never
    the number it had the day `start` ran."""
    from pictograph.local import _engine
    from pictograph.local._service import start_service
    from tests.unit.local.helpers import make_bundle

    dev = tmp_path / "dev"
    for n in (0, 1, 2):
        (dev / f"video{n}").parent.mkdir(parents=True, exist_ok=True)
        (dev / f"video{n}").write_text("")
    (dev / "v4l" / "by-id").mkdir(parents=True)
    link = dev / "v4l" / "by-id" / "usb-046d_HD_Pro_Webcam_C920_ABCDEF12-video-index0"
    link.symlink_to("../../video2")
    monkeypatch.setattr(_engine, "DEV", dev)
    monkeypatch.setattr(_engine, "docker_rootless", lambda _docker: False, raising=False)
    monkeypatch.setattr(_engine, "TEGRA_RELEASE", tmp_path / "missing")
    monkeypatch.setattr(_service, "SETTLE_S", 0.3)
    make_bundle(home, name="street-cuda", accelerator="cuda")
    services = Services(home, manager_name="systemd", runner=FakeSystem())
    start_service(
        home,
        home.bundle("deployment", "street-cuda"),
        Path("/usr/bin/docker"),
        source="camera:2",
        services=services,
    )
    sid = service_id(home, "deployment", "street-cuda")
    unit = (tmp_path / "systemd-user" / f"pictograph-local-{sid}.service").read_text()
    exec_start = next(line for line in unit.splitlines() if line.startswith("ExecStart="))
    assert f" --device {link}:{dev / 'video2'} " in exec_start
    assert f" --device {dev / 'video2'} " not in exec_start


def test_a_silicon_services_words_are_shown_with_its_sources_password_hidden(
    home: LocalHome, tmp_path: Path
) -> None:
    address = "rtsp://admin:s3cret@cam.local/live"
    services = Services(home, manager_name="launchd", runner=FakeSystem())
    got = services.install(
        "deployment",
        "Street",
        argv=["/e", "run", "--source", address],
        source=address,
        env={"EXTRA": "1"},
        settle_s=0.3,
    )
    # the source is never in the unit (its words or its environment: launchd shows a boot service's to every user,
    # M4): a file of this user's own, the unit naming its path alone
    assert got["argv"] == ["/e", "run"] and got["source"] == "rtsp://admin:***@cam.local/live"
    sid = service_id(home, "deployment", "Street")
    unit = services.unit_path(sid).read_bytes()
    assert b"s3cret" not in unit
    agent = plistlib.loads(unit)
    source_file = services.source_path(sid)
    assert agent["EnvironmentVariables"] == {"EXTRA": "1", SOURCE_FILE_ENV: str(source_file)}
    assert source_file.read_text() == address and stat.S_IMODE(source_file.stat().st_mode) == 0o600
    # handed by the environment (as engine_command hands a run its source), the same
    again = services.install(
        "deployment",
        "Street",
        argv=["/e", "run"],
        source=address,
        env={"PICTOGRAPH_LOCAL_SOURCE": address},
        settle_s=0.3,
    )
    assert again["argv"] == ["/e", "run"]
    assert b"s3cret" not in services.unit_path(sid).read_bytes()
    assert source_file.read_text() == address
    services.uninstall("deployment", "Street")
    assert not source_file.exists(), "a service's source file goes with it"
    assert "EnvironmentVariables" not in plistlib.loads(
        launchd_plist("l", ["/e"], error_path=tmp_path / "e", workdir=tmp_path)
    )


@pytest.mark.parametrize("manager", ["launchd", "systemd"])
def test_a_services_unit_record_and_error_file_are_this_users_alone(
    home: LocalHome, tmp_path: Path, manager: str
) -> None:
    system = FakeSystem()
    services = Services(home, manager_name=manager, runner=system)
    services.install(
        "deployment", "Street", argv=["/e", "run"], source="rtsp://u:p@cam/live", settle_s=0.3
    )
    sid = service_id(home, "deployment", "Street")
    for path in (services.unit_path(sid), services.record_path(sid), services.error_path(sid)):
        assert path.is_file() and stat.S_IMODE(path.stat().st_mode) == 0o600, path
    assert stat.S_IMODE(home.root.stat().st_mode) == 0o700


# ------------------------------------------------------------------------------------------- a service at boot (macOS)


def test_a_service_at_boot_is_a_daemon_roots_to_install_run_as_its_user(
    home: LocalHome, tmp_path: Path
) -> None:
    """A Mac's service at boot is a LaunchDaemon: written by this user, installed and loaded by root (`sudo -n`, the
    password asked once before), run AS this user with its home and names (no session gives them at boot), its source a
    file of the user's own - launchd shows every user of the device a daemon's environment, never that file."""
    address = "rtsp://admin:s3cret@cam.local/live"
    system = FakeSystem()
    services = Services(home, manager_name="launchd", runner=system)
    got = services.install(
        "deployment",
        "Street",
        argv=["/e", "run", "--headless"],
        source=address,
        env={"PICTOGRAPH_LOCAL_MODE": "connected", "PICTOGRAPH_LOCAL_SOURCE": address},
        settle_s=0.3,
        at_boot=True,
    )
    sid = service_id(home, "deployment", "Street")
    label = _service.launchd_label(sid)
    daemon = tmp_path / "LaunchDaemons" / f"{label}.plist"
    staged = services.staged_path(sid)
    assert system.privileged[0] == ["true"], "the password asked before anything changes"
    assert system.privileged[1:] == [
        ["/usr/bin/install", "-o", "root", "-g", "wheel", "-m", "0644", str(staged), str(daemon)],
        [_service.LAUNCHCTL, "bootstrap", "system", str(daemon)],
    ]
    written = staged.read_bytes()
    assert b"s3cret" not in written
    plist = plistlib.loads(written)
    user = getpass.getuser()
    assert plist["UserName"] == user and plist["ProgramArguments"] == ["/e", "run", "--headless"]
    assert plist["EnvironmentVariables"] == {
        "PICTOGRAPH_LOCAL_MODE": "connected",
        SOURCE_FILE_ENV: str(services.source_path(sid)),
        "HOME": str(Path.home()),
        "USER": user,
        "LOGNAME": user,
    }
    assert services.source_path(sid).read_text() == address
    assert got["at_boot"] is True and got["state"] == "running"
    assert ["launchctl", "print", f"system/{label}"] in system.calls, (
        "its state read in the system domain"
    )
    # stopped: root's steps again, and nothing of it left
    assert services.uninstall("deployment", "Street")
    assert system.privileged[-2:] == [
        [_service.LAUNCHCTL, "bootout", f"system/{label}"],
        ["/bin/rm", "-f", str(daemon)],
    ]
    assert not staged.exists() and not services.source_path(sid).exists()
    assert services.record("deployment", "Street") is None


def test_a_service_at_boot_with_no_terminal_to_ask_in_is_refused_before_anything_changes(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub, a script: no terminal to ask an administrator's password in. Starting one is refused in words; stopping
    one is refused with its daemon and its record left as they are - a record dropped while its daemon runs would be a
    service nothing could stop."""
    monkeypatch.setattr(_service.sys.stdin, "isatty", lambda: False, raising=False)
    asked: list[int] = []
    monkeypatch.setattr(_service, "_sudo_validate", lambda: asked.append(1) or 1)
    system = FakeSystem(administrator=False)
    services = Services(home, manager_name="launchd", runner=system)
    with pytest.raises(LocalConflictError, match="administrator's password") as refused:
        services.install(
            "deployment",
            "Street",
            argv=["/e", "run"],
            source="clip.mp4",
            at_boot=True,
            settle_s=0.3,
        )
    assert refused.value.code == "needs_administrator"
    assert services.record("deployment", "Street") is None and asked == []
    assert all(c[:2] == [_service.SUDO, "-n"] for c in system.calls), "nothing but the question"
    # one started from a terminal earlier: the hub cannot stop it, and leaves it whole
    system.administrator = True
    services.install(
        "deployment", "Street", argv=["/e", "run"], source="clip.mp4", at_boot=True, settle_s=0.3
    )
    system.administrator = False
    before = len(system.calls)
    with pytest.raises(LocalConflictError, match="administrator's password"):
        services.uninstall("deployment", "Street")
    assert services.record("deployment", "Street") is not None
    assert not any("bootout" in " ".join(c) for c in system.calls[before:])


def test_a_terminal_asks_the_password_once_when_none_was_given(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_service.sys.stdin, "isatty", lambda: True, raising=False)
    system = FakeSystem(administrator=False)

    def given() -> int:
        system.administrator = True  # the person typed it
        return 0

    monkeypatch.setattr(_service, "_sudo_validate", given)
    services = Services(home, manager_name="launchd", runner=system)
    got = services.install(
        "deployment", "Street", argv=["/e", "run"], source="clip.mp4", at_boot=True, settle_s=0.3
    )
    assert got["at_boot"] is True and got["state"] == "running"


def test_on_linux_a_service_starts_at_boot_already(home: LocalHome) -> None:
    """systemd's user unit with lingering on starts at boot with no one logged in: `--at-boot` there is the service as
    it is, nothing asked as root."""
    system = FakeSystem()
    services = Services(home, manager_name="systemd", runner=system)
    got = services.install(
        "deployment", "Street", argv=["/e", "run"], source="clip.mp4", at_boot=True, settle_s=0.3
    )
    assert got["at_boot"] is False and system.privileged == []


def test_a_camera_is_refused_at_boot_on_a_mac(home: LocalHome) -> None:
    from pictograph.local._errors import LocalInputError
    from pictograph.local._service import start_service
    from tests.unit.local.helpers import make_bundle

    make_bundle(home)
    services = Services(home, manager_name="launchd", runner=FakeSystem())
    for camera in ("camera", "camera:1"):
        with pytest.raises(LocalInputError, match="gives a camera to no one") as refused:
            start_service(
                home,
                home.bundle("deployment", "street"),
                Path("/e"),
                source=camera,
                services=services,
                at_boot=True,
            )
        assert refused.value.code == "camera_at_boot"
    assert services.records() == []


def test_a_silicon_services_unit_names_this_devices_folder(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A service of the silicon engine is told where this device's license is, in its unit's environment as a run's is
    in its own: one started before the device was enrolled takes the license at its next run or start."""
    from pictograph.local._service import start_service
    from tests.unit.local.helpers import make_bundle

    make_bundle(home, name="street")
    video = tmp_path / "street.mp4"
    video.write_bytes(b"not really a video")
    services = Services(home, manager_name="launchd", runner=FakeSystem())
    monkeypatch.setattr(_service, "SETTLE_S", 0.3)
    start_service(
        home,
        home.bundle("deployment", "street"),
        Path("/opt/engine"),
        source=str(video),
        services=services,
    )
    agent = plistlib.loads(
        services.unit_path(service_id(home, "deployment", "street")).read_bytes()
    )
    assert agent["EnvironmentVariables"]["PICTOGRAPH_LOCAL_DEVICE_DIR"] == str(home.device_dir)
