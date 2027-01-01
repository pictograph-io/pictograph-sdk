"""A local deployment or workflow kept running by the operating system (ROADMAP Program P: "a deployment that runs for
days runs the engine as an OS service - restarted on a crash, no CLI process holding it").

On a Mac it is a launchd agent (``~/Library/LaunchAgents``): started now and at each login, started again whenever it
ends. On Linux it is a systemd user unit (``~/.config/systemd/user``): started now and at boot once lingering is on,
started again whenever it ends. Either way the service runs the engine itself - the silicon engine, or Docker running the
CUDA engine's image - with a headless run's words and no Python in its path. Its runs write their logs where every run
does (``logs`` reads them), it applies the bundle's saved settings as they change (``update``), and its output is
nowhere but its log: stdout is dropped (a week of a second's stats line would fill a disk), errors go to a small file
(launchd) or the journal (systemd).

What the service runs is kept beside its unit, in ``services/<id>.json`` under the home, so ``list`` and ``get`` find
every service of the home without asking the system for all of its jobs.
"""

from __future__ import annotations

import datetime as _dt
import getpass
import hashlib
import os
import plistlib
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pictograph.local import _engine
from pictograph.local._bundle import check_settings, read_json, shown, write_json, write_private
from pictograph.local._errors import EngineError, LocalConflictError, LocalInputError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pictograph.local._bundle import Bundle
    from pictograph.local._store import LocalHome

    Runner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]

#: A launchd label's start; a systemd unit's and a CUDA service's container's is ``pictograph-local``.
LABEL_PREFIX = "io.pictograph.local"
UNIT_PREFIX = "pictograph-local"
#: The least time between two starts of an engine that keeps ending (launchd's ThrottleInterval, systemd's RestartSec).
RESTART_S = 5
#: How long stopping waits for the engine to end its run - its log closed - before it is killed.
STOP_GRACE_S = 15
#: How long a start waits to see the engine stay up before it says it started (an engine that cannot run its source
#: ends at once: the service is then removed, never left starting it again every few seconds).
SETTLE_S = 4.0
#: The most of a service's error file read back.
ERROR_TAIL = 4096
MANAGERS = ("launchd", "systemd")


def _run(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - launchctl / systemctl / loginctl / docker with words built here
        list(argv), capture_output=True, text=True, timeout=60, check=False
    )


def manager() -> str | None:
    """What keeps a service running here: ``launchd`` on a Mac, ``systemd`` on Linux with ``systemctl``, else None."""
    system = str(sys.platform)  # read at run time (a test sets it), never narrowed to this device's
    if system == "darwin":
        return "launchd"
    if system.startswith("linux") and shutil.which("systemctl"):
        return "systemd"
    return None


def service_id(home: LocalHome, kind: str, name: str) -> str:
    """The service's name for the system: ``<kind>-<slug>-<hash>`` - the slug its name's letters and digits, the hash
    of the home, kind and exact name (two names with one slug, or one name in two homes, never share a service)."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40].strip("-") or "bundle"
    digest = hashlib.sha256(f"{home.root}\0{kind}\0{name}".encode()).hexdigest()[:8]
    return f"{kind}-{slug}-{digest}"


def launchd_label(sid: str) -> str:
    return f"{LABEL_PREFIX}.{sid}"


def unit_name(sid: str) -> str:
    return f"{UNIT_PREFIX}-{sid}.service"


def container_name(sid: str) -> str:
    return f"{UNIT_PREFIX}-{sid}"


def launch_agents_dir() -> Path:
    return Path.home() / "Library" / "LaunchAgents"


#: Where a Mac's service that starts at boot is kept: launchd's system domain, run as its user with no one logged in
#: (`start --at-boot`). Root installs it, so an administrator's password is asked for those steps alone.
LAUNCH_DAEMONS_DIR = Path("/Library/LaunchDaemons")
SUDO = "/usr/bin/sudo"
LAUNCHCTL = "/bin/launchctl"
#: A service's source is a file of the user's own (0600), named in its unit: launchd shows every user of the device a
#: boot service's environment (`launchctl print system/<label>`), and an address can carry a camera's password.
SOURCE_FILE_ENV = "PICTOGRAPH_LOCAL_SOURCE_FILE"


def _sudo_validate() -> int:
    """An administrator's password asked once, in this terminal (``sudo -v``); its exit."""
    return subprocess.run([SUDO, "-v"], check=False, timeout=300).returncode  # noqa: S603 - sudo, fixed words


def is_root() -> bool:
    return os.geteuid() == 0


def systemd_user_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME", "").strip()
    return (Path(base) if base else Path.home() / ".config") / "systemd" / "user"


def launchd_plist(
    label: str,
    argv: Sequence[str],
    *,
    error_path: Path,
    workdir: Path,
    env: Mapping[str, str] | None = None,
    user: str | None = None,
) -> bytes:
    """The launchd agent (``user``: a boot service's daemon, run as that user): run at load and kept alive (started again ``RESTART_S`` after it ends), given
    ``STOP_GRACE_S`` to end its run when stopped, with an app's priority (``Interactive``: never throttled as a
    background job - it runs a camera's frames), stdout dropped and errors kept in ``error_path``; ``env`` in its
    environment (the plist is readable by this user alone)."""
    agent: dict[str, Any] = {
        "Label": label,
        "ProgramArguments": list(argv),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": RESTART_S,
        "ExitTimeOut": STOP_GRACE_S,
        "ProcessType": "Interactive",
        "WorkingDirectory": str(workdir),
        "StandardOutPath": "/dev/null",
        "StandardErrorPath": str(error_path),
    }
    if user:
        agent["UserName"] = user
    if env:
        agent["EnvironmentVariables"] = dict(env)
    return plistlib.dumps(agent)


def systemd_word(word: str) -> str:
    """One word of a unit's command line as systemd reads it: ``%`` and ``$`` doubled (systemd expands both there),
    and quoted when it holds a space, a quote, a backslash or a ``;``."""
    if re.search(r"[\x00-\x1f\x7f]", word):
        # a NUL or a line break ends a unit's line (systemd's reader), and what followed would be a directive of its own
        raise ValueError(f"A service runs with no control characters in its words: {word!r}.")
    w = word.replace("%", "%%").replace("$", "$$")
    if w and not re.search(r"[\s\"'\\;]", w):
        return w
    return '"' + w.replace("\\", "\\\\").replace('"', '\\"') + '"'


def systemd_environment(name: str, value: str) -> str:
    """One ``Environment=`` line, as systemd unquotes it: the assignment double-quoted, a ``\\`` and a ``"`` in it
    escaped and ``%`` doubled (systemd expands its specifiers there; ``$`` is plain there). A control character is
    refused: it would end the unit's line, and what followed would be a directive of its own."""
    word = f"{name}={value}"
    if re.search(r"[\x00-\x1f\x7f]", word):
        raise ValueError(f"A service runs with no control characters in its environment: {name}.")
    escaped = word.replace("%", "%%").replace("\\", "\\\\").replace('"', '\\"')
    return f'Environment="{escaped}"'


def systemd_unit(
    description: str,
    argv: Sequence[str],
    *,
    docker: str | None = None,
    container: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """The systemd user unit: started again ``RESTART_S`` after it ends, however often (no start limit: it runs for
    weeks), given ``STOP_GRACE_S`` to end its run, stdout dropped and errors in the journal; ``env`` in its environment
    (a CUDA run's source, which Docker passes on by name: the unit is readable by this user alone, where a process's
    words are every user's). A CUDA service's container is named, cleared before it starts (one a crash left) and
    stopped by that name."""
    line = " ".join(systemd_word(w) for w in argv)
    lines = [
        "[Unit]",
        f"Description={description.replace('%', '%%')}",
        "After=network-online.target",
        "StartLimitIntervalSec=0",
        "",
        "[Service]",
        "Type=simple",
    ]
    lines += [systemd_environment(name, value) for name, value in (env or {}).items()]
    if docker and container:
        lines.append(f"ExecStartPre=-{systemd_word(docker)} rm -f {container}")
    lines.append(f"ExecStart={line}")
    if docker and container:
        # "-": a container that already ended (its run ended by itself) is no failure - otherwise the unit is marked
        # failed at every restart, as a real L4's journal showed (2026-11-30)
        lines.append(f"ExecStop=-{systemd_word(docker)} stop -t {STOP_GRACE_S} {container}")
    lines += [
        "Restart=always",
        f"RestartSec={RESTART_S}",
        f"TimeoutStopSec={STOP_GRACE_S + 5}",
        "StandardOutput=null",
        "StandardError=journal",
        "",
        "[Install]",
        "WantedBy=default.target",
        "",
    ]
    return "\n".join(lines)


@dataclass
class ServiceStatus:
    """A service as the system has it: ``running`` (``pid``), ``restarting`` (installed, between two starts: its engine
    ended - ``last_exit`` - and is started again), or ``absent`` (the system does not have it)."""

    state: str
    pid: int | None = None
    starts: int | None = None
    last_exit: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "pid": self.pid,
            "starts": self.starts,
            "last_exit": self.last_exit,
        }


def _int(text: str | None) -> int | None:
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def shown_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """A service's record as it is shown (the CLI, the hub's rows): its source and its words with an address's password
    hidden. The record kept beside its unit keeps them whole."""
    out = dict(record)
    if isinstance(out.get("source"), str):
        out["source"] = shown(out["source"])
    if isinstance(out.get("argv"), list):
        out["argv"] = [shown(w) if isinstance(w, str) else w for w in out["argv"]]
    return out


def parse_launchctl_print(text: str) -> ServiceStatus:
    """``launchctl print gui/<uid>/<label>``'s answer read (its top-level ``key = value`` lines)."""
    found: dict[str, str] = {}
    for raw in text.splitlines():
        if raw.startswith("\t") and not raw.startswith("\t\t") and " = " in raw:
            key, _, value = raw.strip().partition(" = ")
            found.setdefault(key, value.strip())
    pid = _int(found.get("pid"))
    state = "running" if found.get("state") == "running" and pid else "restarting"
    return ServiceStatus(
        state, pid=pid, starts=_int(found.get("runs")), last_exit=_int(found.get("last exit code"))
    )


def parse_systemctl_show(text: str) -> ServiceStatus:
    """``systemctl --user show <unit> -p ...``'s answer read."""
    found = dict(line.partition("=")[::2] for line in text.splitlines() if "=" in line)
    if found.get("LoadState") == "not-found":
        return ServiceStatus("absent")
    pid = _int(found.get("MainPID")) or None
    running = found.get("ActiveState") == "active" and found.get("SubState") == "running" and pid
    restarts = _int(found.get("NRestarts"))
    return ServiceStatus(
        "running" if running else "restarting",
        pid=pid if running else None,
        starts=(restarts + 1) if restarts is not None else None,
        last_exit=_int(found.get("ExecMainStatus")),
    )


class Services:
    """The home's services, kept by this device's ``manager`` (``runner`` runs launchctl / systemctl: a test's own)."""

    def __init__(
        self, home: LocalHome, *, manager_name: str | None = None, runner: Runner | None = None
    ) -> None:
        self.home = home
        self.manager = manager_name if manager_name is not None else manager()
        self.run = runner or _run

    # ------------------------------------------------------------------ where things are

    @property
    def dir(self) -> Path:
        return self.home.root / "services"

    def record_path(self, sid: str) -> Path:
        return self.dir / f"{sid}.json"

    def error_path(self, sid: str) -> Path:
        return self.dir / f"{sid}.err"

    def unit_path(self, sid: str, *, at_boot: bool = False) -> Path:
        if self.manager == "launchd":
            return (
                LAUNCH_DAEMONS_DIR if at_boot else launch_agents_dir()
            ) / f"{launchd_label(sid)}.plist"
        return systemd_user_dir() / unit_name(sid)

    def source_path(self, sid: str) -> Path:
        return self.dir / f"{sid}.source"

    def staged_path(self, sid: str) -> Path:
        """A boot service's daemon as this user writes it, before root installs it."""
        return self.dir / f"{sid}.plist"

    def at_boot(self, sid: str) -> bool:
        found = read_json(self.record_path(sid))
        return bool(isinstance(found, dict) and found.get("at_boot"))

    def _domain(self, at_boot: bool = False) -> str:
        return "system" if at_boot else f"gui/{os.getuid()}"

    def _privileged(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        """``argv`` as root: by ``sudo -n`` (the password asked before, by :meth:`_authorize`), or as it is for root."""
        return self.run(list(argv) if is_root() else [SUDO, "-n", *argv])

    def _authorize(self, words: str) -> None:
        """An administrator's password, asked once in this terminal, before any step of a boot service's that needs
        root - or refused in ``words`` before anything changes (a hub, a script: no terminal to ask it in)."""
        if is_root() or self.run([SUDO, "-n", "true"]).returncode == 0:
            return
        if not sys.stdin.isatty() or _sudo_validate() != 0:
            raise LocalConflictError(
                f"{words} needs an administrator's password: run the command in a terminal (`pictograph local` asks once).",
                code="needs_administrator",
            )

    # ------------------------------------------------------------------ reading

    def record(self, kind: str, name: str) -> dict[str, Any] | None:
        """What the service of ``kind``/``name`` runs, as ``start`` kept it; None when it has none."""
        found = read_json(self.record_path(service_id(self.home, kind, name)))
        return found if isinstance(found, dict) else None

    def records(self) -> list[dict[str, Any]]:
        if not self.dir.is_dir():
            return []
        out = []
        for path in sorted(self.dir.glob("*.json")):
            found = read_json(path)
            if isinstance(found, dict) and found.get("id"):
                out.append(found)
        return out

    def status(self, sid: str) -> ServiceStatus:
        if self.manager == "launchd":
            done = self.run(
                ["launchctl", "print", f"{self._domain(self.at_boot(sid))}/{launchd_label(sid)}"]
            )
            if done.returncode != 0 or "Could not find service" in (done.stdout + done.stderr):
                return ServiceStatus("absent")
            return parse_launchctl_print(done.stdout)
        if self.manager == "systemd":
            props = "LoadState,ActiveState,SubState,MainPID,NRestarts,ExecMainStatus"
            done = self.run(["systemctl", "--user", "show", unit_name(sid), "-p", props])
            return (
                parse_systemctl_show(done.stdout)
                if done.returncode == 0
                else ServiceStatus("absent")
            )
        return ServiceStatus("absent")

    def errors(self, sid: str) -> str:
        """The last of what the service's engine said on stderr (launchd's file; systemd's journal)."""
        if self.manager == "systemd":
            done = self.run(
                [
                    "journalctl",
                    "--user",
                    "-u",
                    unit_name(sid),
                    "-n",
                    "20",
                    "--no-pager",
                    "-o",
                    "cat",
                ]
            )
            return done.stdout[-ERROR_TAIL:].strip()
        try:
            with self.error_path(sid).open("rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - ERROR_TAIL))
                return f.read().decode("utf-8", "replace").strip()
        except OSError:
            return ""

    def describe(self, kind: str, name: str) -> dict[str, Any] | None:
        """The service of ``kind``/``name``: what it runs (its source's password hidden: :func:`shown_record`) and how it
        is now; None when it has none."""
        found = self.record(kind, name)
        if found is None:
            return None
        return {**shown_record(found), **self.status(str(found["id"])).as_dict()}

    def running(self, kind: str, name: str) -> bool:
        """Whether its service runs now (or is being started again)."""
        found = self.describe(kind, name)
        return found is not None and found.get("state") in ("running", "restarting")

    # ------------------------------------------------------------------ changing

    def _need_manager(self) -> str:
        if self.manager not in MANAGERS:
            raise LocalConflictError(
                "This device has no service manager Pictograph local can use (launchd on a Mac, systemd on Linux).",
                code="no_service_manager",
                fix="Run in the foreground: pictograph local deployments run NAME --headless.",
            )
        return str(self.manager)

    def install(
        self,
        kind: str,
        name: str,
        *,
        argv: Sequence[str],
        source: str,
        env: Mapping[str, str] | None = None,
        docker: str | None = None,
        settle_s: float = SETTLE_S,
        flags: Mapping[str, Any] | None = None,
        at_boot: bool = False,
    ) -> dict[str, Any]:
        """``argv`` (the engine's, or Docker's running the CUDA engine) kept running as the service of ``kind``/
        ``name`` - one there already is replaced - with ``env`` in its environment (written into its unit, never its
        words), then watched ``settle_s``: an engine that ends at once (a source it cannot open, a bundle it cannot run)
        is said with what it said, and the service removed. What it answers shows its source's password hidden.
        ``flags``: the run's own settings it was started with (kept in its record: what it is started again with).
        ``at_boot``: on a Mac, launchd's system domain - started at boot with no one logged in, run as this user, kept
        alive after a log out; root installs it (an administrator's password, asked once in this terminal). On Linux
        every service starts at boot already (lingering)."""
        mgr = self._need_manager()
        at_boot = at_boot and mgr == "launchd"
        sid = service_id(self.home, kind, name)
        if at_boot:
            self._authorize(f"A service at boot ({name})")
        if self.record(kind, name) is not None:
            self.uninstall(kind, name)
        self.home.make(self.dir)
        error_path = self.error_path(sid)
        write_private(error_path, b"")
        unit = self.unit_path(sid, at_boot=at_boot)
        if not at_boot:
            unit.parent.mkdir(parents=True, exist_ok=True)
        container = container_name(sid) if docker else None
        env = dict(env or {})
        if mgr == "launchd":
            # the source in a file of this user's own, never the unit's words or environment (M4)
            argv, in_words = _engine._taken(argv, "--source")
            named = env.pop(_engine.SOURCE_ENV, None) or in_words
            if named:
                write_private(self.source_path(sid), named.encode("utf-8"))
                env[SOURCE_FILE_ENV] = str(self.source_path(sid))
            user = None
            if at_boot:
                # no one logged in: no session gives the engine its user's home and names
                user = getpass.getuser()
                env.update({"HOME": str(Path.home()), "USER": user, "LOGNAME": user})
            plist = launchd_plist(
                launchd_label(sid),
                argv,
                error_path=error_path,
                workdir=self.home.root,
                env=env,
                user=user,
            )
            write_private(self.staged_path(sid) if at_boot else unit, plist)
        else:
            description = f'Pictograph local {kind} "{name}"'
            write_private(
                unit,
                systemd_unit(description, argv, docker=docker, container=container, env=env).encode(
                    "utf-8"
                ),
            )
        record = {
            "id": sid,
            "kind": kind,
            "name": name,
            "source": source,
            "manager": mgr,
            "unit": str(unit),
            "container": container,
            "argv": list(argv),
            "flags": {k: v for k, v in (flags or {}).items() if v is not None},
            "at_boot": at_boot,
            "started_at": _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        write_json(self.record_path(sid), record)
        loaded = self._load(sid, unit, at_boot=at_boot)
        if loaded is not None:
            self._remove(sid, unit, container, docker, at_boot=at_boot)
            raise EngineError(f"The service of {name} could not be started: {shown(loaded)}")
        deadline = time.monotonic() + settle_s
        status = self.status(sid)
        while time.monotonic() < deadline:
            time.sleep(0.25)
            status = self.status(sid)
            if status.state != "running" or (status.starts or 1) > 1:
                break
        if status.state != "running" or (status.starts or 1) > 1:
            said = shown(self.errors(sid))
            self._remove(sid, unit, container, docker, at_boot=at_boot)
            raise EngineError(
                f"{name} ended as the service started (exit {status.last_exit}): "
                + (said.splitlines()[-1] if said else "it said nothing"),
                details={"status": status.as_dict(), "errors": said},
            )
        return {**shown_record(record), **status.as_dict()}

    def _load(self, sid: str, unit: Path, *, at_boot: bool = False) -> str | None:
        """The unit loaded and started; what the system said when it would not, else None."""
        if self.manager == "launchd" and at_boot:
            # root's: the daemon installed owned by root and writable by root alone (launchd refuses one any other
            # user could change), then loaded into the system domain
            for argv in (
                [
                    "/usr/bin/install",
                    "-o",
                    "root",
                    "-g",
                    "wheel",
                    "-m",
                    "0644",
                    str(self.staged_path(sid)),
                    str(unit),
                ],
                [LAUNCHCTL, "bootstrap", "system", str(unit)],
            ):
                done = self._privileged(argv)
                if done.returncode != 0:
                    return (
                        done.stderr or done.stdout
                    ).strip() or f"{Path(argv[0]).name} refused it"
            return None
        if self.manager == "launchd":
            done = self.run(["launchctl", "bootstrap", self._domain(), str(unit)])
            return (
                None
                if done.returncode == 0
                else (done.stderr or done.stdout).strip() or "launchctl refused it"
            )
        for argv in (
            ["systemctl", "--user", "daemon-reload"],
            ["systemctl", "--user", "enable", "--now", unit_name(sid)],
        ):
            done = self.run(argv)
            if done.returncode != 0:
                return (done.stderr or done.stdout).strip() or "systemctl refused it"
        return None

    def linger(self) -> bool | None:
        """systemd only: lingering on for this user (a user unit then starts at boot, before anyone logs in); False
        when it could not be turned on, None elsewhere."""
        if self.manager != "systemd":
            return None
        user = os.environ.get("USER") or ""
        shown = self.run(["loginctl", "show-user", user, "-p", "Linger"])
        if "Linger=yes" in shown.stdout:
            return True
        return self.run(["loginctl", "enable-linger", user]).returncode == 0

    def uninstall(self, kind: str, name: str) -> bool:
        """The service of ``kind``/``name`` stopped (its engine given ``STOP_GRACE_S`` to end its run) and removed;
        False when it had none."""
        found = self.record(kind, name)
        if found is None:
            return False
        sid = str(found["id"])
        self._need_manager()
        at_boot = bool(found.get("at_boot")) and self.manager == "launchd"
        if at_boot:
            # refused in words before anything changes: a record dropped with its daemon still running would be a
            # service nothing could stop
            self._authorize(f"Stopping {name}'s service at boot")
        container = found.get("container")
        docker = str(found["argv"][0]) if container and found.get("argv") else None
        self._remove(
            sid,
            self.unit_path(sid, at_boot=at_boot),
            container if isinstance(container, str) else None,
            docker,
            at_boot=at_boot,
        )
        return True

    def _remove(
        self,
        sid: str,
        unit: Path,
        container: str | None,
        docker: str | None,
        *,
        at_boot: bool = False,
    ) -> None:
        if self.manager == "launchd":
            if at_boot:
                self._privileged([LAUNCHCTL, "bootout", f"system/{launchd_label(sid)}"])
            else:
                self.run(["launchctl", "bootout", f"{self._domain()}/{launchd_label(sid)}"])
            # bootout returns while the engine still ends its run (its log sealed, up to ExitTimeOut): a start or a
            # delete right after must find the job gone, never still exiting (launchctl print found it, live)
            deadline = time.monotonic() + STOP_GRACE_S + 5
            while self.status(sid).state != "absent" and time.monotonic() < deadline:
                time.sleep(0.2)
        elif self.manager == "systemd":
            self.run(["systemctl", "--user", "disable", "--now", unit_name(sid)])
        if at_boot:
            self._privileged(["/bin/rm", "-f", str(unit)])
            self.staged_path(sid).unlink(missing_ok=True)
        else:
            unit.unlink(missing_ok=True)
        self.source_path(sid).unlink(missing_ok=True)
        if self.manager == "systemd":
            self.run(["systemctl", "--user", "daemon-reload"])
        if container and docker:
            self.run([docker, "rm", "-f", container])
        self.record_path(sid).unlink(missing_ok=True)
        self.error_path(sid).unlink(missing_ok=True)


def image_of(record: Mapping[str, Any]) -> str | None:
    """The engine image a Linux + CUDA service was started with: its unit's Docker words name it right before the
    engine's own ``run``. None for a Mac's service, which runs the engine at its path (an upgrade replaces it there, and
    the service takes it as it next starts)."""
    if not record.get("container"):
        return None
    argv = [w for w in record.get("argv") or [] if isinstance(w, str)]
    runs = [i for i, w in enumerate(argv) if w == "run"]
    return argv[runs[1] - 1] if len(runs) >= 2 else None


def service_watchdog(bundle: Bundle) -> int | None:
    """The ``--watchdog`` a service's engine is started with: :data:`_engine.SERVICE_WATCHDOG_S` (a service that runs
    for weeks never sits on a camera that hangs without dropping), unless the bundle's settings name their own
    ``health.no_frames_exit_s`` (0: off) - the engine reads that from its settings."""
    health = bundle.settings().get("health")
    if isinstance(health, dict) and health.get("no_frames_exit_s") is not None:
        return None
    return _engine.SERVICE_WATCHDOG_S


def start_service(
    home: LocalHome,
    bundle: Bundle,
    engine: Path,
    *,
    source: str,
    confidence: float | None = None,
    max_rate: float | None = None,
    camera_format: str | None = None,
    services: Services | None = None,
    at_boot: bool = False,
    gpu: str | None = None,
) -> dict[str, Any]:
    """``bundle`` kept running as a service of this device with ``engine`` (Docker, for a CUDA bundle): a headless
    run's words with no stdin watched (the service manager holds it), its log where every run's is, its saved settings
    read as it starts and applied while it runs. A run of it going now is refused (two engines would share its camera
    and its log), unless that run is its service's own: starting a service again replaces it. The CLI's ``start`` and
    the hub's ``POST .../service`` both come here, so each setting is checked here, as a saved one is: a unit's words
    are written from them. ``at_boot``: started at boot with no one logged in (:meth:`Services.install`); on a Mac it
    takes no camera, which macOS gives no one then. ``gpu``: the NVIDIA GPU a Linux + CUDA service is pinned to
    (:func:`pictograph.local._engine.check_gpu`), kept in its record so a restart or an upgrade keeps it."""
    given = {"source": source, "confidence": confidence, "max_rate": max_rate}
    given["camera_format"] = camera_format
    checked = check_settings({k: v for k, v in given.items() if v is not None})
    source = str(checked["source"])
    confidence, max_rate = checked.get("confidence"), checked.get("max_rate")
    camera_format = checked.get("camera_format")
    gpu = _engine.check_gpu(gpu, accelerator=bundle.accelerator)
    services = services or Services(home)
    if (
        at_boot
        and services.manager == "launchd"
        and (source == "camera" or source.startswith("camera:"))
    ):
        raise LocalInputError(
            "A service at boot runs with no one logged in, and macOS gives a camera to no one then: use an rtsp:// "
            "stream or a video file, or start without --at-boot (the service then starts at each login).",
            code="camera_at_boot",
        )
    if services.record(bundle.kind, bundle.name) is None and home.live_run(
        bundle.kind, bundle.name
    ):
        raise LocalConflictError(
            f"{bundle.name} is running now (the local UI or `run`): end that run, then start the service.",
            code="running",
        )
    logs = home.make(home.logs_dir(bundle.kind, bundle.name))
    args = _engine.run_args(
        bundle.dir,
        source=source,
        headless=True,
        confidence=confidence,
        max_rate=max_rate,
        log_dir=logs,
        camera_format=camera_format,
        exit_on_stdin_close=False,
        watchdog=service_watchdog(bundle),
    )
    sid = service_id(home, bundle.kind, bundle.name)
    container = container_name(sid) if bundle.accelerator == "cuda" else None
    command = _engine.engine_command(
        engine,
        args,
        accelerator=bundle.accelerator,
        bundle_dir=bundle.dir,
        log_dir=logs,
        source=source,
        offline=home.offline,
        container=container,
        gpu=gpu,
        # this device's folder, named in its unit as its source's file is: its engine reads its license there (one
        # enrolled after it started takes it at its next run or settings change, or its next start)
        device_dir=home.device_dir,
    )
    return services.install(
        bundle.kind,
        bundle.name,
        argv=command.argv,
        env=command.env,
        source=source,
        docker=str(command.program) if container else None,
        flags={
            "confidence": confidence,
            "max_rate": max_rate,
            "camera_format": camera_format,
            **({"gpu": gpu} if gpu is not None else {}),
        },
        at_boot=at_boot,
    )


#: A service's own flags, as its record keeps them and its words name them (a record from before `flags` was kept).
_FLAG_WORDS = {
    "confidence": "--confidence",
    "max_rate": "--max-rate",
    "camera_format": "--camera-format",
}


def record_flags(record: Mapping[str, Any]) -> dict[str, Any]:
    """The run's own settings a service was started with: its record's ``flags``, else read back from its words."""
    kept = record.get("flags")
    if isinstance(kept, dict):
        saved = {k: kept[k] for k in _FLAG_WORDS if kept.get(k) is not None}
        # the GPU it is pinned to: a container's word, never the engine's (no record before `flags` had one)
        if isinstance(kept.get("gpu"), str):
            saved["gpu"] = kept["gpu"]
        return saved
    argv = [w for w in record.get("argv") or [] if isinstance(w, str)]
    out: dict[str, Any] = {}
    for key, flag in _FLAG_WORDS.items():
        if flag in argv and argv.index(flag) + 1 < len(argv):
            value = argv[argv.index(flag) + 1]
            if key == "camera_format":
                out[key] = value
            else:
                try:
                    out[key] = float(value)
                except ValueError:
                    continue
    return out


def restart_plan(
    home: LocalHome, kind: str, name: str, *, services: Services | None = None
) -> Callable[[], dict[str, Any]] | None:
    """How the service of ``kind``/``name`` is started again on what its bundle runs now (a pull's, an import's or a
    rollback's new version) - its source and flags as its record kept them, its words made again - or None when it has
    no service. Taken BEFORE a switch: a start that fails removes the service, and the plan still starts it again on
    the version before."""
    services = services or Services(home)
    record = services.record(kind, name)
    if record is None:
        return None
    source = str(record.get("source") or "")
    flags = record_flags(record)

    def restart() -> dict[str, Any]:
        bundle = home.bundle(kind, name)
        return start_service(
            home,
            bundle,
            _engine.engine_for(bundle.accelerator),
            source=source,
            services=services,
            at_boot=bool(record.get("at_boot")),
            **flags,
        )

    return restart


def restart_services(home: LocalHome, *, services: Services | None = None) -> list[dict[str, Any]]:
    """Every service of the home started again on its record's source and flags - the device's mode switched, so each
    engine learns it as it starts (its unit carries it). Each one's ``{kind, name, state: restarted | failed, error}``:
    one that will not start is said, never hidden."""
    from pictograph.exceptions import PictographError

    services = services or Services(home)
    out: list[dict[str, Any]] = []
    for record in services.records():
        kind, name = str(record.get("kind") or ""), str(record.get("name") or "")
        plan = restart_plan(home, kind, name, services=services)
        if plan is None:
            continue
        try:
            plan()
            out.append({"kind": kind, "name": name, "state": "restarted", "error": None})
        except PictographError as e:
            out.append({"kind": kind, "name": name, "state": "failed", "error": shown(e.message)})
    return out


__all__ = [
    "LABEL_PREFIX",
    "RESTART_S",
    "STOP_GRACE_S",
    "ServiceStatus",
    "Services",
    "image_of",
    "launchd_plist",
    "manager",
    "parse_launchctl_print",
    "parse_systemctl_show",
    "record_flags",
    "restart_plan",
    "restart_services",
    "service_id",
    "service_watchdog",
    "shown_record",
    "start_service",
    "systemd_environment",
    "systemd_unit",
    "systemd_word",
]
