"""Pictograph local's engine: finding it, asking it what it is, and running it (pictograph-local's README, "The
engine").

Where it is: ``PICTOGRAPH_LOCAL_ENGINE`` (the path of ``pictograph-local-engine``), else the engine a companion
package installs (ROADMAP Program P, P7: the macOS engine as a platform wheel - :func:`companion_engine`, nothing
until it ships), else :class:`EngineNotFoundError`.

How it runs: one process per running bundle, its stdin a pipe the CLI holds open (``--exit-on-stdin-close``: the
engine ends when the CLI does, however it ends), in its own process group (Ctrl-C reaches the CLI, which ends the
engine by closing that pipe, so the run's log and summary are written whole). Its server's token goes in its
environment (``PICTOGRAPH_LOCAL_TOKEN``), never its arguments: every process of the machine can read arguments.
It says what it does as one JSON object a line on stdout: ``ready``, ``run``, ``run_stats``, ``frame``, ``error``.

A CUDA bundle's engine is the CUDA engine's image (pictograph-local's README, "The CUDA engine": PRT on DeepStream
behind the same words, lines and socket), run by Docker on the machine's NVIDIA GPU: :func:`engine_command` turns the
engine's own words into ``docker run`` ones (:func:`cuda_words`) - the bundle, the run's log folder and the home folder
mounted at their own paths, PRT's plan cache a named volume, every camera given, the token passed by name alone.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import queue
import re
import shutil
import subprocess
import threading
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pictograph.local._errors import EngineError, EngineNotFoundError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

ENGINE_ENV = "PICTOGRAPH_LOCAL_ENGINE"
TOKEN_ENV = "PICTOGRAPH_LOCAL_TOKEN"  # noqa: S105 - the variable's name, not a token
ENGINE_NAME = "pictograph-local-engine"

#: The CUDA engine's image (pictograph-local/cuda/Dockerfile); which one is published, and where, is ROADMAP Program
#: P's open decision 1 - until then the image built on this machine under this name.
CUDA_IMAGE_ENV = "PICTOGRAPH_LOCAL_CUDA_IMAGE"
CUDA_IMAGE_DEFAULT = "pictograph-local-cuda:local"
#: Docker's path (``PICTOGRAPH_LOCAL_DOCKER``), else ``docker`` on the PATH.
DOCKER_ENV = "PICTOGRAPH_LOCAL_DOCKER"
#: PRT's TensorRT plans, built once on the machine's GPU and kept across runs and image updates.
PLAN_VOLUME = "pictograph-local-plans"
PLAN_CACHE = "/var/cache/pictograph-prt"

#: How long ``version`` / ``cameras`` may take.
QUERY_TIMEOUT_S = 30.0
#: How long an engine has to end after its stdin closes (it seals its log and writes its run's summary), then after
#: SIGTERM, before it is killed.
END_GRACE_S = 15.0


#: The companion package's module: the macOS engine as a platform wheel (``pictograph-local-engine``, built by
#: pictograph-local/wheel/build_apple_wheel.py), whose ``engine_path()`` names the binary.
COMPANION_MODULE = "pictograph_local_engine"


def companion_engine() -> Path | None:
    """The engine the companion package installs (``pip install 'pictograph[local]'`` on a Mac; ROADMAP Program P,
    P7); None when it is not installed or names no program."""
    try:
        module = importlib.import_module(COMPANION_MODULE)
    except ImportError:
        return None
    named = getattr(module, "engine_path", None)
    if not callable(named):
        return None
    path = Path(named())
    return path if path.is_file() and os.access(path, os.X_OK) else None


def find_engine() -> Path:
    """The engine's path: ``PICTOGRAPH_LOCAL_ENGINE``, else the companion package's; :class:`EngineNotFoundError` when
    neither names one."""
    named = os.environ.get(ENGINE_ENV, "").strip()
    if named:
        path = Path(named).expanduser()
        if not path.is_file():
            raise EngineNotFoundError(
                f"{ENGINE_ENV} names {path}, which is not a file.",
                fix=f"Point {ENGINE_ENV} at {ENGINE_NAME}.",
            )
        if not os.access(path, os.X_OK):
            raise EngineNotFoundError(
                f"{ENGINE_ENV} names {path}, which cannot be run.", fix=f"chmod +x {path}"
            )
        return path
    found = companion_engine()
    if found is not None:
        return found
    raise EngineNotFoundError(
        "Pictograph local's engine is not installed.",
        fix=f"Set {ENGINE_ENV} to the path of {ENGINE_NAME}.",
    )


def find_docker() -> Path:
    """Docker's path, for a CUDA bundle's engine; :class:`EngineNotFoundError` when it is not here."""
    named = os.environ.get(DOCKER_ENV, "").strip() or shutil.which("docker")
    if not named or not Path(named).expanduser().is_file():
        raise EngineNotFoundError(
            "A CUDA bundle runs in Docker, which is not installed here.",
            fix="Install Docker and the NVIDIA Container Toolkit.",
        )
    return Path(named).expanduser()


#: Where NVIDIA's Linux for Tegra names its release: a Jetson (JetPack). Read by :func:`jetson_release`.
TEGRA_RELEASE = Path("/etc/nv_tegra_release")
#: The Argus camera daemon's socket on a Jetson: a CSI camera (``nvarguscamerasrc``) reaches the ISP through it.
ARGUS_SOCKET = Path("/tmp/argus_socket")  # noqa: S108 - the system's own path on a Jetson, never written here


def jetson_release() -> str | None:
    """This machine's L4T release when it is a Jetson (``R36.4.0``), else None. A Jetson's GPU is part of the chip:
    no ``nvidia-smi`` on older JetPack, Docker reaches it with ``--runtime nvidia``."""
    try:
        first = TEGRA_RELEASE.read_text(errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return None
    found = re.search(r"R(\d+)\s*\(release\),\s*REVISION:\s*([\d.]+)", first)
    return (
        f"R{found.group(1)}.{found.group(2)}" if found else (first.strip("# ").strip() or "unknown")
    )


def cuda_image() -> str:
    """The CUDA engine's image: ``PICTOGRAPH_LOCAL_CUDA_IMAGE``, else :data:`CUDA_IMAGE_DEFAULT`."""
    return os.environ.get(CUDA_IMAGE_ENV, "").strip() or CUDA_IMAGE_DEFAULT


def cuda_words(
    args: Sequence[str],
    *,
    bundle_dir: Path,
    log_dir: Path | None = None,
    source: str | None = None,
    image: str | None = None,
    offline: bool = False,
    container: str | None = None,
) -> list[str]:
    """``docker run`` words for the CUDA engine running ``args`` (the engine's own ``run`` words, unchanged): on the
    GPU (``--gpus all``), on this machine's network (its server on 127.0.0.1, as the Apple engine's), its stdin held
    (``-i``: ``--exit-on-stdin-close``), the token by name alone (its value from this process's environment, never an
    argument), the bundle read-only and the log folder at their own paths, the home folder read-only (a file a page
    names is opened where it is; one outside it, named at the start, is mounted too), PRT's plans in a named volume,
    and every V4L2 camera. ``container``: a service's run - its container named (the service stops and clears it by
    that name) and given no stdin (nothing holds it: the service manager does)."""
    home = Path.home()
    mounts: list[str] = [
        f"{home}:{home}:ro",
        f"{bundle_dir}:{bundle_dir}:ro",
        f"{PLAN_VOLUME}:{PLAN_CACHE}",
    ]
    if log_dir is not None:
        mounts.append(f"{log_dir}:{log_dir}")
    named = Path(source).expanduser() if source else None
    if named is not None and named.is_file():
        where = named.resolve().parent
        if home not in where.parents and where != home:
            mounts.append(f"{where}:{where}:ro")
    # a Jetson's GPU is part of its chip: the NVIDIA runtime mounts its devices (``--gpus all`` names a discrete one)
    gpu = ["--runtime", "nvidia"] if jetson_release() else ["--gpus", "all"]
    words = ["run", "--rm", "-i", *gpu, "--network", "host", "-e", TOKEN_ENV]
    if container:
        words[2:3] = ["--name", container]
    if offline:
        # offline, Docker never fetches the engine's image: one not on this machine is said, never pulled
        words[1:1] = ["--pull", "never"]
    for mount in mounts:
        words += ["-v", mount]
    for device in sorted(Path("/dev").glob("video[0-9]*")):
        words += ["--device", str(device)]
    if jetson_release() and ARGUS_SOCKET.exists():
        # a CSI camera: nvarguscamerasrc in the container reaches the Argus daemon on the host
        words += ["-v", f"{ARGUS_SOCKET}:{ARGUS_SOCKET}"]
    if Path("/dev/v4l").is_dir():
        # the cameras' stable names (by-id, by-path): a camera is reopened through the one it had at its first opening,
        # never a renumbered /dev/videoN
        words += ["-v", "/dev/v4l:/dev/v4l:ro"]
    return [*words, image or cuda_image(), *args]


def engine_command(
    engine: Path,
    args: Sequence[str],
    *,
    accelerator: str | None,
    bundle_dir: Path,
    log_dir: Path | None = None,
    source: str | None = None,
    offline: bool,
    container: str | None = None,
) -> tuple[Path, list[str]]:
    """What starts a bundle's engine: the Apple engine with its words, or (a CUDA bundle) Docker - ``engine`` is then
    Docker's path (:func:`find_docker`) - running the CUDA engine's image with the same words. ``offline`` (the home's
    mode, which every caller says): Docker never pulls the image. ``container``: a service's CUDA run (see
    :func:`cuda_words`)."""
    if accelerator == "cuda":
        return engine, cuda_words(
            args,
            bundle_dir=bundle_dir,
            log_dir=log_dir,
            source=source,
            offline=offline,
            container=container,
        )
    return engine, list(args)


def parse_line(line: bytes | str) -> dict[str, Any] | None:
    """One stdout line as the JSON object it is; None for anything else."""
    text = line.decode("utf-8", "replace") if isinstance(line, bytes) else line
    text = text.strip()
    if not text.startswith("{"):
        return None
    try:
        found = json.loads(text)
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def query(engine: Path, command: str, *, timeout: float = QUERY_TIMEOUT_S) -> dict[str, Any]:
    """Ask the engine one thing (``version``, ``cameras``): its answer line. :class:`EngineError` when it fails."""
    try:
        done = subprocess.run(  # noqa: S603 - the engine's own path and a fixed word
            [str(engine), command],
            capture_output=True,
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise EngineError(f"The engine could not answer `{command}`: {e}") from e
    lines = [parse_line(raw) for raw in done.stdout.splitlines()]
    found = [x for x in lines if x is not None]
    for line in found:
        if line.get("type") == command:
            return line
    said = next((str(x.get("message")) for x in found if x.get("type") == "error"), None)
    detail = (
        said or done.stderr.decode("utf-8", "replace").strip()[-500:] or f"exit {done.returncode}"
    )
    raise EngineError(
        f"The engine could not answer `{command}`: {detail}", details={"exit": done.returncode}
    )


def version(engine: Path) -> dict[str, Any]:
    """``pictograph-local-engine version``: ``{"engine", "accelerator", ...}``."""
    return query(engine, "version")


def v4l2_cameras(
    dev: Path = Path("/dev"), sys_root: Path = Path("/sys/class/video4linux")
) -> dict[str, Any]:
    """This machine's V4L2 cameras (a CUDA machine's: ``camera:N`` opens ``/dev/videoN``), as the Apple engine's
    ``cameras`` says them - LOCKSTEP the CUDA engine's own ``session.cameras``; access is whether the device files can
    be read."""
    found: list[dict[str, Any]] = []
    devices: list[str] = []
    for path in sorted(dev.glob("video*"), key=lambda p: (len(p.name), p.name)):
        suffix = path.name[len("video") :]
        if not suffix.isdigit():
            continue
        name_file = sys_root / path.name / "name"
        name = name_file.read_text().strip() if name_file.is_file() else path.name
        found.append({"index": int(suffix), "id": str(path), "name": name, "formats": []})
        devices.append(str(path))
    readable = all(os.access(device, os.R_OK) for device in devices)
    return {"type": "cameras", "access": "authorized" if readable else "denied", "cameras": found}


def cameras(engine: Path) -> dict[str, Any]:
    """``pictograph-local-engine cameras``: ``{"access", "cameras": [{index, id, name}]}`` - asked, never opened."""
    return query(engine, "cameras")


def _number(value: float) -> str:
    return f"{float(value):g}"


#: A camera's format as the engine reads ``--camera-format`` (LOCKSTEP pictograph-local-engine's
#: ``MacCameraSource.Target``): ``WIDTHxHEIGHT@RATE``, either part alone.
_CAMERA_FORMAT = re.compile(r"(?:(\d+)[xX](\d+))?(?:@(\d+(?:\.\d+)?))?")


def camera_format(words: str) -> str:
    """``words`` when they name a camera format the engine reads (``1280x720@30``, ``1920x1080``, ``@60``); else
    :class:`ValueError`, saying what one looks like."""
    found = _CAMERA_FORMAT.fullmatch(words.strip())
    width, height, rate = found.groups() if found else (None, None, None)
    if (
        not found
        or not words.strip()
        or (width is not None and (int(width) <= 0 or int(height or 0) <= 0))
        or (rate is not None and not 0 < float(rate) <= 240)
    ):
        raise ValueError(
            f"{words!r} is not a camera format: WIDTHxHEIGHT@RATE (1280x720@30), or either part alone"
        )
    return words.strip()


def run_args(
    bundle_dir: Path,
    *,
    source: str | None = None,
    headless: bool = False,
    keep_open: bool = False,
    frames: bool = False,
    confidence: float | None = None,
    max_rate: float | None = None,
    seconds: float | None = None,
    port: int | None = None,
    allow_origins: Iterable[str] = (),
    log_dir: Path | None = None,
    log_budget: int | None = None,
    file_rate: float | None = None,
    once: bool = False,
    run_id: str | None = None,
    camera_format: str | None = None,
    settings: str | None = None,
    exit_on_stdin_close: bool = True,
) -> list[str]:
    """The engine's ``run`` words for a bundle: ``--exit-on-stdin-close`` unless a service runs it (nothing holds its
    stdin there: the service manager starts and stops it)."""
    args = ["run", "--bundle", str(bundle_dir)]
    if source:
        args += ["--source", source]
    if log_dir is not None:
        args += ["--log-dir", str(log_dir)]
    if log_budget:
        args += ["--log-budget", str(int(log_budget))]
    if port is not None:
        args += ["--port", str(int(port))]
    if headless:
        args.append("--headless")
    if keep_open:
        args.append("--keep-open")
    origins = [o for o in allow_origins if o]
    if origins:
        args += ["--allow-origin", ",".join(origins)]
    if exit_on_stdin_close:
        args.append("--exit-on-stdin-close")
    if frames:
        args.append("--frames")
    if max_rate is not None:
        args += ["--max-rate", _number(max_rate)]
    if seconds is not None:
        args += ["--seconds", _number(seconds)]
    if confidence is not None:
        args += ["--confidence", _number(confidence)]
    if run_id:
        args += ["--run-id", run_id]
    if file_rate is not None:
        args += ["--file-rate", _number(file_rate)]
    if once:
        args.append("--once")
    if camera_format:
        args += ["--camera-format", camera_format]
    if settings:
        args += ["--settings", settings]
    return args


class EngineProcess:
    """One running engine: its stdout read line by line on a thread of its own (each JSON line to its listeners and
    to :meth:`lines`), its stderr kept (the last lines, for when it fails), its stdin held open until :meth:`end`.

    Lines are kept for :meth:`lines` only when it will read them (``keep_lines``; by default when no ``on_line``
    listener is given): a hub's session hands every line to its listener and never reads :meth:`lines`, and a line kept
    for no reader stays for the session's life - a ``run_stats`` line a second is about 270 MB a day."""

    def __init__(
        self,
        engine: Path,
        args: Sequence[str],
        *,
        token: str | None = None,
        on_line: Callable[[dict[str, Any]], None] | None = None,
        keep_lines: bool | None = None,
    ) -> None:
        env = {k: v for k, v in os.environ.items() if k != TOKEN_ENV}
        if token:
            env[TOKEN_ENV] = token
        self.argv = [str(engine), *args]
        self._listeners: list[Callable[[dict[str, Any]], None]] = [on_line] if on_line else []
        self._keep = (on_line is None) if keep_lines is None else keep_lines
        self._lines: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=200)
        self._ended = threading.Event()
        try:
            self.proc = subprocess.Popen(  # noqa: S603 - the engine's own path and words built here
                self.argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                start_new_session=True,
            )
        except OSError as e:
            raise EngineError(f"The engine could not start: {e}") from e
        self._out = threading.Thread(
            target=self._read_stdout, name="pictograph-local-engine-out", daemon=True
        )
        self._err = threading.Thread(
            target=self._read_stderr, name="pictograph-local-engine-err", daemon=True
        )
        self._out.start()
        self._err.start()

    def __repr__(self) -> str:
        return f"EngineProcess(pid={self.proc.pid}, alive={self.alive})"

    def _read_stdout(self) -> None:
        out = self.proc.stdout
        if out is not None:
            for raw in iter(out.readline, b""):
                line = parse_line(raw)
                if line is None:
                    continue
                for listener in list(self._listeners):
                    with contextlib.suppress(Exception):
                        listener(line)
                if self._keep:
                    self._lines.put(line)
            out.close()
        self._err.join(timeout=5.0)
        self.proc.wait()
        self.close_stdin()
        self._ended.set()
        self._lines.put(None)

    def _read_stderr(self) -> None:
        err = self.proc.stderr
        if err is None:
            return
        for raw in iter(err.readline, b""):
            self._stderr.append(raw.decode("utf-8", "replace").rstrip())
        err.close()

    def subscribe(self, listener: Callable[[dict[str, Any]], None]) -> None:
        self._listeners.append(listener)

    @property
    def pid(self) -> int:
        return self.proc.pid

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None

    @property
    def returncode(self) -> int | None:
        return self.proc.poll()

    def stderr_tail(self, lines: int = 20) -> str:
        return "\n".join(list(self._stderr)[-lines:])

    def lines(self, *, poll: float = 0.25) -> Iterator[dict[str, Any]]:
        """Each JSON line the engine says, as it says it, until it exits (its last line read first). Nothing but the
        end when the lines are not kept (``keep_lines``)."""
        while True:
            try:
                line = self._lines.get(timeout=poll)
            except queue.Empty:
                continue
            if line is None:
                self._lines.put(None)  # every later reader sees the end too
                return
            yield line

    def wait_ended(self, timeout: float | None = None) -> bool:
        """Whether the engine exited (and its stdout was read to its end) within ``timeout`` seconds."""
        return self._ended.wait(timeout)

    def close_stdin(self) -> None:
        if self.proc.stdin is not None and not self.proc.stdin.closed:
            with contextlib.suppress(OSError):
                self.proc.stdin.close()

    def end(self, *, grace: float = END_GRACE_S) -> int | None:
        """End it: its stdin closed (it ends its run, seals its log and writes its summary), then SIGTERM, then
        SIGKILL, ``grace`` seconds apart. Answers its exit status."""
        self.close_stdin()
        if not self.wait_ended(grace):
            with contextlib.suppress(OSError):
                self.proc.terminate()
            if not self.wait_ended(5.0):
                with contextlib.suppress(OSError):
                    self.proc.kill()
                self.wait_ended(5.0)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout=1.0)
        return self.proc.poll()


__all__ = [
    "END_GRACE_S",
    "ENGINE_ENV",
    "ENGINE_NAME",
    "TOKEN_ENV",
    "EngineProcess",
    "cameras",
    "companion_engine",
    "find_engine",
    "parse_line",
    "query",
    "run_args",
    "version",
]
