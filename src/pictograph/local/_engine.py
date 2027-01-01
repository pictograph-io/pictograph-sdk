"""Pictograph local's engine: finding it, asking it what it is, and running it (pictograph-local's README, "The
engine").

Where it is: ``PICTOGRAPH_LOCAL_ENGINE`` (the path of ``pictograph-local-engine``: a developer's own), else the engine
the SDK brings on a Mac with Apple silicon (``pictograph-local-engine``, a platform wheel the ``pictograph`` package
depends on there, pinned exactly - :func:`companion_engine`). A Mac that cannot run it - macOS before 26, an Intel Mac,
an Intel Python under Rosetta - is :class:`EngineUnsupportedError`, saying why (:func:`silicon_problem`); a Mac whose
engine is missing is :class:`EngineNotFoundError`, naming the one ``pip install`` that brings it (:func:`engine_requirement`).

How it runs: one process per running bundle, its stdin a pipe the CLI holds open (``--exit-on-stdin-close``: the
engine ends when the CLI does, however it ends), in its own process group (Ctrl-C reaches the CLI, which ends the
engine by closing that pipe, so the run's log and summary are written whole). Its server's token goes in its
environment (``PICTOGRAPH_LOCAL_TOKEN``), never its arguments: every process of the device can read arguments.
It says what it does as one JSON object a line on stdout: ``ready``, ``run``, ``run_stats``, ``frame``, ``error``.

A CUDA bundle's engine is the CUDA engine's image (pictograph-local's README, "The CUDA engine": PRT on DeepStream
behind the same words, lines and socket), run by Docker on the device's NVIDIA GPU: :func:`engine_command` turns the
engine's own words into ``docker run`` ones (:func:`cuda_words`) - the container run as the calling user with no
capability and a read-only root, on Docker's own network with only its server's port published on this device's
loopback, and given only what its run opens: the bundle (read-only), the run's log folder, PRT's plan cache (a volume of
the user's own), a file source's folder (read-only) or a camera's own device. The token and the source travel by name
alone, their values in Docker's own environment: an argument is visible to every user of the device.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import ipaddress
import json
import os
import queue
import re
import shutil
import socket
import stat
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from pictograph.local._errors import (
    EngineError,
    EngineNotFoundError,
    EngineUnsupportedError,
    LocalInputError,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

ENGINE_ENV = "PICTOGRAPH_LOCAL_ENGINE"
TOKEN_ENV = "PICTOGRAPH_LOCAL_TOKEN"  # noqa: S105 - the variable's name, not a token
#: A CUDA run's source, by name alone in Docker's words and its value in Docker's environment (the CUDA engine reads it
#: when its words name no ``--source``): a stream's address can carry a camera's password.
SOURCE_ENV = "PICTOGRAPH_LOCAL_SOURCE"
#: Where the CUDA engine's server listens inside its container: every interface of the container's own network, so the
#: port Docker publishes on this device's loopback reaches it (its Host and token checks unchanged). Unset, 127.0.0.1.
LISTEN_ENV = "PICTOGRAPH_LOCAL_LISTEN"
#: The name this device's loopback is reached by from the container, for a stream on it (``rtsp://127.0.0.1:8554/``):
#: Docker's host gateway.
LOOPBACK_ENV = "PICTOGRAPH_LOCAL_LOOPBACK"
HOST_GATEWAY = "host.docker.internal"
ENGINE_NAME = "pictograph-local-engine"
#: The device's mode, handed to every engine as it starts (``offline`` or ``connected``; LOCKSTEP the home's lock,
#: ``_store.MODE_ENV``): an engine checks its outputs' destinations against it as a session opens (rule 15).
MODE_ENV = "PICTOGRAPH_LOCAL_MODE"
#: This device's folder (``<home>/device``: its ``device.json`` and ``status.json``, pictograph.local._device),
#: named to every engine of a run, a hub session or a service: the engine checks its license there as a session opens,
#: at each run and at each change of its settings, and an enrolled, connected one heartbeats to the platform. LOCKSTEP
#: the engines' ``DEVICE_DIR_ENV``.
DEVICE_DIR_ENV = "PICTOGRAPH_LOCAL_DEVICE_DIR"
#: Where the silicon engine keeps each model's compiled program, by its content (``LocalHome.programs_dir``): one a model,
#: whatever runs it. (A CUDA run's plans are in Docker's volume, by their content too.)
PROGRAMS_ENV = "PICTOGRAPH_LOCAL_PROGRAMS"
PROGRAMS_DIR = "programs"
#: How long a service's engine goes with no frame before it ends (and its service starts it again), unless the bundle's
#: settings say (``health.no_frames_exit_s``): a camera that hangs without dropping is never a service that runs for
#: weeks doing nothing.
SERVICE_WATCHDOG_S = 300

#: The CUDA engine's image (pictograph-local/cuda/Dockerfile), published on GitHub's registry: its version's tag AND its
#: digest, so an install runs exactly the image this SDK was proven with (a tag can be pushed again; a digest cannot).
#: An engine image release is a new image and this pin in ONE commit (local rule 18). PICTOGRAPH_LOCAL_CUDA_IMAGE
#: names another (a build of your own).
CUDA_IMAGE_ENV = "PICTOGRAPH_LOCAL_CUDA_IMAGE"
CUDA_IMAGE_DEFAULT = (
    "ghcr.io/pictograph-io/pictograph-local-cuda:0.1.13"
    "@sha256:0a18923300f4dc48db848a89ef1d13ff25285b9e2c7ad4724b6c6be097f20bc0"
)
#: Docker's path (``PICTOGRAPH_LOCAL_DOCKER``), else ``docker`` on the PATH.
DOCKER_ENV = "PICTOGRAPH_LOCAL_DOCKER"
#: PRT's TensorRT plans (and GStreamer's registry beside them), built once on the device's GPU and kept across runs and
#: image updates: a volume of each user's own (:func:`plan_volume`), as the container runs as that user.
PLAN_VOLUME = "pictograph-local-plans"
PLAN_CACHE = "/var/cache/pictograph-prt"
#: What the engine writes that is no mount - its work folder (the image's PICTOGRAPH_LOCAL_WORK), its libraries'
#: caches - goes to a tmpfs: the container's root is read-only.
SCRATCH = "/tmp"  # noqa: S108 - the container's own scratch, a tmpfs of its own
SCRATCH_OPTIONS = "rw,nosuid,nodev,noexec,mode=1777"
#: Where the operating system keeps its device files (a test's own).
DEV = Path("/dev")
#: The NVIDIA device files the container's GPU is reached through - a discrete GPU's, a Jetson's - whose groups the
#: calling user's own are checked against (a Jetson's are its ``video`` group's alone).
GPU_DEVICES = ("nvidia*", "nvhost-*", "nvmap", "nvgpu/*/*")

#: How long ``version`` / ``cameras`` may take.
QUERY_TIMEOUT_S = 30.0
#: How long an engine has to end after its stdin closes (it seals its log and writes its run's summary), then after
#: SIGTERM, before it is killed.
END_GRACE_S = 15.0


#: The companion package's module: the macOS engine as a platform wheel (``pictograph-local-engine``, built by
#: pictograph-local/wheel/build_apple_wheel.py), whose ``engine_path()`` names the binary.
COMPANION_MODULE = "pictograph_local_engine"


def companion_engine() -> Path | None:
    """The engine the companion package installs (``pip install "pictograph[cli]"`` on a Mac; ROADMAP Program P,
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


#: The Darwin release the silicon engine needs: 25 is macOS 26, what the engine's binary says it needs to the system.
#: Read from the kernel (``platform.release()``), never from ``platform.mac_ver()``: a Python built against an older
#: SDK reads macOS 26 as 16.0, and one built against a much older one any macOS as 10.16.
SILICON_MIN_DARWIN = 25
SILICON_MIN_MACOS = "26"


def silicon_problem() -> tuple[str, str | None] | None:
    """Why this device cannot run the silicon engine, as ``(reason, fix)`` - an Intel Python under Rosetta on Apple
    silicon, an Intel Mac, a macOS before 26 - or None when it can, and on a device that is no Mac (a Linux device
    runs a CUDA bundle's engine in Docker; :func:`find_engine` says so there)."""
    from pictograph.local import _doctor

    found = _doctor.device()
    if found.get("system") != "macOS":
        return None
    if found.get("rosetta"):
        return (
            "This Python runs as Intel code (x86_64, under Rosetta) on a Mac with Apple silicon, and Pictograph "
            "local's engine runs only in an arm64 Python.",
            "Install an arm64 Python (python.org's installer, or Homebrew's in /opt/homebrew), then run "
            'pip install "pictograph[cli]" in that Python.',
        )
    if not found.get("apple_silicon"):
        return (
            "Pictograph local runs on a Mac with Apple silicon (M1 or later); this Mac has an Intel processor.",
            None,
        )
    darwin = found.get("darwin")
    if isinstance(darwin, int) and darwin < SILICON_MIN_DARWIN:
        version = found.get("macos")
        runs = f"this Mac runs macOS {version}" if version else "this Mac runs an earlier macOS"
        return (
            f"Pictograph local needs macOS {SILICON_MIN_MACOS} or later; {runs}.",
            "Update macOS: System Settings > General > Software Update.",
        )
    return None


def engine_requirement() -> str:
    """The engine this SDK was released with, as pip names it - its exact pin (``pictograph-local-engine==0.1.1``),
    read from the installed SDK's own requirements - else the engine's name alone."""
    from importlib import metadata

    with contextlib.suppress(metadata.PackageNotFoundError, ValueError):
        for line in metadata.requires("pictograph") or []:
            spec = line.split(";", 1)[0].replace(" ", "")
            if re.fullmatch(r"pictograph[-_]local[-_]engine(==[0-9][0-9A-Za-z.]*)?", spec, re.I):
                return spec.replace("_", "-").lower()
    return ENGINE_NAME


def find_engine() -> Path:
    """The engine's path: ``PICTOGRAPH_LOCAL_ENGINE`` (a developer's own, never second-guessed), else the one the SDK
    brought. :class:`EngineUnsupportedError` when this Mac cannot run it, :class:`EngineNotFoundError` when it is not
    here - each saying why and what to do."""
    named = os.environ.get(ENGINE_ENV, "").strip()
    if named:
        path = Path(named).expanduser()
        if not path.is_file():
            raise EngineNotFoundError(
                f"{ENGINE_ENV} names {path}, which is not a file.",
                fix=f"Point {ENGINE_ENV} at {ENGINE_NAME}, or unset it to run the engine pictograph installed.",
            )
        if not os.access(path, os.X_OK):
            raise EngineNotFoundError(
                f"{ENGINE_ENV} names {path}, which cannot be run.", fix=f"chmod +x {path}"
            )
        return path
    problem = silicon_problem()
    if problem is not None:
        reason, fix = problem
        raise EngineUnsupportedError(reason, fix=fix)
    found = companion_engine()
    if found is not None:
        return found
    from pictograph.local import _doctor

    if _doctor.device().get("system") == "macOS":
        raise EngineNotFoundError(
            "Pictograph local's engine is not installed.",
            fix=f"pip install '{engine_requirement()}' (pictograph brings it on a Mac with Apple silicon).",
        )
    raise EngineNotFoundError(
        "Pictograph local's Mac engine runs on a Mac with Apple silicon.",
        fix="On Linux, an NVIDIA GPU runs a CUDA bundle in Docker: pictograph local doctor says what this device "
        "needs.",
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


def engine_for(accelerator: str | None) -> Path:
    """What starts a bundle of ``accelerator``: Docker for a CUDA bundle (it runs the CUDA engine's image), else the
    silicon engine."""
    return find_docker() if accelerator == "cuda" else find_engine()


#: Where NVIDIA's Linux for Tegra names its release: a Jetson (JetPack). Read by :func:`jetson_release`.
TEGRA_RELEASE = Path("/etc/nv_tegra_release")
#: The Argus camera daemon's socket on a Jetson: a CSI camera (``nvarguscamerasrc``) reaches the ISP through it.
ARGUS_SOCKET = Path("/tmp/argus_socket")  # noqa: S108 - the system's own path on a Jetson, never written here
#: Who the Argus socket belongs to: the daemon, root (a test's own uid).
ARGUS_OWNER = 0


def argus_socket() -> Path | None:
    """The Argus daemon's socket - when ``lstat`` finds a socket at its path owned by root, the daemon's - else None:
    never one reached through a link (Docker mounts what a link points at), never anything else at its path."""
    try:
        found = os.lstat(ARGUS_SOCKET)
    except OSError:
        return None
    return ARGUS_SOCKET if stat.S_ISSOCK(found.st_mode) and found.st_uid == ARGUS_OWNER else None


def jetson_release() -> str | None:
    """This device's L4T release when it is a Jetson (``R36.4.0``), else None. A Jetson's GPU is part of the chip:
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


_CAMERA_SOURCE = re.compile(r"camera(?::(\d+))?")


def stable_camera(device: Path) -> Path | None:
    """A camera's stable name: the link in ``/dev/v4l/by-id`` that resolves to ``device`` (``/dev/videoN``) now - the
    name udev gives the camera itself (its maker, model and serial), which a reboot or a replug never moves - else
    None. Linux numbers ``/dev/video*`` afresh at each boot, so a service's unit given ``/dev/video2`` would open
    whichever camera came up second; given the camera's by-id name (Docker follows it as each container starts), it
    reaches that camera or none. A by-path name is never used: its ``:``s split Docker's ``--device`` words. LOCKSTEP
    the CUDA engine's ``spec.resolve_camera`` (by-id first) for a camera reopened inside its run."""
    try:
        target = device.resolve(strict=True)
        links = sorted((DEV / "v4l" / "by-id").iterdir())
    except OSError:
        return None
    for link in links:
        if ":" in link.name or "," in link.name:
            continue
        try:
            if link.is_symlink() and link.resolve(strict=True) == target:
                return link
        except OSError:
            continue
    return None


def on_loopback(source: str) -> bool:
    """Whether a stream's address names this device's own loopback (``localhost``, ``127.0.0.0/8``, ``::1``). LOCKSTEP
    the CUDA engine's ``spec.on_loopback``, which opens such a stream through the host gateway this one gives it."""
    try:
        host = (urlsplit(source).hostname or "").lower()
    except ValueError:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class Reach:
    """What a CUDA engine's container may open beyond its bundle, fixed as the container starts: a file source's folder
    (read-only) - or the file alone, where its folder holds more than videos (the home folder, the local home) - a
    camera's own device, and Docker's host gateway for a stream on this device's loopback. A source a container does
    not reach is opened by a container of its own (the hub starts one: :meth:`covers`). ``device_link``: the camera's
    stable name (:func:`stable_camera`), the device the container is given by - mapped to ``device``, the path its run
    opens."""

    mount: Path | None = None
    device: Path | None = None
    loopback: bool = False
    device_link: Path | None = None

    @classmethod
    def of(cls, source: str | None, *, holds: Sequence[Path | None] = ()) -> Reach:
        """What ``source`` needs (its checked words: a file's path absolute). ``holds``: the folders the container is
        given already (the bundle, the run's log): a file in a folder holding one of them is mounted alone."""
        if not source:
            return cls()
        camera = _CAMERA_SOURCE.fullmatch(source)
        if camera:
            device = DEV / f"video{int(camera.group(1) or 0)}"
            return cls(device=device, device_link=stable_camera(device))
        if "://" in source:
            return cls(loopback=on_loopback(source))
        file = Path(source).expanduser().resolve()
        folder = file.parent
        home = Path.home().resolve()
        held = [h.resolve() for h in holds if h is not None]
        wide = (
            folder == home
            or folder in home.parents
            or any(folder == h or folder in h.parents for h in held)
        )
        return cls(mount=file if wide else folder)

    def covers(self, other: Reach) -> bool:
        """Whether a container given this reach opens what ``other`` needs."""
        if other.device is not None and other.device != self.device:
            return False
        if other.loopback and not self.loopback:
            return False
        if other.mount is not None:
            if self.mount is None:
                return False
            return other.mount == self.mount or self.mount in other.mount.parents
        return True


def child_environ(
    env: Mapping[str, str] | None = None, *, token: str | None = None
) -> dict[str, str]:
    """What an engine is started with: this process's environment and the run's own (``env``, its ``token``) - never a token
    or a source this process inherited."""
    own = {k: v for k, v in os.environ.items() if k not in (TOKEN_ENV, SOURCE_ENV)}
    if token:
        own[TOKEN_ENV] = token
    return {**own, **(env or {})}


@dataclass(frozen=True)
class EngineCommand:
    """What starts a bundle's engine: the program (the silicon engine, or Docker), its words, and what goes in its
    environment beside the token (a CUDA run's source: never an argument)."""

    program: Path
    args: list[str]
    env: dict[str, str] = field(default_factory=dict)

    @property
    def argv(self) -> list[str]:
        return [str(self.program), *self.args]

    def environ(self) -> dict[str, str]:
        """The environment it is started with: this process's, with its own."""
        return child_environ(self.env)


def plan_volume(uid: int | None = None) -> str:
    """The calling user's plan volume: ``pictograph-local-plans-<uid>`` - a plan another user's container wrote is never
    loaded by this user's runs."""
    return f"{PLAN_VOLUME}-{os.getuid() if uid is None else uid}"


def free_port() -> int:
    """A port of this device's loopback no one listens on now (the CUDA engine's server is published on it)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


#: The NVIDIA GPU a Linux + CUDA run is pinned to: its index in ``nvidia-smi -L``'s order, or its UUID (``GPU-...``; a
#: MIG instance's ``MIG-...``). Docker gives the container that GPU alone (``--gpus device=...``), which it sees as its
#: first: PRT, its decoder and its encoder all run there.
GPU_PIN = re.compile(
    r"^(?:[0-9]{1,3}|(?:GPU|MIG)-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})$"
)


def host_gpus() -> str | None:
    """``nvidia-smi -L``'s list of this device's GPUs (and MIG instances), or None when it cannot say (no driver tools,
    a failure): a pin is then left to Docker to refuse."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None
    try:
        done = subprocess.run(  # noqa: S603 - the driver's own tool and a fixed word
            [smi, "-L"], capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def check_gpu(gpu: str | None, *, accelerator: str | None) -> str | None:
    """The GPU a run is pinned to, checked (None: every GPU, PRT running on the first): an index or a UUID this device
    has, on Linux + CUDA alone - a Mac's engine runs on its own chip, a Jetson has one GPU that is part of its chip."""
    if gpu is None:
        return None
    value = gpu.strip()
    if accelerator != "cuda":
        raise LocalInputError(
            "--gpu picks one of a Linux device's NVIDIA GPUs: this bundle runs on macOS + Apple silicon.",
            code="gpu_not_cuda",
        )
    if not GPU_PIN.match(value):
        raise LocalInputError(
            f"--gpu takes a GPU's index (0, 1, ...) or its UUID (`nvidia-smi -L` lists both), not {gpu!r}.",
            code="bad_gpu",
        )
    if jetson_release() is not None:
        raise LocalInputError(
            "A Jetson has one GPU, part of the chip: run without --gpu.", code="gpu_on_jetson"
        )
    listed = host_gpus()
    if listed is not None:
        indexes = re.findall(r"^GPU (\d+):", listed, re.M)
        known = value in indexes if value.isdigit() else value.lower() in listed.lower()
        if not known:
            have = "; ".join(line.strip() for line in listed.splitlines() if line.strip()) or "none"
            raise LocalInputError(
                f"This device has no GPU {value}. GPUs here: {have}", code="no_such_gpu"
            )
    return value


@functools.lru_cache(maxsize=8)
def docker_rootless(docker: str) -> bool:
    """Whether ``docker`` talks to a rootless daemon (Docker's rootless mode, or Podman's), whose containers' root is the
    calling user - the CUDA engine then runs as that root - where a daemon run by root is given the caller's own uid and
    gid. Asked once a process (``docker info``); a daemon that does not answer is taken as root's."""
    try:
        done = subprocess.run(  # noqa: S603 - Docker, found as every run finds it, and fixed words
            [docker, "info", "--format", "{{json .}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            stdin=subprocess.DEVNULL,
        )
        info = json.loads(done.stdout) if done.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return False
    if not isinstance(info, dict):
        return False
    options = info.get("SecurityOptions")
    if isinstance(options, list) and any("name=rootless" in str(o) for o in options):
        return True
    host = info.get("host")  # Podman's own shape
    security = host.get("security") if isinstance(host, dict) else None
    return isinstance(security, dict) and security.get("rootless") is True


def device_groups(devices: Iterable[Path]) -> list[int]:
    """The groups of ``devices`` the calling user is in (but root's and the user's own): what the container is given
    beside the user's uid and gid, so it opens what the user opens - and nothing more."""
    mine = set(os.getgroups()) - {0, os.getgid()}
    found: set[int] = set()
    for device in devices:
        try:
            gid = device.stat().st_gid
        except OSError:
            continue
        if gid in mine:
            found.add(gid)
    return sorted(found)


def _mount(kind: str, source: Path | str, target: Path | str, *, readonly: bool = False) -> str:
    """A ``--mount`` value: Docker reads it as CSV, so a ``:`` in a path is only a character, and a field holding a comma
    or a quote is quoted."""
    fields = [f"type={kind}", f"src={source}", f"dst={target}", *(["readonly"] if readonly else [])]
    return ",".join(
        '"' + f.replace('"', '""') + '"' if any(c in f for c in ',"') else f for f in fields
    )


def _taken(args: Sequence[str], flag: str) -> tuple[list[str], str | None]:
    """``args`` without ``flag`` and its value, and that value (None when not given)."""
    out: list[str] = []
    value: str | None = None
    rest = iter(args)
    for word in rest:
        if word == flag:
            value = next(rest, None)
        else:
            out.append(word)
    return out, value


#: The device's own id (systemd's), handed to the Linux + CUDA container read-only: its heartbeat names the device by
#: a salted hash of it (pictograph-local/cuda), where the image's own id would name every device alike.
OS_ID_FILE = Path("/etc/machine-id")
_HOSTNAME = re.compile(
    r"^(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$"
)


def container_hostname() -> str | None:
    """This device's host name, for the Linux + CUDA container's ``--hostname`` (a heartbeat names the device by it);
    None when it is no name Docker takes (RFC 1123)."""
    found = socket.gethostname().strip().rstrip(".")
    return found if _HOSTNAME.match(found) else None


@dataclass(frozen=True)
class BundleReach:
    """What a bundle's own settings ask a Linux + CUDA container to reach beside its run's source: the folder its file
    outputs and its captures are written in (``<bundle>/outputs``: whatever they say now, for either may be turned on while
    it runs), each broker adapter's config file named by an absolute path (read-only;
    one in the bundle's folder it reaches already), and Docker's host gateway for a destination on this device's
    loopback."""

    outputs: Path | None = None
    configs: tuple[Path, ...] = ()
    loopback: bool = False
    #: ``health.metrics_dir``: node_exporter's textfile folder, where the engine writes its Prometheus file (written)
    metrics: Path | None = None

    @classmethod
    def of(cls, bundle_dir: Path) -> BundleReach:
        """What the settings in ``bundle_dir`` (a bundle's own folder: a version's has none) ask for."""
        from pictograph.local._outputs import destinations, on_loopback

        path = bundle_dir / "settings.json"
        try:
            found = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(found, dict):
            return cls()
        named_outputs = found.get("outputs")
        outputs: list[Any] = named_outputs if isinstance(named_outputs, list) else []
        configs: list[Path] = []
        home = bundle_dir.resolve()
        for sink in outputs:
            named = sink.get("config") if isinstance(sink, dict) else None
            if not isinstance(named, str) or not named.strip():
                continue
            config = Path(named).expanduser()
            if not config.is_absolute():
                continue  # relative to the bundle's folder, which the container is handed
            try:
                real = config.resolve(strict=True)
            except OSError:
                continue  # not there: the engine says so in its words
            if real.is_file() and home not in real.parents and real not in configs:
                configs.append(real)
        health = found.get("health") if isinstance(found.get("health"), dict) else {}
        folder = health.get("metrics_dir") if isinstance(health, dict) else None
        return cls(
            outputs=bundle_dir / "outputs",
            configs=tuple(configs),
            loopback=any(on_loopback(h) for h in destinations(outputs, found.get("health"))),
            metrics=Path(folder) if isinstance(folder, str) and folder.startswith("/") else None,
        )


def cuda_words(
    args: Sequence[str],
    *,
    bundle_dir: Path,
    log_dir: Path | None = None,
    source: str | None = None,
    reach: Reach | None = None,
    image: str | None = None,
    offline: bool = False,
    container: str | None = None,
    rootless: bool = False,
    gpu: str | None = None,
    device_dir: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    """``docker run`` words for the CUDA engine running ``args`` (the engine's own words), and what goes in Docker's
    environment for them. The container:

    - runs as the calling user (``--user`` its uid and gid, and the groups of its devices the user is in; a rootless
      daemon's root is the user already), with no capability, no privilege gained, and a read-only root (a tmpfs for
      what it writes that is no mount: PICTOGRAPH_LOCAL_WORK, its libraries' caches);
    - is on Docker's own network: a server's port (``--port``; 0 is a free one of this device's, chosen here) is
      published on this device's loopback alone, the engine listening on its container's every interface
      (``PICTOGRAPH_LOCAL_LISTEN``) so that port reaches it; PRT's own sockets stay inside the container;
    - is given what its run opens and nothing else: the bundle (read-only) and the log folder at their own paths, PRT's
      plans in the user's own volume, and for the source (``reach``, else the words' own ``--source``, else ``source``)
      a file's folder read-only (:class:`Reach`), a camera's own device (its stable names read-only, the Argus socket on
      a Jetson), or the host gateway for a stream on this device's loopback;
    - takes the token and the source by name alone, their values in Docker's environment (``-e NAME``): the source is
      taken out of the engine's words, which the engine reads back from ``PICTOGRAPH_LOCAL_SOURCE``;
    - is told the device's mode (``PICTOGRAPH_LOCAL_MODE``: an engine checks its outputs' destinations against it),
      and given what the bundle's own settings ask for (:class:`BundleReach`): its outputs' folder (written; the bundle
      itself stays read-only, its ``secrets.env`` in it), a broker adapter's config named by an absolute path
      (read-only), and the host gateway for a destination on this device's loopback.

    ``container``: a service's run - its container named (the service stops and clears it by that name) and given no
    stdin (nothing holds it: the service manager does). ``offline``: Docker never pulls the image. ``gpu``: the one GPU
    it is given (:func:`check_gpu`), else every one (PRT runs on the first). ``device_dir``: this device's folder,
    given read-write at its own path and named in ``PICTOGRAPH_LOCAL_DEVICE_DIR`` (its license is read there, and the
    engine writes ``status.json`` there as the platform answers its heartbeat); made first, this user's alone."""
    engine, named = _taken(args, "--source")
    env = {SOURCE_ENV: named} if named else {}
    reach = reach if reach is not None else Reach.of(named or source, holds=(bundle_dir, log_dir))
    own = BundleReach.of(bundle_dir)
    jetson = jetson_release() is not None
    words = ["run", *(["--pull", "never"] if offline else []), "--rm"]
    words += ["--name", container] if container else ["-i"]
    gpu_devices = [d for pattern in GPU_DEVICES for d in sorted(DEV.glob(pattern))]
    if rootless:
        words += ["--user", "0:0"]
    else:
        words += ["--user", f"{os.getuid()}:{os.getgid()}"]
        for gid in device_groups([*gpu_devices, *([reach.device] if reach.device else [])]):
            words += ["--group-add", str(gid)]
    words += ["--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only"]
    # Docker keeps no copy of what the engine says: its stdout reaches the SDK through the attached stream alone (a
    # service's unit drops it), and the run's own log keeps what matters. The default json-file driver kept every
    # line - one a second of stats - with no cap for the container's life, weeks for a service (the soak harness's
    # finding, 2026-12-05; `docker run -i --log-driver none` still streams stdin and stdout, measured the same day).
    words += ["--log-driver", "none"]
    words += ["--tmpfs", f"{SCRATCH}:{SCRATCH_OPTIONS}"]
    # a Jetson's GPU is part of its chip: the NVIDIA runtime mounts its devices (``--gpus`` names a discrete one); a
    # pinned run is given its GPU alone, which it sees as its first
    if jetson:
        words += ["--runtime", "nvidia"]
    else:
        words += ["--gpus", f"device={gpu}" if gpu else "all"]
    # the device named as itself, so a heartbeat says which device it is (the image keeps no device id of its own)
    hostname = container_hostname()
    if hostname is not None:
        words += ["--hostname", hostname]
    if OS_ID_FILE.is_file():
        words += ["--mount", _mount("bind", OS_ID_FILE, OS_ID_FILE, readonly=True)]
    if device_dir is not None:
        # this device's folder - its license, and its status the engine writes as the platform answers a heartbeat:
        # made now (Docker mounts no folder that is not there), this user's alone
        device_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        words += ["--mount", _mount("bind", device_dir, device_dir)]
    if engine[:1] == ["run"] and "--headless" not in engine:
        engine, given = _taken(engine, "--port")
        port = int(given) if given and given.isdigit() and int(given) > 0 else free_port()
        engine += ["--port", str(port)]
        words += ["-p", f"127.0.0.1:{port}:{port}", "-e", f"{LISTEN_ENV}=0.0.0.0", "-e", TOKEN_ENV]
    words += ["-e", f"{MODE_ENV}={'offline' if offline else 'connected'}"]
    if device_dir is not None:
        words += ["-e", f"{DEVICE_DIR_ENV}={device_dir}"]
    if reach.loopback or own.loopback:
        words += [
            "--add-host",
            f"{HOST_GATEWAY}:host-gateway",
            "-e",
            f"{LOOPBACK_ENV}={HOST_GATEWAY}",
        ]
    if named:
        words += ["-e", SOURCE_ENV]
    words += ["--mount", _mount("bind", bundle_dir, bundle_dir, readonly=True)]
    if own.outputs is not None:
        # the one folder of the bundle its engine writes: its file outputs' and its captures' (made for it, this user's alone)
        own.outputs.mkdir(mode=0o700, exist_ok=True)
        words += ["--mount", _mount("bind", own.outputs, own.outputs)]
    for config in own.configs:
        words += ["--mount", _mount("bind", config, config, readonly=True)]
    if own.metrics is not None and own.metrics.is_dir():
        # node_exporter's textfile folder, where its Prometheus file is written (one not there: the engine says so)
        words += ["--mount", _mount("bind", own.metrics, own.metrics)]
    words += ["--mount", _mount("volume", plan_volume(), PLAN_CACHE)]
    if log_dir is not None:
        words += ["--mount", _mount("bind", log_dir, log_dir)]
    if reach.mount is not None:
        words += ["--mount", _mount("bind", reach.mount, reach.mount, readonly=True)]
    if reach.device is not None:
        # by its stable name where it has one (a service's unit outlives the boot its numbers were read in), mapped to
        # the path its run opens: `camera:N` is /dev/videoN in the container whatever number the camera has today
        words += [
            "--device",
            f"{reach.device_link}:{reach.device}" if reach.device_link else str(reach.device),
        ]
        if (DEV / "v4l").is_dir():
            # the cameras' stable names (by-id, by-path: links alone, no device): a camera is reopened through the one
            # it had at its first opening, never whatever its number names after a replug
            words += ["--mount", _mount("bind", DEV / "v4l", DEV / "v4l", readonly=True)]
        argus = argus_socket() if jetson else None
        if argus is not None:
            # a CSI camera: nvarguscamerasrc in the container reaches the Argus daemon on the host
            words += ["--mount", _mount("bind", argus, argus)]
    return [*words, image or cuda_image(), *engine], env


def engine_command(
    engine: Path,
    args: Sequence[str],
    *,
    accelerator: str | None,
    bundle_dir: Path,
    log_dir: Path | None = None,
    source: str | None = None,
    reach: Reach | None = None,
    offline: bool,
    container: str | None = None,
    rootless: bool | None = None,
    gpu: str | None = None,
    device_dir: Path | None = None,
) -> EngineCommand:
    """What starts a bundle's engine: the silicon engine with its words, or (a CUDA bundle) Docker - ``engine`` is then
    Docker's path (:func:`find_docker`) - running the CUDA engine's image with the same words, its source in Docker's
    environment (:func:`cuda_words`). ``offline`` (the home's mode, which every caller says): Docker never pulls the
    image, and either engine is told it (``PICTOGRAPH_LOCAL_MODE`` in its environment - a service's in its unit - so
    it checks its outputs' destinations against it). ``reach``: what a CUDA container may open (default: its
    source's). ``container``: a service's CUDA run. ``rootless``: whether Docker's daemon is rootless (None: asked of
    it, :func:`docker_rootless`). ``gpu``: the GPU a CUDA run is pinned to, checked by the caller (:func:`check_gpu`).
    ``device_dir``: this device's folder (``LocalHome.device_dir``), named to the engine in
    ``PICTOGRAPH_LOCAL_DEVICE_DIR`` - every run's, hub session's and service's (in its unit, as its source's file is)
    - and given to a CUDA container read-write."""
    if accelerator == "cuda":
        from pictograph.local._engine_image import runnable_image

        words, env = cuda_words(
            args,
            bundle_dir=bundle_dir,
            log_dir=log_dir,
            source=source,
            reach=reach,
            # the pin - or the image an import verified, where Docker kept no digest for it (pictograph.local
            # ._engine_image)
            image=runnable_image(str(engine)),
            offline=offline,
            container=container,
            rootless=docker_rootless(str(engine)) if rootless is None else rootless,
            gpu=gpu,
            device_dir=device_dir,
        )
        return EngineCommand(engine, words, env)
    if gpu is not None:
        raise LocalInputError(
            "--gpu picks one of a Linux device's NVIDIA GPUs: this bundle runs on macOS + Apple silicon.",
            code="gpu_not_cuda",
        )
    # the source by the environment, never the engine's words: every user of this device reads a running program's words,
    # and an address can carry a camera's password (the pre-release review's M4; a service's is a file of its own:
    # `_service.SOURCE_FILE_ENV`)
    words, named = _taken(args, "--source")
    env = {MODE_ENV: "offline" if offline else "connected"}
    if device_dir is not None:
        env[DEVICE_DIR_ENV] = str(device_dir)
        env[PROGRAMS_ENV] = str(device_dir.parent / PROGRAMS_DIR)
    if named:
        env[SOURCE_ENV] = named
    return EngineCommand(engine, words, env)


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
    """This device's V4L2 cameras (a Linux + CUDA device's: ``camera:N`` opens ``/dev/videoN``), as the silicon engine's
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
    reconnect: bool = False,
    run_id: str | None = None,
    camera_format: str | None = None,
    settings: str | None = None,
    exit_on_stdin_close: bool = True,
    watchdog: int | None = None,
) -> list[str]:
    """The engine's ``run`` words for a bundle: ``--exit-on-stdin-close`` unless a service runs it (nothing holds its
    stdin there: the service manager starts and stops it). ``watchdog``: end after that many seconds with no frame (a
    service's, unless its settings say: :data:`SERVICE_WATCHDOG_S`)."""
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
    if reconnect:
        args.append("--reconnect")
    if camera_format:
        args += ["--camera-format", camera_format]
    if settings:
        args += ["--settings", settings]
    if watchdog is not None:
        args += ["--watchdog", str(int(watchdog))]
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
        env: Mapping[str, str] | None = None,
        on_line: Callable[[dict[str, Any]], None] | None = None,
        keep_lines: bool | None = None,
    ) -> None:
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
                env=child_environ(env, token=token),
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
        # stderr's first: stdout's reader waits for it once the engine ends, which may be before the next line
        self._err.start()
        self._out.start()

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
    "DEVICE_DIR_ENV",
    "END_GRACE_S",
    "ENGINE_ENV",
    "ENGINE_NAME",
    "LISTEN_ENV",
    "MODE_ENV",
    "SERVICE_WATCHDOG_S",
    "SOURCE_ENV",
    "TOKEN_ENV",
    "BundleReach",
    "EngineCommand",
    "EngineProcess",
    "Reach",
    "cameras",
    "companion_engine",
    "cuda_words",
    "engine_command",
    "engine_for",
    "find_engine",
    "parse_line",
    "query",
    "run_args",
    "version",
]
