"""What this machine can run: ``pictograph local doctor``, and the hub's accelerators.

Each check is ``{"check", "status", "detail"}``, ``status`` one of ``ok``, ``warn``, ``fail`` or ``info``: the
machine (macOS on Apple silicon, its version, its chip), the engine (found, and what its ``version`` says), camera
access (the engine's ``cameras``: asked, never opened), free disk under the home, whether an API key is configured
(needed only to pull), and CUDA (an NVIDIA GPU and Docker: what a CUDA bundle runs on).
"""

from __future__ import annotations

import functools
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pictograph.local import _engine
from pictograph.local._errors import EngineError, EngineNotFoundError, EngineUnsupportedError

if TYPE_CHECKING:
    from collections.abc import Callable

    from pictograph.models.local import LocalAccelerator

#: Less free disk than this under the home is worth a warning (a run's log alone may take 10 GiB).
LOW_DISK = 2 << 30


@functools.lru_cache(maxsize=1)
def _chip() -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        done = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = done.stdout.decode("utf-8", "replace").strip()
    return text or None


def _sysctl(name: str) -> str | None:
    try:
        done = subprocess.run(  # noqa: S603 - sysctl at its own path, a key of this module's own
            ["/usr/sbin/sysctl", "-n", name], capture_output=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.decode("utf-8", "replace").strip() or None


@functools.lru_cache(maxsize=1)
def _arm64_hardware() -> bool:
    """Whether this Mac's processor is Apple silicon, whatever this Python runs as (an Intel Python under Rosetta reads
    its own architecture as x86_64; the hardware still says arm64)."""
    return platform.system() == "Darwin" and _sysctl("hw.optional.arm64") == "1"


@functools.lru_cache(maxsize=1)
def _macos() -> str | None:
    """The macOS version as the system names it (``sw_vers``: never the compatibility version a Python built against
    an older SDK reads - 16.0 for macOS 26, or 10.16)."""
    if platform.system() != "Darwin":
        return None
    try:
        done = subprocess.run(
            ["/usr/bin/sw_vers", "-productVersion"], capture_output=True, timeout=5, check=False
        )
        said = done.stdout.decode("utf-8", "replace").strip()
    except (OSError, subprocess.TimeoutExpired):
        said = ""
    return said or platform.mac_ver()[0] or None


def _darwin() -> int | None:
    """The Darwin kernel's major release (25 is macOS 26), read from the kernel itself."""
    if platform.system() != "Darwin":
        return None
    try:
        return int(platform.release().split(".", 1)[0])
    except ValueError:
        return None


def machine() -> dict[str, Any]:
    """This machine: its system, macOS version (and its kernel's release), architecture and chip, whether it is a Mac
    with Apple silicon, and whether this Python runs as Intel code on one (Rosetta)."""
    system = platform.system()
    arch = platform.machine()
    darwin = system == "Darwin"
    return {
        "system": "macOS" if darwin else system,
        "macos": _macos() if darwin else None,
        "darwin": _darwin(),
        "arch": arch,
        "chip": _chip(),
        "apple_silicon": darwin and arch == "arm64",
        "rosetta": darwin and arch == "x86_64" and _arm64_hardware(),
        "jetson": _engine.jetson_release(),
    }


def cuda_present() -> bool:
    """An NVIDIA GPU - a discrete one (its driver's ``nvidia-smi``) or a Jetson's - and Docker: what a CUDA bundle
    runs on."""
    docker = os.environ.get(_engine.DOCKER_ENV, "").strip() or shutil.which("docker")
    gpu = shutil.which("nvidia-smi") is not None or _engine.jetson_release() is not None
    return gpu and bool(docker)


def _docker_facts() -> dict[str, Any]:
    """What Docker says of the CUDA engine here: whether it has the NVIDIA runtime (the Container Toolkit) and whether
    the engine's image is on this machine. Each None when Docker cannot be asked."""
    docker = os.environ.get(_engine.DOCKER_ENV, "").strip() or shutil.which("docker")
    facts: dict[str, Any] = {
        "nvidia_runtime": None,
        "image_here": None,
        "image": _engine.cuda_image(),
    }
    if not docker:
        return facts
    try:
        runtimes = subprocess.run(  # noqa: S603 - Docker, found as every run finds it
            [docker, "info", "--format", "{{json .Runtimes}}"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if runtimes.returncode == 0:
            facts["nvidia_runtime"] = "nvidia" in runtimes.stdout
        from pictograph.local._engine_image import runnable_image

        # the pin, or the image an import verified where Docker kept no digest for it
        runs = runnable_image(docker)
        image = subprocess.run(  # noqa: S603
            [docker, "image", "inspect", runs, "--format", "{{.Id}}"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        facts["image_here"] = image.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        pass
    return facts


def machine_accelerator() -> LocalAccelerator | None:
    """The accelerator this machine runs a bundle on: ``apple`` on a Mac with Apple silicon, ``cuda`` where an NVIDIA
    GPU and Docker are; None for a machine with neither (a bundle pulled for another names its own)."""
    if machine()["apple_silicon"]:
        return "apple"
    if cuda_present():
        return "cuda"
    return None


def accelerators(engine_found: bool) -> list[dict[str, Any]]:
    """The accelerators Pictograph local knows, each ``{name, available, detail}``."""
    found = machine()
    problem = _engine.apple_problem()
    if problem is not None:
        reason, fix = problem
        apple = {"name": "apple", "available": False, "detail": reason, "fix": fix}
    elif not found["apple_silicon"]:
        apple = {"name": "apple", "available": False, "detail": "Needs a Mac with Apple silicon."}
    elif not engine_found:
        apple = {
            "name": "apple",
            "available": False,
            "detail": "Pictograph local's engine is not installed.",
            "fix": f"pip install '{_engine.engine_requirement()}'",
        }
    else:
        words = ", ".join(
            x for x in (found["chip"], f"macOS {found['macos']}" if found["macos"] else None) if x
        )
        apple = {"name": "apple", "available": True, "detail": words or "Apple silicon"}
    if cuda_present():
        jetson = found.get("jetson")
        gpu = f"A Jetson (L4T {jetson})" if jetson else "An NVIDIA GPU"
        facts = _docker_facts()
        notes = [f"the CUDA engine's image: {facts['image']}"]
        if facts["nvidia_runtime"] is False:
            notes.append("Docker has no NVIDIA runtime: install the NVIDIA Container Toolkit")
        if facts["image_here"] is False:
            notes.append(f"not on this machine yet: docker pull {facts['image']}")
        cuda = {
            "name": "cuda",
            "available": facts["nvidia_runtime"] is not False,
            "detail": f"{gpu} and Docker ({'; '.join(notes)}).",
        }
    else:
        cuda = {
            "name": "cuda",
            "available": False,
            "detail": "Needs an NVIDIA GPU (or a Jetson) and Docker.",
        }
    return [apple, cuda]


def _existing(path: Path) -> Path:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def checks(home: Path, *, api_key: Callable[[], bool]) -> list[dict[str, Any]]:
    """Every check, in order."""
    out: list[dict[str, Any]] = []
    found = machine()
    problem = _engine.apple_problem()
    words = ", ".join(
        x
        for x in (f"macOS {found['macos']}" if found.get("macos") else None, found.get("chip"))
        if x
    )
    if found["apple_silicon"] and problem is None:
        out.append({"check": "machine", "status": "ok", "detail": f"{words or 'macOS'}, arm64"})
    elif problem is not None:
        reason, fix = problem
        why = " ".join(x for x in (f"{words}:" if words else None, reason, fix) if x)
        out.append({"check": "machine", "status": "fail", "detail": why})
    elif cuda_present():
        out.append(
            {
                "check": "machine",
                "status": "ok",
                "detail": f"{found['system']} on {found['arch']}, an NVIDIA GPU and Docker (CUDA bundles)",
            }
        )
    else:
        out.append(
            {
                "check": "machine",
                "status": "fail",
                "detail": f"{found['system']} on {found['arch']}: Pictograph local runs on a Mac with Apple silicon "
                "or on an NVIDIA GPU with Docker.",
            }
        )
    if not found["apple_silicon"] and cuda_present():
        from pictograph.local._store import LocalHome

        out.extend(_cuda_engine_rows(LocalHome(home).offline))
        return out + _tail_rows(home, api_key=api_key, apple_engine=False)
    engine: Path | None = None
    try:
        engine = _engine.find_engine()
    except EngineUnsupportedError:
        out.append(
            {
                "check": "engine",
                "status": "info",
                "detail": "Not checked: this Mac cannot run it (above).",
            }
        )
    except EngineNotFoundError as e:
        out.append(
            {"check": "engine", "status": "fail", "detail": f"{e.message} {e.fix or ''}".strip()}
        )
    if engine is not None:
        try:
            said = _engine.version(engine)
            words = " ".join(str(x) for x in (said.get("engine"), said.get("version")) if x)
            missing = [str(x) for x in said.get("missing") or []]
            out.append(
                {
                    "check": "engine",
                    "status": "fail" if missing else "ok",
                    "detail": (
                        f"{engine} is without its resources ({', '.join(missing)}): keep it with the files "
                        "it was built with"
                        if missing
                        else f"{words or 'found'} ({said.get('accelerator') or 'apple'}) at {engine}"
                    ),
                }
            )
        except EngineError as e:
            out.append(
                {
                    "check": "engine",
                    "status": "fail",
                    "detail": f"{engine} did not answer: {e.message}",
                }
            )
            engine = None
    if engine is not None:
        try:
            said = _engine.cameras(engine)
            access = str(said.get("access") or "unknown")
            count = len(said.get("cameras") or [])
            status = "ok" if access == "authorized" else "warn"
            detail = {
                "authorized": "allowed",
                "not_determined": "not asked yet: macOS asks the first time a camera is opened",
                "denied": "off for this terminal: System Settings > Privacy & Security > Camera",
                "restricted": "restricted on this Mac",
            }.get(access, access)
            out.append(
                {
                    "check": "camera",
                    "status": status,
                    "detail": f"{detail}; {count} camera{'' if count == 1 else 's'}",
                }
            )
        except EngineError as e:
            out.append({"check": "camera", "status": "warn", "detail": e.message})
    else:
        out.append(
            {
                "check": "camera",
                "status": "info",
                "detail": "Asked through the engine: install it first.",
            }
        )
    return out + _tail_rows(home, api_key=api_key, apple_engine=engine is not None)


def _tail_rows(
    home: Path, *, api_key: Callable[[], bool], apple_engine: bool
) -> list[dict[str, Any]]:
    """The rows every machine ends with: its free disk, its mode, its API key and the CUDA accelerator."""
    rows: list[dict[str, Any]] = []
    try:
        free = shutil.disk_usage(_existing(home)).free
        status = "ok" if free >= LOW_DISK else "warn"
        rows.append(
            {
                "check": "disk",
                "status": status,
                "detail": f"{free / (1 << 30):.1f} GiB free under {home}",
            }
        )
    except OSError as e:
        rows.append({"check": "disk", "status": "warn", "detail": f"{home}: {e}"})
    from pictograph.local._store import LocalHome

    offline = LocalHome(home).offline
    rows.append(
        {
            "check": "mode",
            "status": "info",
            "detail": "offline: nothing leaves this machine; the models here run"
            if offline
            else "connected: the platform is reached when you pull or refresh",
        }
    )
    rows.extend(_services_rows(home))
    if offline:
        rows.append({"check": "api_key", "status": "info", "detail": "not used offline"})
    elif api_key():
        rows.append({"check": "api_key", "status": "ok", "detail": "configured (pulls work)"})
    else:
        rows.append(
            {
                "check": "api_key",
                "status": "warn",
                "detail": "none: `pictograph login` (only pulls need one; runs are offline)",
            }
        )
    cuda = accelerators(apple_engine)[1]
    rows.append({"check": "cuda", "status": "info", "detail": cuda["detail"]})
    return rows


def _services_rows(home: Path) -> list[dict[str, Any]]:
    """This home's services (none: no row). A Linux + CUDA one on an engine image other than this SDK's is said with its
    fix: its unit names the image it was started with, so an upgrade of the SDK moves none of them."""
    from pictograph.local._service import Services, image_of
    from pictograph.local._store import LocalHome

    records = Services(LocalHome(home)).records()
    if not records:
        return []
    current = _engine.cuda_image()
    stale = [(r, image_of(r)) for r in records if image_of(r) not in (None, current)]
    if not stale:
        count = len(records)
        return [
            {
                "check": "services",
                "status": "ok",
                "detail": f"{count} service{'' if count == 1 else 's'}",
            }
        ]
    named = "; ".join(f"{r.get('name')} on {image}" for r, image in stale)
    return [
        {
            "check": "services",
            "status": "warn",
            "detail": f"{named}: an engine image other than this SDK's ({current}). `pictograph local restart` starts "
            "every service again on this SDK's engine.",
        }
    ]


def _video_devices() -> list[str]:
    """The V4L2 capture devices this Linux machine has (``/dev/video*``)."""
    return sorted(str(d) for d in Path("/dev").glob("video*"))


def _cuda_image_version(image: str) -> dict[str, Any] | None:
    """What the CUDA engine's image says it is (its ``version`` line), run once with no network; None when it cannot
    say."""
    docker = os.environ.get(_engine.DOCKER_ENV, "").strip() or shutil.which("docker")
    if not docker:
        return None
    try:
        ran = subprocess.run(  # noqa: S603 - Docker, found as every run finds it
            [docker, "run", "--rm", "--network", "none", image, "version"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in reversed(ran.stdout.splitlines()):
        try:
            said = json.loads(line)
        except ValueError:
            continue
        if isinstance(said, dict) and said.get("type") == "version":
            return said
    return None


#: NVDEC's library, which a discrete GPU's video decoding needs: the NVIDIA container toolkit mounts the host's copy under
#: the video capability. The engine image carries no software decoder (no x264, x265 or FFmpeg), so without it no video plays: PRT
#: says only that GStreamer "is missing a plug-in" (2026-12-04, a cloud image whose driver lacked it).
NVDEC_LIBRARY = "libnvcuvid.so.1"
#: NVENC's library, which the live view's encoder needs (a headless run encodes nothing).
NVENC_LIBRARY = "libnvidia-encode.so.1"
_LIBRARY_DIRS = ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/usr/local/nvidia/lib64")


def _nvdec_present() -> bool | None:
    """Whether the host's NVIDIA driver carries NVDEC's library (``libnvcuvid.so.1``): True, False, or None when this
    machine cannot say (no ``ldconfig``)."""
    return _library_present(NVDEC_LIBRARY)


def _nvenc_present() -> bool | None:
    """Whether the host's NVIDIA driver carries NVENC's library (``libnvidia-encode.so.1``), as ``_nvdec_present``."""
    return _library_present(NVENC_LIBRARY)


def _library_present(name: str) -> bool | None:
    """Whether a library is in the usual library folders or the linker's cache: True, False, or None (no ldconfig)."""
    if any((Path(d) / name).exists() for d in _LIBRARY_DIRS):
        return True
    ldconfig = shutil.which("ldconfig") or next(
        (p for p in ("/sbin/ldconfig", "/usr/sbin/ldconfig") if Path(p).exists()), None
    )
    if ldconfig is None:
        return None
    try:
        listed = subprocess.run(  # noqa: S603 - ldconfig at its resolved path, a fixed argument
            [ldconfig, "-p"], capture_output=True, text=True, timeout=10, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return name in listed


def _cuda_engine_rows(offline: bool) -> list[dict[str, Any]]:
    """The engine and camera rows where the engine is the CUDA image: the NVIDIA runtime Docker needs, the image (here,
    and what it says it is - or pulled on the first run), and the cameras this machine has."""
    facts = _docker_facts()
    image = str(facts["image"])
    rows: list[dict[str, Any]] = []
    if facts["nvidia_runtime"] is False:
        rows.append(
            {
                "check": "engine",
                "status": "fail",
                "detail": "Docker has no NVIDIA runtime: install the NVIDIA Container Toolkit, then "
                "`sudo nvidia-ctk runtime configure --runtime=docker` and restart Docker.",
            }
        )
    elif facts["image_here"]:
        said = _cuda_image_version(image)
        if said is None:
            rows.append(
                {
                    "check": "engine",
                    "status": "fail",
                    "detail": f"{image} is here but did not say its version.",
                }
            )
        else:
            words = " ".join(str(x) for x in (said.get("engine"), said.get("version")) if x)
            rows.append(
                {
                    "check": "engine",
                    "status": "ok",
                    "detail": f"{words or 'found'} ({said.get('accelerator') or 'cuda'}) in {image}",
                }
            )
    elif offline:
        rows.append(
            {
                "check": "engine",
                "status": "warn",
                "detail": f"{image} is not on this machine, and offline nothing is pulled: "
                f"`docker pull {image}` while connected, or `pictograph local engine import FILE` (a connected "
                "machine's `pictograph local engine export`).",
            }
        )
    else:
        rows.append(
            {
                "check": "engine",
                "status": "info",
                "detail": f"{image} is pulled on the first run (about 10 GB, once).",
            }
        )
    # A Jetson decodes through V4L2 (its own nvv4l2decoder path), never libnvcuvid.
    nvdec = None if _engine.jetson_release() is not None else _nvdec_present()
    if nvdec is not None:
        rows.append(
            {
                "check": "decoder",
                "status": "ok" if nvdec else "fail",
                "detail": "NVDEC's library is here: video decodes on the GPU"
                if nvdec
                else "NVIDIA's video decoder library (libnvcuvid.so.1) is missing, and the engine decodes video on the "
                "GPU alone: install your driver's libnvidia-decode package (libnvidia-decode-580 or "
                "libnvidia-decode-580-server, named as its other packages are; a full driver install carries it), and "
                "reboot if that upgrades the driver.",
            }
        )
    nvenc = None if _engine.jetson_release() is not None else _nvenc_present()
    if nvenc is not None:
        rows.append(
            {
                "check": "encoder",
                "status": "ok" if nvenc else "warn",
                "detail": "NVENC's library is here: the live view encodes on the GPU"
                if nvenc
                else "NVIDIA's video encoder library (libnvidia-encode.so.1) is missing: headless runs work, but the "
                "local UI's live view encodes on the GPU alone. Install your driver's libnvidia-encode package (named as "
                "its other packages are), and reboot if that upgrades the driver.",
            }
        )
    devices = _video_devices()
    rows.append(
        {
            "check": "camera",
            "status": "ok" if devices else "info",
            "detail": f"{len(devices)} video device{'' if len(devices) == 1 else 's'} ({', '.join(devices)})"
            if devices
            else "no video device: a video file or an rtsp:// stream runs too",
        }
    )
    return rows


__all__ = ["LOW_DISK", "accelerators", "checks", "machine", "machine_accelerator"]
