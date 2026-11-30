"""What this machine can run: ``pictograph local doctor``, and the hub's accelerators.

Each check is ``{"check", "status", "detail"}``, ``status`` one of ``ok``, ``warn``, ``fail`` or ``info``: the
machine (macOS on Apple silicon, its version, its chip), the engine (found, and what its ``version`` says), camera
access (the engine's ``cameras``: asked, never opened), free disk under the home, whether an API key is configured
(needed only to pull), and CUDA (an NVIDIA GPU and Docker: what a CUDA bundle runs on).
"""

from __future__ import annotations

import functools
import os
import platform
import shutil
import subprocess
from typing import TYPE_CHECKING, Any

from pictograph.local import _engine
from pictograph.local._errors import EngineError, EngineNotFoundError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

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


def machine() -> dict[str, Any]:
    """This machine: its system, macOS version, architecture and chip, and whether it is a Mac with Apple silicon."""
    system = platform.system()
    arch = platform.machine()
    macos = platform.mac_ver()[0] if system == "Darwin" else ""
    return {
        "system": "macOS" if system == "Darwin" else system,
        "macos": macos or None,
        "arch": arch,
        "chip": _chip(),
        "apple_silicon": system == "Darwin" and arch == "arm64",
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
        image = subprocess.run(  # noqa: S603
            [docker, "image", "inspect", facts["image"], "--format", "{{.Id}}"],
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
    if not found["apple_silicon"]:
        apple = {"name": "apple", "available": False, "detail": "Needs a Mac with Apple silicon."}
    elif not engine_found:
        apple = {
            "name": "apple",
            "available": False,
            "detail": f"The engine is not installed: set {_engine.ENGINE_ENV}.",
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
    if found["apple_silicon"]:
        words = ", ".join(
            x for x in (f"macOS {found['macos']}" if found["macos"] else None, found["chip"]) if x
        )
        out.append({"check": "machine", "status": "ok", "detail": f"{words or 'macOS'}, arm64"})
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
    engine: Path | None = None
    try:
        engine = _engine.find_engine()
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
    try:
        free = shutil.disk_usage(_existing(home)).free
        status = "ok" if free >= LOW_DISK else "warn"
        out.append(
            {
                "check": "disk",
                "status": status,
                "detail": f"{free / (1 << 30):.1f} GiB free under {home}",
            }
        )
    except OSError as e:
        out.append({"check": "disk", "status": "warn", "detail": f"{home}: {e}"})
    from pictograph.local._store import LocalHome

    offline = LocalHome(home).offline
    out.append(
        {
            "check": "mode",
            "status": "info",
            "detail": "offline: nothing leaves this machine; the models here run"
            if offline
            else "connected: the platform is reached when you pull or refresh",
        }
    )
    if offline:
        out.append({"check": "api_key", "status": "info", "detail": "not used offline"})
    elif api_key():
        out.append({"check": "api_key", "status": "ok", "detail": "configured (pulls work)"})
    else:
        out.append(
            {
                "check": "api_key",
                "status": "warn",
                "detail": "none: `pictograph login` (only pulls need one; runs are offline)",
            }
        )
    cuda = accelerators(engine is not None)[1]
    out.append({"check": "cuda", "status": "info", "detail": cuda["detail"]})
    return out


__all__ = ["LOW_DISK", "accelerators", "checks", "machine", "machine_accelerator"]
