"""Pictograph local taken off a device (``pictograph local uninstall``): every service stopped and removed, the Linux +
CUDA engine's images and its plans volume, and, unless the data is kept, the local home - never a folder Pictograph
local did not make (``PICTOGRAPH_LOCAL_HOME`` set to the wrong place must remove nothing). The Python package stays:
``pip uninstall`` is the user's own step."""

from __future__ import annotations

import os
import shutil
from typing import TYPE_CHECKING, Any

from pictograph.local import _engine
from pictograph.local._errors import LocalInputError
from pictograph.local._service import Services

if TYPE_CHECKING:
    from pathlib import Path

    from pictograph.local._store import LocalHome

#: What a local home holds at its top: anything else there and the folder is no home of Pictograph local's.
HOME_ENTRIES = frozenset(
    {
        "config.json",
        "models",
        "deployments",
        "workflows",
        "programs",
        "marks",
        "logs",
        "media",
        "services",
        "engine.json",
        "device",
        ".DS_Store",
    }
)
#: The Linux + CUDA engine's images, every version of them.
CUDA_REPOSITORY = "ghcr.io/pictograph-io/pictograph-local-cuda"


def strangers(root: Path) -> list[str]:
    """What ``root`` holds that Pictograph local never makes (its own files being written aside: ``.<name>.<hex>.tmp``)."""
    if not root.is_dir():
        return []
    return sorted(
        p.name
        for p in root.iterdir()
        if p.name not in HOME_ENTRIES and not (p.name.startswith(".") and p.name.endswith(".tmp"))
    )


def check_removable(root: Path) -> None:
    """:class:`LocalInputError` unless ``root`` is a home of Pictograph local's that may go: never the file system's
    root, the user's home or a folder above it, nor a folder holding anything Pictograph local never made."""
    from pathlib import Path

    resolved = root.expanduser().resolve()
    user_home = Path.home().resolve()
    if resolved == Path(resolved.anchor) or resolved == user_home or resolved in user_home.parents:
        raise LocalInputError(
            f"{root} is no Pictograph local home: it is never removed.", code="not_a_home"
        )
    found = strangers(resolved)
    if found:
        more = " ..." if len(found) > 5 else ""
        raise LocalInputError(
            f"{root} holds {', '.join(found[:5])}{more}, which Pictograph local never made: it is removed only as "
            "a home of its own (PICTOGRAPH_LOCAL_HOME names the home; remove anything else yourself).",
            code="not_a_home",
        )


def uninstall(
    home: LocalHome,
    *,
    keep_data: bool,
    services: Services | None = None,
    docker: str | None = None,
) -> dict[str, Any]:
    """Every service stopped and removed (a service at boot asks an administrator's password; one that cannot be
    removed stops here, before anything else goes), then the CUDA engine's images and its plans volume (where Docker
    is), then the home unless ``keep_data`` - checked removable BEFORE anything changes. What went, said."""
    services = services or Services(home)
    if not keep_data and home.root.exists():
        check_removable(home.root)
    gone: list[dict[str, str]] = []
    for record in services.records():
        kind, name = str(record.get("kind") or ""), str(record.get("name") or "")
        services.uninstall(kind, name)
        gone.append({"kind": kind, "name": name})
    docker = (
        docker
        if docker is not None
        else (os.environ.get(_engine.DOCKER_ENV, "").strip() or shutil.which("docker"))
    )
    images: list[str] = []
    volume: str | None = None
    if docker:
        listed = services.run([docker, "image", "ls", "--format", "{{.ID}}", CUDA_REPOSITORY])
        found = (
            sorted({ln.strip() for ln in listed.stdout.splitlines() if ln.strip()})
            if listed.returncode == 0
            else []
        )
        for image_id in found:
            if services.run([docker, "image", "rm", "-f", image_id]).returncode == 0:
                images.append(image_id)
        plans = _engine.plan_volume()
        if services.run([docker, "volume", "rm", plans]).returncode == 0:
            volume = plans
    removed_home = None
    if not keep_data and home.root.exists():
        shutil.rmtree(home.root)
        removed_home = str(home.root)
    return {"services": gone, "images": images, "plans_volume": volume, "home": removed_home}


__all__ = ["CUDA_REPOSITORY", "HOME_ENTRIES", "check_removable", "strangers", "uninstall"]
