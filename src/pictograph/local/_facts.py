"""This device as the local UI's page about it reads it (the hub's ``GET /api/local/device``): its name, what it is, and
what Pictograph local keeps on it with the room left. Its checks are doctor's (``GET /api/local/device/checks``).
Read here alone: nothing of it leaves the device."""

from __future__ import annotations

import contextlib
import os
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pictograph.local import _captures, _device, _doctor, _engine, _media

if TYPE_CHECKING:
    from pictograph.local._store import LocalHome


def name_of(home: LocalHome) -> str:
    """What this device is called: the name it was enrolled with, else the one an enrollment would give it."""
    with contextlib.suppress(Exception):
        enrolled = _device.read_device(_device.folder(home))
        if enrolled and isinstance(enrolled.get("name"), str) and enrolled["name"].strip():
            return str(enrolled["name"]).strip()
    return _device.default_name()


def memory_bytes() -> int | None:
    """This device's memory."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def gpus() -> list[str]:
    """This device's NVIDIA GPUs by name (``nvidia-smi -L``: ``GPU 0: NVIDIA L4 (UUID: ...)``); none on a Mac, whose chip
    is its GPU."""
    return re.findall(
        r"^GPU \d+: (.+?)(?: \(UUID: .*\))?$", _engine.host_gpus() or "", re.MULTILINE
    )


def folder_bytes(*folders: Path) -> int:
    """What the folders' files hold together; a file with two names counts once, a link not at all."""
    total = 0
    seen: set[tuple[int, int]] = set()
    pending = list(folders)
    while pending:
        try:
            entries = list(os.scandir(pending.pop()))
        except OSError:
            continue  # gone meanwhile (a pull's own folder), or not this user's
        for entry in entries:
            with contextlib.suppress(OSError):
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                    continue
                st = entry.stat(follow_symlinks=False)
                if entry.is_symlink() or (st.st_nlink > 1 and (st.st_dev, st.st_ino) in seen):
                    continue
                if st.st_nlink > 1:
                    seen.add((st.st_dev, st.st_ino))
                total += st.st_size
    return total


def storage(home: LocalHome) -> dict[str, int]:
    """What Pictograph local keeps here - the models (added, in the bundles made of them, made ready), the frames their runs
    saved, the runs' logs, the files handed to a page to run - and what the disk has left."""
    where = home.root
    while not where.exists() and where != where.parent:
        where = where.parent
    disk = shutil.disk_usage(where)
    bundles = [home.kind_dir(k) for k in ("deployment", "workflow")]
    # (captures kept elsewhere, by a link of the person's own, are no part of what this folder holds)
    captures = folder_bytes(
        *(
            found
            for kind in bundles
            for found in kind.glob(f"*/{_captures.CAPTURES_DIR}")
            if found.resolve().is_relative_to(kind.resolve())
        )
    )
    return {
        "bundles_bytes": folder_bytes(*bundles, home.kind_dir("model"), home.programs_dir)
        - captures,
        "captures_bytes": captures,
        "logs_bytes": folder_bytes(home.root / "logs"),
        "media_bytes": folder_bytes(_media.media_root(home.root)),
        "free_bytes": disk.free,
        "total_bytes": disk.total,
    }


def facts(home: LocalHome) -> dict[str, Any]:
    """This device: its name, its platform (``silicon``, ``cuda``, ``jetson``; None where Pictograph local does not run),
    its system, chip, GPUs and memory, and :func:`storage`."""
    found = _doctor.device()
    system = " ".join(str(x) for x in (found["system"], found.get("macos")) if x)
    return {
        "name": name_of(home),
        "platform": _device.this_platform(),
        "system": system,
        "arch": found["arch"],
        "chip": found.get("chip"),
        "gpus": gpus(),
        "memory_bytes": memory_bytes(),
        "home": str(home.root),
        "storage": storage(home),
    }


__all__ = ["facts", "folder_bytes", "gpus", "memory_bytes", "name_of", "storage"]
