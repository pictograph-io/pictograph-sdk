"""What a page hands Pictograph local to run - a video or an image dropped on the Run view, or picked with Choose a file,
as on app.pictograph.io - kept on this device so the engine can open it by its path: a browser hands a page a file's
bytes, never its path (``POST /api/local/bundles/{kind}/{name}/media``; pictograph-local's README, "The local UI's API").

- **What it takes is what the bundle's engine opens**, by the file's extension, refused in words before a byte is kept:
  the silicon engine plays what AVFoundation reads (MP4, M4V, MOV) and opens what ImageIO reads (JPEG, PNG, HEIC, TIFF,
  BMP, GIF, WebP); the CUDA engine plays what PRT's decoder reads and opens no image yet.
- **Kept in the home, readable by this user alone**: ``<home>/media/<sha256 prefix>/<its own name>`` - the folder 0700,
  the file 0600, its name its own (the run's source label is the file's name) made safe (no folder, no control
  character). The same bytes handed again are the file already kept, whatever their name.
- **Streamed, never held**: read a mebibyte at a time, hashed as it comes, written to a file of its own and renamed into
  place whole; a page that goes away mid-way leaves nothing behind. A file is refused when it would leave less than
  ``FREE_AFTER`` of the disk free.
- **Let go oldest first**: past ``KEEP`` files or ``BUDGET`` bytes the least recently used go (a file handed again is
  used again), never one a bundle's settings name or a run of this hub opened.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import secrets
import shutil
import time
import unicodedata
from typing import TYPE_CHECKING, Any, Protocol

from pictograph.local._errors import LocalConflictError, LocalInputError

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

#: The home's folder for what pages hand it.
MEDIA_DIR = "media"
#: The largest file a page may hand over (a long 4K video).
MAX_MEDIA = 32 << 30
#: How many files are kept, the least recently used let go first past it.
KEEP = 40
#: How many bytes they may take together.
BUDGET = 20 << 30
#: What a file must leave free on the disk.
FREE_AFTER = 1 << 30
#: A file being written this long ago by a page that never finished is let go.
STALE_INCOMING_S = 3600.0
CHUNK = 1 << 20

#: What each engine opens, by extension: ``{"video": {...}, "image": {...}}``.
OPENS: dict[str, dict[str, frozenset[str]]] = {
    "silicon": {
        "video": frozenset({"mp4", "m4v", "mov"}),
        "image": frozenset(
            {"jpg", "jpeg", "png", "heic", "heif", "tif", "tiff", "bmp", "gif", "webp"}
        ),
    },
    "cuda": {
        "video": frozenset({"mp4", "m4v", "mov", "mkv", "webm", "avi", "ts", "mts"}),
        "image": frozenset(),
    },
}


class Reader(Protocol):
    """What a file is read from: the request's body (a socket's reader), a test's bytes."""

    def read(self, size: int, /) -> bytes: ...


_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def opens(accelerator: str | None) -> dict[str, frozenset[str]]:
    """What the engine of ``accelerator`` opens (the silicon engine's for a bundle that names none)."""
    return OPENS.get(accelerator or "silicon", OPENS["silicon"])


def clean_name(raw: str) -> str:
    """A file's own name made safe to keep: its last part alone, no control character, at most 160 characters with its
    extension kept. :class:`LocalInputError` for a name with nothing left."""
    text = unicodedata.normalize("NFC", raw or "")
    text = _CONTROL.sub("", text.replace("\\", "/")).split("/")[-1].strip().lstrip(".")
    if not text:
        raise LocalInputError(
            "Name the file: its own name, with its extension.", code="invalid_media"
        )
    if len(text) > 160:
        stem, dot, ext = text.rpartition(".")
        text = f"{stem[: 159 - len(ext)]}.{ext}" if dot and len(ext) <= 10 else text[:160]
    return text


def media_kind(name: str, accelerator: str | None) -> str:
    """``video`` or ``image``: what ``name`` is to the engine of ``accelerator``, by its extension.
    :class:`LocalInputError` (``unsupported_media``), saying what that engine opens, for anything else."""
    ext = name.rpartition(".")[2].lower() if "." in name else ""
    found = opens(accelerator)
    for kind in ("video", "image"):
        if ext in found[kind]:
            return kind
    videos = ", ".join(sorted(x.upper() for x in found["video"]))
    images = ", ".join(sorted(x.upper() for x in found["image"]))
    device = "A Mac's engine" if (accelerator or "silicon") == "silicon" else "An NVIDIA engine"
    what = f"videos ({videos}) and images ({images})" if images else f"videos ({videos})"
    raise LocalInputError(f"{device} runs {what}: {name} is neither.", code="unsupported_media")


def media_root(home_root: Path) -> Path:
    root = home_root / MEDIA_DIR
    home_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root.mkdir(mode=0o700, exist_ok=True)
    return root


def store(
    home_root: Path,
    body: Reader,
    size: int,
    name: str,
    *,
    kind: str,
    in_use: Iterable[str] = (),
) -> dict[str, Any]:
    """``size`` bytes read from ``body`` kept as ``name`` (already :func:`clean_name`'d): ``{path, name, kind, bytes,
    sha256, reused}``. :class:`LocalConflictError` (``disk_full``) when the disk would be left too full,
    :class:`LocalInputError` (``incomplete_body``) when fewer bytes came than said."""
    root = media_root(home_root)
    free = shutil.disk_usage(root).free
    if free - size < FREE_AFTER:
        raise LocalConflictError(
            f"This file needs {_gib(size)} and this disk has {_gib(free)} free: make room first.",
            code="disk_full",
        )
    incoming = root / f".incoming-{secrets.token_hex(8)}"
    digest = hashlib.sha256()
    left = size
    try:
        with os.fdopen(os.open(incoming, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
            while left > 0:
                chunk = body.read(min(CHUNK, left))
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                left -= len(chunk)
        if left:
            raise LocalInputError(
                f"The file did not arrive whole ({size - left} of {size} bytes).",
                code="incomplete_body",
            )
        hexdigest = digest.hexdigest()
        folder = root / hexdigest[:24]
        reused = _kept_file(folder)
        if reused is None:
            try:
                folder.mkdir(mode=0o700)
            except FileExistsError:  # the same bytes kept a moment ago by another request
                reused = _kept_file(folder)
        if reused is not None:
            os.utime(folder)  # used again: the newest to keep
            path = reused
        else:
            path = folder / name
            incoming.replace(path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            incoming.unlink()
    prune(root, keep_paths={str(path), *in_use})
    return {
        "path": str(path),
        "name": path.name,
        "kind": kind,
        "bytes": size,
        "sha256": hexdigest,
        "reused": reused is not None,
    }


def prune(
    root: Path, *, keep_paths: Iterable[str], keep: int = KEEP, budget: int = BUDGET
) -> list[Path]:
    """The least recently used of ``root``'s files let go past ``keep`` files or ``budget`` bytes (and a page's file
    never finished, past ``STALE_INCOMING_S``), never one ``keep_paths`` names: the folders let go. Never follows a
    link."""
    named = {os.path.realpath(p) for p in keep_paths if p}
    gone: list[Path] = []
    now = time.time()
    entries: list[tuple[float, Path]] = []
    for entry in root.iterdir():
        if entry.is_symlink():
            continue
        if entry.name.startswith(".incoming-"):
            with contextlib.suppress(OSError):
                if now - entry.stat().st_mtime > STALE_INCOMING_S:
                    entry.unlink()
            continue
        if entry.is_dir() and not entry.name.startswith("."):
            entries.append((entry.stat().st_mtime, entry))
    kept = 0
    held = 0
    for _, folder in sorted(entries, key=lambda e: e[0], reverse=True):
        files = [f for f in folder.iterdir() if f.is_file() and not f.is_symlink()]
        size = sum(f.stat().st_size for f in files)
        if any(os.path.realpath(f) in named for f in files):
            held += size
            continue
        if kept < keep and held + size <= budget:
            kept += 1
            held += size
            continue
        shutil.rmtree(folder, ignore_errors=True)
        gone.append(folder)
    return gone


def _kept_file(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    return next((f for f in sorted(folder.iterdir()) if f.is_file() and not f.is_symlink()), None)


def _gib(n: int) -> str:
    return f"{n / (1 << 30):.1f} GB" if n >= (1 << 30) else f"{max(n, 0) / (1 << 20):.0f} MB"


__all__ = [
    "BUDGET",
    "KEEP",
    "MAX_MEDIA",
    "MEDIA_DIR",
    "OPENS",
    "clean_name",
    "media_kind",
    "opens",
    "prune",
    "store",
]
