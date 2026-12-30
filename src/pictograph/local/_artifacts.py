"""A model's program, fetched for a local bundle: from its capability URL (no API key), checked by its size and SHA-256,
and - a silicon bundle's - unpacked from its ONE ustar into the model's folder.

A ustar is unpacked member by member and only as plain files and folders, each under the folder it is unpacked into:
an absolute path, a ``..``, a link (symbolic or hard), a device or a FIFO refuses the whole archive. Nothing a
member names can land outside the model's folder.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tarfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from pictograph.local._errors import LocalInputError

if TYPE_CHECKING:
    from collections.abc import Callable


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sha256(expected: str, what: str) -> Callable[[Path], None]:
    """A check for a finished download: its SHA-256 is ``expected``, else it is refused (and removed)."""
    want = expected.strip().lower()

    def check(path: Path) -> None:
        got = sha256_of(path)
        if got != want:
            raise LocalInputError(
                f"{what} did not arrive whole: its SHA-256 is {got}, not the {want} the platform named. "
                "Nothing was installed: pull again.",
                code="artifact_mismatch",
            )

    return check


def require_sha256(expected: str | None, what: str) -> Callable[[Path], None]:
    """:func:`check_sha256` for a file the platform must name a SHA-256 for: none (a platform from before it named one
    for every file), or one that is no SHA-256, is refused before a byte is fetched - a pull keeps no file it cannot
    check."""
    found = (expected or "").strip().lower()
    if len(found) != 64 or any(c not in "0123456789abcdef" for c in found):
        raise LocalInputError(
            f"The platform named no SHA-256 for {what}, and Pictograph local keeps no file it cannot check. "
            "Nothing was installed.",
            code="artifact_unchecked",
            fix="Pull again once the platform names one (every graph and program normally has one).",
        )
    return check_sha256(found, what)


def _parts(name: str) -> tuple[str, ...]:
    """A member's path as folder names under the unpacked root; refused when it is absolute or climbs out."""
    if "\x00" in name or "\\" in name:
        raise LocalInputError(
            f"The model's program holds a path that is not allowed: {name!r}.",
            code="unsafe_artifact",
        )
    path = PurePosixPath(name)
    if path.is_absolute():
        raise LocalInputError(
            f"The model's program holds an absolute path: {name!r}.", code="unsafe_artifact"
        )
    parts = tuple(p for p in path.parts if p not in ("", "."))
    if any(p == ".." for p in parts):
        raise LocalInputError(
            f"The model's program climbs out of its folder: {name!r}.", code="unsafe_artifact"
        )
    return parts


#: The most a model's program unpacks to: far past any Core ML program or graph, short of filling a disk.
MAX_UNPACKED_BYTES = 16 << 30


def unpack(archive: Path, into: Path) -> list[str]:
    """Unpack the ustar ``archive`` into ``into`` (made when it is not there): plain files and folders only. Answers
    the files unpacked, as paths under ``into``."""
    into.mkdir(parents=True, exist_ok=True)
    root = into.resolve()
    written: list[str] = []
    unpacked = 0
    try:
        tar = tarfile.open(archive, mode="r:")  # noqa: SIM115 - closed in the finally below
    except (tarfile.TarError, OSError) as e:
        raise LocalInputError(
            f"The model's program is not a tar archive: {e}", code="unsafe_artifact"
        ) from e
    try:
        for member in tar:
            parts = _parts(member.name)
            if not parts:
                continue
            target = root.joinpath(*parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isreg():
                raise LocalInputError(
                    f"The model's program holds a link or a special file ({member.name!r}): refused.",
                    code="unsafe_artifact",
                )
            if member.issparse():
                raise LocalInputError(
                    f"The model's program holds a sparse file ({member.name!r}): refused.",
                    code="unsafe_artifact",
                )
            unpacked += member.size
            if unpacked > MAX_UNPACKED_BYTES:
                raise LocalInputError(
                    f"The model's program unpacks to more than {MAX_UNPACKED_BYTES >> 30} GiB: refused.",
                    code="unsafe_artifact",
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.parent.resolve() != root and root not in target.parent.resolve().parents:
                raise LocalInputError(  # pragma: no cover - no member makes a link, so no folder can lead out
                    f"The model's program leads out of its folder: {member.name!r}.",
                    code="unsafe_artifact",
                )
            if target.is_symlink() or (target.exists() and not target.is_file()):
                raise LocalInputError(
                    f"The model's program names one path twice: {member.name!r}.",
                    code="unsafe_artifact",
                )
            source = tar.extractfile(member)
            if source is None:  # pragma: no cover - a regular member always has its bytes
                raise LocalInputError(f"{member.name!r} could not be read.", code="unsafe_artifact")
            with source, target.open("wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)
            target.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
            written.append("/".join(parts))
    except tarfile.TarError as e:
        raise LocalInputError(
            f"The model's program is not a whole tar archive: {e}", code="unsafe_artifact"
        ) from e
    finally:
        tar.close()
    return written


def link_or_copy_tree(source: Path, target: Path) -> None:
    """``source``'s tree at ``target`` without copying its bytes where the file system allows it (hard links); a
    copy where it does not. ``source`` is left as it is."""

    def link(src: str, dst: str) -> object:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        return dst

    shutil.copytree(source, target, copy_function=link, symlinks=True)


__all__ = ["check_sha256", "link_or_copy_tree", "require_sha256", "sha256_of", "unpack"]
