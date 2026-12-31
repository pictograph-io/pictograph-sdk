"""A local bundle carried to a device with no network: ``pictograph local deployments export NAME --output FILE`` and
``pictograph local deployments import FILE`` (and the workflows twins).

One archive (a tar), its manifest first::

    pictograph-bundle.json   {"format": 1, "type": "pictograph-local-bundle", "kind", "name", "version" (its local
                             version), "bundle_version", "accelerator", "precision", "source", "pulled_at", "made_at",
                             "exported_at", "sdk": {"version"}, "engine": what runs it (the engine package this SDK pins
                             on macOS + Apple silicon; the image, by tag and digest, on Linux + CUDA), "files": [{"path",
                             "bytes", "sha256"}, ...] - every file below}
    bundle/...               the version as pulled: its bundle.json, spec, configs, look, watermark, each model's program
                             or graph

What an engine makes where it runs (a compiled Core ML program, ``model.mlmodelc``; its ``proof.json``) is never carried:
the device it lands on compiles and proves each program itself, as a pull's prepare does. Never carried either: the
bundle's settings, secrets, outputs or logs - an archive is the bundle as the platform made it.

An import reads the manifest, then every member into a hidden folder - each a regular file the manifest names, its size
and SHA-256 checked as it is written (a link, a device, a path out of its folder, a file the manifest does not name, or
one it names and the archive lacks, refuses the whole archive) - and only then keeps it, as a pull does: a new version of
the bundle, prepared, switched to, its settings kept (pictograph.local._versions). It sends nothing anywhere: an
air-gapped device imports offline.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from pictograph._version import __version__
from pictograph.local._bundle import (
    BUNDLE_VERSION,
    KINDS,
    Bundle,
    check_name,
    inside,
    read_json,
    write_json,
)
from pictograph.local._errors import LocalInputError
from pictograph.local._store import silicon_named
from pictograph.local._versions import LEGACY_FOLDER, Versions, check_keep, keep_version, staging

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pictograph.local._service import Services
    from pictograph.local._store import LocalHome
    from pictograph.local._versions import Switched

MANIFEST = "pictograph-bundle.json"
ROOT = "bundle"
FORMAT = 1
TYPE = "pictograph-local-bundle"
#: What an engine makes where it runs, never carried: a compiled Core ML program (a folder) and its proof.
ENGINE_MADE = frozenset({"model.mlmodelc", "proof.json", ".DS_Store"})
#: The most an archive's manifest may be, and the most files and bytes it may name.
MAX_MANIFEST = 16 << 20
MAX_FILES = 100_000
MAX_BYTES = 256 << 30
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_CHUNK = 1 << 20


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _carried(relative: PurePosixPath) -> bool:
    return not any(part in ENGINE_MADE for part in relative.parts)


def _version_files(
    versions: Versions, entry: dict[str, Any]
) -> tuple[dict[str, Any], list[tuple[str, Path]]]:
    """A version's own manifest and every file it carries, each ``(its path in the bundle, where it is)``."""
    manifest = versions.manifest_of(entry)
    root = versions.folder_of(entry)
    files: list[tuple[str, Path]] = []
    if str(entry.get("folder") or LEGACY_FOLDER) != LEGACY_FOLDER:
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                raise LocalInputError(
                    f"{path} is a link: a version holds none.", code="unreadable_bundle"
                )
            relative = PurePosixPath(path.relative_to(root).as_posix())
            if path.is_file() and _carried(relative) and relative.as_posix() != "bundle.json":
                files.append((relative.as_posix(), path))
        return manifest, files
    # the version from before versions: the files its manifest names, and each model's folder
    named = [
        str(manifest.get(k) or d) for k, d in (("spec", "spec.json"), ("configs", "configs.json"))
    ]
    named.append(str(manifest.get("visualization") or "visualization.json"))
    mark = manifest.get("mark")
    if isinstance(mark, dict) and isinstance(mark.get("file"), str):
        named.append(mark["file"])
    # each name confined to the bundle's folder (`inside`: no absolute path, no `..`, no link out): a bundle carried in
    # from elsewhere could name any file of this device, which an export would then hand on (the review's I7)
    base = root.resolve()
    for name in named:
        path = inside(root, name)
        if path.is_file():
            files.append((PurePosixPath(name).as_posix(), path))
    for model in manifest.get("models") or []:
        folder = model.get("dir") if isinstance(model, dict) else None
        if not isinstance(folder, str):
            continue
        for path in sorted(inside(root, folder).rglob("*")):
            relative = PurePosixPath(path.relative_to(base).as_posix())
            if path.is_file() and not path.is_symlink() and _carried(relative):
                files.append((relative.as_posix(), path))
    return manifest, files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def engine_requirement(accelerator: str) -> dict[str, Any]:
    """What runs a bundle of ``accelerator``, as this SDK pins it."""
    from pictograph.local import _engine

    if accelerator == "cuda":
        return {
            "accelerator": "cuda",
            "platform": "Linux + CUDA",
            "requires": "an NVIDIA GPU, Docker and the NVIDIA Container Toolkit",
            "image": _engine.cuda_image(),
        }
    return {
        "accelerator": "silicon",
        "platform": "macOS + Apple silicon",
        "requires": f"macOS {_engine.SILICON_MIN_MACOS} or later on Apple silicon",
        "package": _engine.engine_requirement(),
    }


def export_bundle(
    home: LocalHome, kind: str, name: str, output: Path, *, version: str | None = None
) -> dict[str, Any]:
    """The bundle's version (``version``, else the one it runs) written to ``output`` as one archive: its manifest
    first, every file's SHA-256 in it. Written whole or not at all (a hidden file renamed over ``output``), readable by
    this user alone. Answers the manifest, its file list left out, with where it went and its size."""
    bundle = home.bundle(kind, name)
    versions = Versions(bundle.dir, kind)
    state = versions.state()
    entry = versions.entry(state, version.strip() if version else str(state.get("current")))
    manifest, files = _version_files(versions, entry)
    own = {k: v for k, v in manifest.items() if k != "local_version"}
    own_bytes = (json.dumps(own, indent=2, sort_keys=True) + "\n").encode("utf-8")
    listed: list[dict[str, Any]] = [
        {
            "path": "bundle.json",
            "bytes": len(own_bytes),
            "sha256": hashlib.sha256(own_bytes).hexdigest(),
        }
    ]
    listed += [
        {"path": rel, "bytes": path.stat().st_size, "sha256": _sha256(path)} for rel, path in files
    ]
    head = {
        "format": FORMAT,
        "type": TYPE,
        "kind": kind,
        "name": bundle.name,
        "version": entry["id"],
        "bundle_version": manifest.get("version", BUNDLE_VERSION),
        "accelerator": manifest.get("accelerator") or "silicon",
        "precision": manifest.get("precision"),
        "source": manifest.get("source"),
        "pulled_at": manifest.get("pulled_at"),
        "made_at": manifest.get("made_at"),
        "exported_at": _now(),
        "sdk": {"version": __version__},
        "engine": engine_requirement(str(manifest.get("accelerator") or "silicon")),
        "files": listed,
    }
    head_bytes = (json.dumps(head, indent=2, sort_keys=True) + "\n").encode("utf-8")
    output = output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_name(f".{output.name}.part")
    try:
        fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with (
            os.fdopen(fd, "wb") as raw,
            tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar,
        ):
            _add_bytes(tar, MANIFEST, head_bytes)
            _add_bytes(tar, f"{ROOT}/bundle.json", own_bytes)
            for (rel, path), meta in zip(files, listed[1:], strict=True):
                info = tarfile.TarInfo(f"{ROOT}/{rel}")
                info.size = int(meta["bytes"])
                info.mode = 0o600
                info.mtime = int(path.stat().st_mtime)
                with path.open("rb") as f:
                    tar.addfile(info, f)
        part.replace(output)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return {
        **{k: v for k, v in head.items() if k != "files"},
        "files": len(listed),
        "bytes": sum(int(str(f["bytes"])) for f in listed),
        "output": str(output),
        "size": output.stat().st_size,
    }


def _add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o600
    info.mtime = int(_dt.datetime.now(_dt.timezone.utc).timestamp())
    tar.addfile(info, io.BytesIO(data))


def _refuse(message: str) -> LocalInputError:
    return LocalInputError(f"{message} Nothing was installed.", code="unreadable_archive")


def _safe_path(text: Any) -> str:
    """A file's path in the bundle as an archive names it: relative, plain, inside its folder."""
    if not isinstance(text, str) or not text or "\x00" in text or "\\" in text:
        raise _refuse(f"The archive names a path that is not allowed: {text!r}.")
    path = PurePosixPath(text)
    if path.is_absolute() or any(p in ("", ".", "..") for p in text.split("/")):
        raise _refuse(f"The archive names a path out of its folder: {text!r}.")
    return path.as_posix()


def read_manifest(tar: tarfile.TarFile) -> tuple[dict[str, Any], Iterator[tarfile.TarInfo]]:
    """The archive's manifest - its first member - checked, and the members after it."""
    members = iter(tar)
    first = next(members, None)
    if first is None or first.name != MANIFEST or not first.isreg():
        raise _refuse(f"This is no Pictograph local bundle: the first file is not {MANIFEST}.")
    if first.size > MAX_MANIFEST:
        raise _refuse("The archive's manifest is too large to be one.")
    raw = tar.extractfile(first)
    try:
        head = json.loads(raw.read() if raw is not None else b"")
    except ValueError as e:
        raise _refuse(f"The archive's manifest is not JSON: {e}.") from e
    if not isinstance(head, dict) or head.get("type") != TYPE:
        raise _refuse("This is no Pictograph local bundle's archive.")
    if head.get("format") != FORMAT:
        raise LocalInputError(
            f"This archive is format {head.get('format')!r}, newer than this pictograph: update pictograph.",
            code="archive_version",
        )
    if head.get("kind") not in KINDS:
        raise _refuse(
            f"The archive holds a {head.get('kind')!r}, neither a deployment nor a workflow."
        )
    if head.get("bundle_version") != BUNDLE_VERSION:
        raise LocalInputError(
            f"The archive's bundle is version {head.get('bundle_version')!r}, newer than this pictograph: update "
            "pictograph.",
            code="bundle_version",
        )
    # an export of SDK 1.69.246 or before names the macOS + Apple silicon engine `apple`: read as `silicon`, the one
    # word every engine takes (the home's own migration is `LocalHome.migrate`)
    silicon_named(head)
    if head.get("accelerator") not in ("silicon", "cuda"):
        raise _refuse(
            f"The archive's bundle is for {head.get('accelerator')!r}, which this pictograph does not know."
        )
    files = head.get("files")
    if not isinstance(files, list) or not files or len(files) > MAX_FILES:
        raise _refuse("The archive's manifest names no files (or more than any bundle holds).")
    seen: set[str] = set()
    total = 0
    for f in files:
        if not isinstance(f, dict):
            raise _refuse("The archive's manifest names a file that is not allowed.")
        path = _safe_path(f.get("path"))
        size, sha = f.get("bytes"), f.get("sha256")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise _refuse(f"The archive's manifest gives {path} no size.")
        if not isinstance(sha, str) or not _HEX64.match(sha):
            raise _refuse(f"The archive's manifest gives {path} no SHA-256.")
        if path in seen:
            raise _refuse(f"The archive's manifest names {path} twice.")
        seen.add(path)
        total += size
    if "bundle.json" not in seen:
        raise _refuse("The archive's manifest names no bundle.json.")
    if total > MAX_BYTES:
        raise _refuse("The archive's files add up to more than any bundle holds.")
    return head, members


def _unpack(
    members: Iterator[tarfile.TarInfo], tar: tarfile.TarFile, head: dict[str, Any], into: Path
) -> None:
    """Every member after the manifest written under ``into``, checked against it as it is written."""
    wanted = {str(f["path"]): f for f in head["files"]}
    done: set[str] = set()
    root = into.resolve()
    for member in members:
        if not member.name.startswith(f"{ROOT}/"):
            raise _refuse(f"The archive holds {member.name!r}, which no bundle holds.")
        rel = _safe_path(member.name[len(ROOT) + 1 :].rstrip("/"))
        if member.isdir():
            continue
        if not member.isreg() or member.issparse():
            raise _refuse(f"The archive holds a link or a special file ({member.name!r}): refused.")
        meta = wanted.get(rel)
        if meta is None:
            raise _refuse(f"The archive holds {rel}, which its manifest does not name.")
        if rel in done:
            raise _refuse(f"The archive holds {rel} twice.")
        if member.size != meta["bytes"]:
            raise _refuse(
                f"{rel} is {member.size} bytes in the archive, not the {meta['bytes']} its manifest says."
            )
        target = root.joinpath(*rel.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        if root not in target.parent.resolve().parents and target.parent.resolve() != root:
            raise _refuse(
                f"{rel} leads out of the bundle's folder."
            )  # pragma: no cover - no member makes a link
        source = tar.extractfile(member)
        if source is None:  # pragma: no cover - a regular member always has its bytes
            raise _refuse(f"{rel} could not be read.")
        digest = hashlib.sha256()
        with source, target.open("xb") as out:
            while chunk := source.read(_CHUNK):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != meta["sha256"]:
            raise _refuse(
                f"{rel} did not arrive whole: its SHA-256 is {digest.hexdigest()}, not the {meta['sha256']} the "
                "archive's manifest names."
            )
        done.add(rel)
    missing = sorted(set(wanted) - done)
    if missing:
        raise _refuse(
            f"The archive lacks {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}, which its "
            "manifest names."
        )


def import_bundle(
    home: LocalHome,
    archive: Path,
    *,
    kind: str,
    name: str | None = None,
    keep: int | None = None,
    prepare: Callable[[Bundle], Any] | None = None,
    services: Services | None = None,
    on_switched: Callable[[Switched], Any] | None = None,
) -> tuple[Bundle, dict[str, Any]]:
    """``archive`` (an export) kept as the newest version of the local bundle ``name`` (default: the archive's), every
    file's SHA-256 checked before anything is kept; prepared, switched to and its older versions past ``keep`` removed,
    as a pull does. Offline too: nothing is sent anywhere. Answers the bundle and the archive's manifest (its file list
    left out)."""
    from pictograph.local._pull import check_name_free

    keep = check_keep(keep)
    path = archive.expanduser()
    try:
        tar = tarfile.open(path, mode="r:*")  # noqa: SIM115 - closed in the finally below
    except (OSError, tarfile.TarError) as e:
        raise _refuse(f"{path} cannot be read as an archive: {e}.") from e
    staged: Path | None = None
    try:
        head, members = read_manifest(tar)
        if head["kind"] != kind:
            raise LocalInputError(
                f"{path} holds a {head['kind']}: `pictograph local {head['kind']}s import` brings it in.",
                code="bundle_kind",
            )
        local = check_name(name) if name else check_name(str(head.get("name") or ""))
        named_source = head.get("source")
        source: dict[str, Any] = named_source if isinstance(named_source, dict) else {}
        check_name_free(home, kind, local, source)
        staged = staging(home, kind, local)
        _unpack(members, tar, head, staged)
        manifest = read_json(staged / "bundle.json")
        if not isinstance(manifest, dict) or manifest.get("kind") != kind:
            raise _refuse("The archive's bundle.json is not a bundle of its kind.")
        manifest.pop("local_version", None)
        silicon_named(manifest)  # an old export's bundle.json: kept saying `silicon`
        manifest.update(name=local, imported_at=_now())
        write_json(staged / "bundle.json", manifest)
        Bundle.load(staged, kind)  # every path it names inside its folder, or refused
    except BaseException:
        tar.close()
        if staged is not None:
            shutil.rmtree(staged, ignore_errors=True)
        raise
    tar.close()
    try:
        switched = keep_version(
            home,
            kind,
            local,
            staged,
            how="import",
            keep=keep,
            prepare=prepare,
            services=services,
            on_switched=on_switched,
        )
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return switched.bundle, {k: v for k, v in head.items() if k != "files"}


def engine_notes(head: dict[str, Any]) -> list[str]:
    """What differs between the engine an archive was exported for and the one this pictograph runs, in words (never a
    refusal: the bundle's format is what a run needs)."""
    named = head.get("engine")
    theirs: dict[str, Any] = named if isinstance(named, dict) else {}
    ours = engine_requirement(str(head.get("accelerator") or "silicon"))
    notes: list[str] = []
    for key in ("package", "image"):
        if theirs.get(key) and ours.get(key) and theirs[key] != ours[key]:
            notes.append(
                f"The bundle was exported beside {theirs[key]}; this pictograph runs {ours[key]} (the bundle's format is the "
                "same)."
            )
    return notes


__all__ = [
    "ENGINE_MADE",
    "MANIFEST",
    "engine_notes",
    "engine_requirement",
    "export_bundle",
    "import_bundle",
    "read_manifest",
]
