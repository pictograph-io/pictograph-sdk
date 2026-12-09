"""The Linux + CUDA engine's image carried to a machine with no network: ``pictograph local engine export --output FILE``
and ``pictograph local engine import FILE``.

The SDK pins the image by tag AND digest (``_engine.CUDA_IMAGE_DEFAULT``), and with it the digest of the image's config
(``CUDA_IMAGE_CONFIG``: what the pinned manifest names - it holds every layer's digest, so it IS the image). An export
is ``docker save`` of the pinned image, only once ``docker image inspect`` finds that digest here and its tag on the
same image; the archive it wrote is then read back and refused unless it holds the pinned config. An import reads the
archive BEFORE Docker does - its config blob's bytes hashed, refused unless it is the pinned config - then ``docker
load`` (Docker checks each layer against that config as it loads), then the loaded image's layers checked once more
against the config's. It sends nothing anywhere.

A Docker whose image store keeps a registry's digest only for an image it pulled (the classic store) loads the image
without its digest, so the pinned ``tag@digest`` names nothing there: the import records the image it verified
(``<home>/engine.json``) and a run of the pinned image takes that one by its id (:func:`runnable_image`), its layers
checked again. A store that keeps the digest (containerd's, Docker 29's default) runs it by its pin as ever.

The macOS + Apple silicon engine is a Python wheel: carried as one (``pip download`` where there is a network, ``pip
install --no-index --find-links`` where there is none).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import subprocess
import tarfile
from typing import TYPE_CHECKING, Any

from pictograph.local import _engine
from pictograph.local._bundle import read_json, write_json
from pictograph.local._errors import EngineError, EngineNotFoundError, LocalInputError

if TYPE_CHECKING:
    from pathlib import Path

    from pictograph.local._store import LocalHome

#: The pinned image's config digest - what its manifest (``CUDA_IMAGE_DEFAULT``'s digest) names, read from the
#: registry: an image release is a new image, its digest and this one, in ONE commit (local rule 18).
CUDA_IMAGE_CONFIG = "sha256:de850359c2c5f786f7399070248e4a3898dfdeb31db5c70606fd897de4e71804"
#: The config digest of a developer's own image (``PICTOGRAPH_LOCAL_CUDA_IMAGE``), when it is to be checked too.
CUDA_IMAGE_CONFIG_ENV = "PICTOGRAPH_LOCAL_CUDA_IMAGE_CONFIG"
#: Where an import records the image it verified (a run finds it there when the store kept no digest).
RECORD = "engine.json"
_REF = re.compile(
    r"^(?P<repo>[^@]+?)(?::(?P<tag>[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}))?(?:@(?P<digest>sha256:[0-9a-f]{64}))?$"
)
_HEX_NAME = re.compile(r"(?:^|/)(?:blobs/sha256/)?([0-9a-f]{64})(?:\.json)?$")
DOCKER_TIMEOUT_S = 3600


def parse_ref(ref: str) -> tuple[str, str | None, str | None]:
    """``repo:tag@sha256:...`` -> (repo, tag, digest)."""
    found = _REF.match(ref.strip())
    if not found:
        raise LocalInputError(f"{ref!r} is no image reference.", code="invalid_image")
    return found.group("repo"), found.group("tag"), found.group("digest")


def pinned_config(ref: str) -> str | None:
    """The config digest the image ``ref`` must hold: the SDK's own image's, else a developer's own (its variable)."""
    if ref == _engine.CUDA_IMAGE_DEFAULT:
        return CUDA_IMAGE_CONFIG
    named = os.environ.get(CUDA_IMAGE_CONFIG_ENV, "").strip()
    return named or None


def _run(argv: list[str], *, timeout: float = 120) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(  # noqa: S603 - Docker, found as every run finds it, and words built here
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise EngineError(f"Docker did not answer `{' '.join(argv[1:3])}`: {e}") from e


def inspect(docker: str, ref: str) -> dict[str, Any] | None:
    """``docker image inspect`` of ``ref`` (None: no such image here)."""
    done = _run([docker, "image", "inspect", "--format", "{{json .}}", ref], timeout=60)
    if done.returncode != 0:
        return None
    try:
        found = json.loads(done.stdout)
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def _layers(image: dict[str, Any] | None) -> list[str]:
    rootfs = image.get("RootFS") if isinstance(image, dict) else None
    layers = rootfs.get("Layers") if isinstance(rootfs, dict) else None
    return [str(x) for x in layers] if isinstance(layers, list) else []


def archive_image(path: Path) -> dict[str, Any]:
    """What a ``docker save`` archive holds, read without Docker: its image's config digest (the config blob's own bytes
    hashed - a blob whose bytes are not its name is refused), its tags and its layers' digests (the config's)."""
    try:
        tar = tarfile.open(path, mode="r:*")  # noqa: SIM115 - closed below
    except (OSError, tarfile.TarError) as e:
        raise LocalInputError(
            f"{path} cannot be read as an image archive: {e}", code="unreadable_archive"
        ) from e
    with tar:
        try:
            member = tar.getmember("manifest.json")
            raw = tar.extractfile(member)
            entries = json.loads(raw.read() if raw is not None else b"")
        except (KeyError, ValueError, tarfile.TarError) as e:
            raise LocalInputError(
                f"{path} is no image archive (`docker save` writes one with a manifest.json).",
                code="unreadable_archive",
            ) from e
        if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
            raise LocalInputError(
                f"{path} holds {len(entries) if isinstance(entries, list) else 'no'} images: an engine's archive holds "
                "one.",
                code="unreadable_archive",
            )
        entry = entries[0]
        config_name = str(entry.get("Config") or "")
        named = _HEX_NAME.search(config_name)
        if not named:
            raise LocalInputError(
                f"{path} names its image's config {config_name!r}.", code="unreadable_archive"
            )
        try:
            config_member = tar.getmember(config_name)
            config_raw = tar.extractfile(config_member)
            config_bytes = config_raw.read() if config_raw is not None else b""
        except (KeyError, tarfile.TarError) as e:
            raise LocalInputError(
                f"{path} lacks its image's config.", code="unreadable_archive"
            ) from e
        digest = hashlib.sha256(config_bytes).hexdigest()
        if digest != named.group(1):
            raise LocalInputError(
                f"{path}'s image config did not arrive whole: its SHA-256 is {digest}, not its name's.",
                code="unreadable_archive",
            )
        try:
            config = json.loads(config_bytes)
        except ValueError as e:
            raise LocalInputError(
                f"{path}'s image config is not JSON.", code="unreadable_archive"
            ) from e
    rootfs = config.get("rootfs") if isinstance(config, dict) else None
    diff_ids = rootfs.get("diff_ids") if isinstance(rootfs, dict) else None
    return {
        "config": f"sha256:{digest}",
        "repo_tags": [str(t) for t in entry.get("RepoTags") or []],
        "diff_ids": [str(x) for x in diff_ids] if isinstance(diff_ids, list) else [],
        "os": config.get("os") if isinstance(config, dict) else None,
        "architecture": config.get("architecture") if isinstance(config, dict) else None,
    }


def _held(facts: dict[str, Any], ref: str, path: Path) -> None:
    pinned = pinned_config(ref)
    if pinned is not None and facts["config"] != pinned:
        raise LocalInputError(
            f"{path} holds another engine image (its config {facts['config']}) than the one this pictograph runs "
            f"({ref}, config {pinned}). Nothing was loaded.",
            code="engine_mismatch",
            fix="Export the engine with the same version of pictograph on the connected machine.",
        )


def export_engine(output: Path) -> dict[str, Any]:
    """The pinned image written to ``output`` with ``docker save`` - only once Docker finds its digest here and its tag
    on the same image - then read back: refused (and removed) unless it holds the pinned config. Written whole or not
    at all, readable by this user alone."""
    docker = str(_engine.find_docker())
    ref = _engine.cuda_image()
    repo, tag, digest = parse_ref(ref)
    if digest is None:
        raise LocalInputError(
            f"{ref} names no digest: an engine is carried only as the image the SDK pins by its digest.",
            code="invalid_image",
        )
    found = inspect(docker, ref)
    if found is None:
        raise EngineNotFoundError(
            f"The engine's image ({ref}) is not on this machine.",
            fix=f"docker pull {ref} (where there is a network), then export it.",
        )
    saved_as = f"{repo}:{tag}" if tag else ref
    if tag is not None:
        tagged = inspect(docker, saved_as)
        if tagged is None or tagged.get("Id") != found.get("Id"):
            raise LocalInputError(
                f"{saved_as} names another image here than {ref}: `docker pull {ref}` puts its tag back on it.",
                code="engine_mismatch",
            )
    output = output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_name(f".{output.name}.part")
    part.unlink(missing_ok=True)
    try:
        done = _run([docker, "save", "-o", str(part), saved_as], timeout=DOCKER_TIMEOUT_S)
        if done.returncode != 0:
            raise EngineError(
                f"docker save could not write the engine: {(done.stderr or done.stdout).strip()[-400:]}"
            )
        part.chmod(0o600)
        facts = archive_image(part)
        _held(facts, ref, part)
        if facts["diff_ids"] != _layers(found):
            raise EngineError(
                f"{part} holds other layers than {ref} has here: nothing was exported."
            )
        part.replace(output)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return {
        "image": ref,
        "config": facts["config"],
        "layers": len(facts["diff_ids"]),
        "output": str(output),
        "bytes": output.stat().st_size,
    }


def import_engine(home: LocalHome, archive: Path) -> dict[str, Any]:
    """``archive`` (an export) loaded into Docker - only once it is read to hold the pinned image (its config's own
    bytes hashed), and checked again as loaded (its layers the config's) - and recorded, so a run of the pinned image
    finds it whatever Docker's store keeps (:func:`runnable_image`). Offline too: Docker is never asked to pull."""
    docker = str(_engine.find_docker())
    ref = _engine.cuda_image()
    repo, tag, _digest = parse_ref(ref)
    path = archive.expanduser()
    facts = archive_image(path)
    _held(facts, ref, path)
    saved_as = f"{repo}:{tag}" if tag else None
    if saved_as is not None and saved_as not in facts["repo_tags"]:
        raise LocalInputError(
            f"{path} carries {', '.join(facts['repo_tags']) or 'no tag'}, not {saved_as}: `pictograph local engine "
            "export` writes it tagged. Nothing was loaded.",
            code="engine_mismatch",
        )
    done = _run([docker, "load", "-i", str(path)], timeout=DOCKER_TIMEOUT_S)
    if done.returncode != 0:
        raise EngineError(
            f"docker load could not load the engine: {(done.stderr or done.stdout).strip()[-400:]}"
        )
    loaded = inspect(docker, saved_as or ref)
    if loaded is None or _layers(loaded) != facts["diff_ids"]:
        raise EngineError(
            f"Docker loaded {path}, but {saved_as or ref} here holds other layers than its config names: the engine "
            "is not trusted. Remove it (`docker image rm`) and import again."
        )
    by_pin = inspect(docker, ref) is not None
    record = {
        "image": ref,
        "id": str(loaded.get("Id") or ""),
        "config": facts["config"],
        "diff_ids": facts["diff_ids"],
        "imported_at": _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    home.make(home.root)
    write_json(home.root / RECORD, record)
    return {
        "image": ref,
        "config": facts["config"],
        "id": record["id"],
        "layers": len(facts["diff_ids"]),
        "runs_by": ref if by_pin else record["id"],
    }


def runnable_image(docker: str, home_root: Path | None = None) -> str:
    """The image a run of the pinned engine starts: the pin itself - or, where Docker loaded it without its digest (the
    classic store after an import), the image the import verified and recorded, by its id, once its layers are checked
    again. A developer's own image (``PICTOGRAPH_LOCAL_CUDA_IMAGE``) is always as named."""
    ref = _engine.cuda_image()
    if os.environ.get(_engine.CUDA_IMAGE_ENV, "").strip():
        return ref
    from pictograph.local._store import home_root as default_home

    record = read_json((home_root or default_home()) / RECORD)
    if not isinstance(record, dict) or record.get("image") != ref or not record.get("id"):
        return ref
    if inspect(docker, ref) is not None:
        return ref
    loaded = inspect(docker, str(record["id"]))
    if loaded is not None and _layers(loaded) == list(record.get("diff_ids") or []):
        return str(record["id"])
    return ref


__all__ = [
    "CUDA_IMAGE_CONFIG",
    "RECORD",
    "archive_image",
    "export_engine",
    "import_engine",
    "inspect",
    "parse_ref",
    "pinned_config",
    "runnable_image",
]
