"""Where Pictograph local keeps things: ``~/.pictograph/local/`` (``PICTOGRAPH_LOCAL_HOME`` moves it).

::

    models/<name>/             a model added to the device, which deployments and workflows here are made from
                               (pictograph.local._library)
    deployments/<name>/        a bundle (pictograph.local._bundle) and its versions (pictograph.local._versions)
    workflows/<name>/          the same; and one still being built, its graph (pictograph.local._workflows)
    programs/<sha256>/         each model's compiled Core ML program, once whatever runs it (the silicon engine's own)
    logs/<kind>/<name>/<run>/  each run's log, as the engine writes it (pictograph.local._logfiles)
    config.json                the device's own choices: {"mode": "offline" | "connected"}
    device/                   this device's enrollment and license: device.json, status.json (pictograph.local._device)

A name that begins with ``.`` is a bundle being pulled (``.<name>.pull-*``, ``.<name>.new-*``) or a bundle's lock
(``.<name>.lock``): never listed.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any

from pictograph.local._bundle import (
    KINDS,
    MODEL,
    STORED,
    Bundle,
    check_kind,
    check_name,
    check_stored,
    read_json,
    write_json,
)
from pictograph.local._errors import LocalConflictError, LocalInputError, LocalNotFoundError
from pictograph.local._logfiles import RunFolder, began, run_folders

HOME_ENV = "PICTOGRAPH_LOCAL_HOME"
#: A run whose log changed this recently is being written: its engine runs (the hub and the CLI read it so).
LIVE_WITHIN_S = 10.0
#: A run not ended whose log has not changed for this long lost its engine (killed outright: it wrote no summary). A
#: live follower stops at it and never picks it; a run that just began (its folder new, no batch yet) is live.
STALE_S = 60.0


def quiet_s(folder: RunFolder) -> float:
    """How long since the run's log last changed: its batches' index, else (a run that just began, no batch yet) its
    folder."""
    for path in (folder.path / "batches.jsonl", folder.path):
        try:
            return time.time() - path.stat().st_mtime
        except OSError:
            continue
    return float("inf")


#: An air-gapped install's lock: ``offline`` (or ``connected``) whatever the switch says, and the switch refuses to move.
MODE_ENV = "PICTOGRAPH_LOCAL_MODE"
#: Offline: nothing leaves the device, and only the bundles on it run. Connected: the platform is reached when a person
#: asks (a pull, a refresh, the registry) - never in the background. Connected is the default: a new device pulls first.
MODES = ("connected", "offline")


#: The macOS + Apple silicon engine's word in a bundle's manifest: ``silicon`` (Noah, 2026-12-05: "The engine shouldn't be
#: named Apple, it should be named 'silicon'"); ``apple`` is what SDK 1.69.246 and before wrote, which
#: :meth:`LocalHome.migrate` rewrites - the one place an old word is read (an old export's: ``_transfer``).
SILICON = "silicon"
LEGACY_SILICON = "apple"
#: The homes this process has migrated: each is looked through once a process (a home an older SDK writes into again
#: is healed by the next process; nothing is kept to say so, so ``config.json`` holds the device's choices alone).
_MIGRATED: set[str] = set()


def silicon_named(manifest: dict[str, Any]) -> bool:
    """``manifest`` (a bundle's, or an export's head) made to say ``silicon`` where it said ``apple``: whether it did."""
    if manifest.get("accelerator") != LEGACY_SILICON:
        return False
    manifest["accelerator"] = SILICON
    return True


def _named_silicon(path: Path) -> bool:
    """The manifest at ``path`` - a ``bundle.json``, or a ``versions.json`` whose versions keep their manifests - rewritten
    whole (a rename, this user's alone) where it names ``apple``: whether it was."""
    found = read_json(path)
    if not isinstance(found, dict):
        return False
    changed = silicon_named(found)
    for entry in found.get("versions") or [] if path.name == "versions.json" else []:
        if isinstance(entry, dict) and isinstance(entry.get("manifest"), dict):
            changed = silicon_named(entry["manifest"]) or changed
    if changed:
        write_json(path, found)
    return changed


def home_root() -> Path:
    """The home: ``PICTOGRAPH_LOCAL_HOME``, else ``~/.pictograph/local``."""
    found = os.environ.get(HOME_ENV, "").strip()
    return Path(found).expanduser() if found else Path.home() / ".pictograph" / "local"


class LocalHome:
    """Pictograph local's home: its bundles and their runs' logs."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or home_root()).expanduser()

    def __repr__(self) -> str:
        return f"LocalHome({str(self.root)!r})"

    def kind_dir(self, kind: str) -> Path:
        return self.root / f"{check_stored(kind)}s"

    def bundle_dir(self, kind: str, name: str) -> Path:
        return self.kind_dir(kind) / check_name(name)

    def logs_dir(self, kind: str, name: str) -> Path:
        return self.root / "logs" / check_kind(kind) / check_name(name)

    @property
    def programs_dir(self) -> Path:
        """Where the silicon engine keeps each model's compiled program, by its content (``--programs``)."""
        from pictograph.local._engine import PROGRAMS_DIR

        return self.root / PROGRAMS_DIR

    @property
    def config_path(self) -> Path:
        return self.root / "config.json"

    @property
    def device_dir(self) -> Path:
        """This device's folder - its ``device.json`` and ``status.json`` (pictograph.local._device) - which every
        engine is named (``PICTOGRAPH_LOCAL_DEVICE_DIR``)."""
        return self.root / "device"

    def mode_lock(self) -> str | None:
        """The mode ``PICTOGRAPH_LOCAL_MODE`` holds this device in, or None. A value it cannot read is refused, never
        guessed at: a typo must not decide whether an air-gapped device reaches the network."""
        value = os.environ.get(MODE_ENV, "").strip().lower()
        if not value:
            return None
        if value not in MODES:
            raise LocalInputError(
                f"{MODE_ENV} is offline or connected, not {value!r}.", code="invalid_mode"
            )
        return value

    def mode(self) -> str:
        """``offline`` or ``connected``: the lock (``PICTOGRAPH_LOCAL_MODE``) when set, else the switch's
        (``config.json``), else connected."""
        locked = self.mode_lock()
        if locked is not None:
            return locked
        found = read_json(self.config_path)
        mode = found.get("mode") if isinstance(found, dict) else None
        return mode if mode in MODES else "connected"

    @property
    def offline(self) -> bool:
        return self.mode() == "offline"

    def make(self, folder: Path) -> Path:
        """``folder`` (the home or one in it) made, the home first and readable by this user alone (0700): a source's
        address can carry a camera's password, and a run's log says what its camera saw."""
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def set_mode(self, mode: str) -> str:
        """The switch moved (the CLI's ``mode``, the local UI's): written whole (a rename), the rest of the file kept.
        Offline is refused while a bundle's outputs or heartbeat name a destination beyond this device's own network
        (rule 15: nothing leaves the device). Each engine learns the mode as it starts: the callers start the
        services again (``_service.restart_services``)."""
        if mode not in MODES:
            raise LocalInputError(
                f"The mode is offline or connected, not {mode!r}.", code="invalid_mode"
            )
        locked = self.mode_lock()
        if locked is not None and locked != mode:
            raise LocalConflictError(
                f"This device is held {locked} by {MODE_ENV}: the switch cannot change that.",
                code="mode_locked",
                fix=f"Unset {MODE_ENV} where Pictograph local starts to use the switch.",
            )
        if mode == "offline":
            from pictograph.local._outputs import offline_refusals

            refused = offline_refusals(self)
            if refused:
                raise LocalConflictError(
                    "Offline, nothing leaves this device's own network, and these outputs reach beyond it: "
                    + "; ".join(refused)
                    + ".",
                    code="offline_destinations",
                    fix="Point them at this device's network (`pictograph local ... update NAME --outputs ...`), or "
                    "remove them (`--reset outputs`), then switch.",
                )
        self.make(self.root)
        found = read_json(self.config_path)
        write_json(self.config_path, {**(found if isinstance(found, dict) else {}), "mode": mode})
        return mode

    def require_connected(self, doing: str) -> None:
        """Refuses ``doing`` (what needs the network: a pull, the registry) while offline - before anything is sent."""
        if self.offline:
            raise LocalConflictError(
                f"Pictograph local is offline: {doing} needs the network, and nothing leaves this device while it "
                "is offline.",
                code="offline",
                fix="`pictograph local mode connected` (or the local UI's switch) connects this device; offline, the models "
                "already here run.",
            )

    def migrate(self) -> list[Path]:
        """A home an SDK of 1.69.246 or before kept, made this one's - once a process, offline too, asking nothing of
        anyone: every bundle manifest that names the engine ``apple`` - a bundle's own ``bundle.json``, each version's,
        and the versions' record - rewritten whole (a rename) to ``silicon``, the one word every engine takes (Noah,
        2026-12-05). Its bundles and services then run as they did. Answers the files rewritten; a file it cannot read
        or write is left as it is (the next process tries again)."""
        if str(self.root) in _MIGRATED or not self.root.is_dir():
            return []
        rewritten: list[Path] = []
        left = False
        for kind in STORED:
            folder = self.kind_dir(kind)
            if not folder.is_dir():
                continue
            for child in sorted(folder.iterdir()):
                if child.name.startswith(".") or not child.is_dir() or child.is_symlink():
                    continue
                manifests = [
                    child / "bundle.json",
                    *sorted((child / "versions").glob("*/bundle.json")),
                ]
                for path in [*manifests, child / "versions.json"]:
                    try:
                        if _named_silicon(path):
                            rewritten.append(path)
                    except (OSError, LocalInputError):
                        left = True
        if not left:
            _MIGRATED.add(str(self.root))
        return rewritten

    def bundles(self, kind: str | None = None) -> list[Bundle]:
        """Every bundle here (of ``kind``), by kind then name: what runs, unless ``kind`` asks for the models."""
        self.migrate()
        kinds = [check_stored(kind)] if kind is not None else list(KINDS)
        out: list[Bundle] = []
        for k in kinds:
            folder = self.kind_dir(k)
            if not folder.is_dir():
                continue
            for child in sorted(folder.iterdir(), key=lambda p: p.name):
                if child.name.startswith(".") or not (child / "bundle.json").is_file():
                    continue
                try:
                    out.append(self._opened(child, k))
                except Exception:  # noqa: S112 - an unreadable bundle is not listed; `get` says why
                    continue
        return out

    def bundle(self, kind: str, name: str) -> Bundle:
        """The bundle ``name`` of ``kind``; :class:`LocalNotFoundError` when there is none."""
        self.migrate()
        directory = self.bundle_dir(kind, name)
        if not (directory / "bundle.json").is_file():
            raise LocalNotFoundError(
                f"There is no local {kind} named {name!r}.",
                fix=f"`pictograph local {kind}s list` shows what is here; "
                f"`pictograph local {kind}s {'add' if kind == MODEL else 'pull'}` brings one.",
            )
        return self._opened(directory, kind)

    def _opened(self, directory: Path, kind: str) -> Bundle:
        bundle = Bundle.load(directory, kind)
        bundle.programs = self.programs_dir
        return bundle

    def delete(self, kind: str, name: str, *, logs: bool = True) -> dict[str, Any]:
        """The bundle removed - every version of it, its settings, secrets and outputs - and its runs' logs, unless
        ``logs=False``."""
        bundle = self.bundle(kind, name)
        shutil.rmtree(bundle.dir)
        (bundle.dir.parent / f".{bundle.name}.lock").unlink(missing_ok=True)
        logs_dir = None if kind == MODEL else self.logs_dir(kind, name)
        removed_logs = False
        if logs and logs_dir is not None and logs_dir.is_dir():
            shutil.rmtree(logs_dir)
            removed_logs = True
        from pictograph.local._programs import prune

        prune(self)
        return {"kind": kind, "name": bundle.name, "deleted": True, "logs_deleted": removed_logs}

    def live_run(self, kind: str, name: str) -> str | None:
        """The id of the bundle's run whose log is being written now (an engine of it runs), else None. No run is read
        for it (a camera that drops begins one each time, for weeks): the page asks every few seconds."""
        writing = [
            folder
            for folder in run_folders(self.logs_dir(kind, name), newest_first=False)
            if quiet_s(folder) < LIVE_WITHIN_S and not folder.ended
        ]
        return max(writing, key=began).id if writing else None

    def last_run(self, kind: str, name: str) -> RunFolder | None:
        """The bundle's run whose log changed last, running or ended; None when it has none."""
        found = run_folders(self.logs_dir(kind, name), newest_first=False)
        return min(found, key=quiet_s) if found else None

    def runs(self, kind: str, name: str) -> list[RunFolder]:
        """The bundle's runs (each with a log), newest first."""
        return run_folders(self.logs_dir(kind, name))

    def run(self, kind: str, name: str, run: str | None = None) -> RunFolder:
        """One run of the bundle (``run``: its id; None: the newest); :class:`LocalNotFoundError` when there is none."""
        if run is None:
            found = self.runs(kind, name)
            if not found:
                raise LocalNotFoundError(
                    f"{name} has no log yet: start a run first.",
                    fix=f"`pictograph local {kind}s run {name}` starts one.",
                )
            return found[0]
        check_name(run)
        folder = self.logs_dir(kind, name) / run
        if not folder.is_dir():
            raise LocalNotFoundError(
                f"{name} has no run {run!r}.",
                fix=f"`pictograph local {kind}s logs {name}` reads the newest run.",
            )
        return RunFolder(folder)


__all__ = ["HOME_ENV", "LocalHome", "home_root"]
