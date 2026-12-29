"""A local bundle's versions: every pull or import kept beside the ones before it, one of them the version it runs, a
switch between them atomic, and nothing a running engine may hold ever removed or rewritten.

::

    deployments/<name>/        the bundle's folder: what an engine is handed (``--bundle``), never replaced
      bundle.json              the version it runs: that version's manifest, each file it names under the version's
                               folder (``versions/<id>/spec.json``, ...) and ``local_version`` its id - swapped by a
                               rename, so an engine reads one version's manifest or the next's, never half of each
      versions/<id>/           a version: a complete bundle on its own (its own bundle.json, its paths its own), made
                               in a hidden folder and moved into place whole, never changed after (but by the engine's
                               own prepare, which adds its compiled program beside the platform's)
      versions.json            {"current", "generation", "history", "keep", "versions": [...]}: what is kept, in the
                               order it came, and which was current at each switch
      settings.json            this device's choices, every version's (a running engine watches it)
      secrets.env              the secrets its outputs name (``secret set``), every version's
      outputs/                 its file outputs' files, every version's
      draft.json               a workflow's graph as it was last saved here: what its next version is made from
      frame.jpg, frame.json    the picture its lines and zones were last drawn on, and what it is
      .leases/                 a lease per run this device's CLI or hub started: the versions it may hold
    deployments/.<name>.lock   held while a version is added, switched to or removed

An engine reads ``bundle.json`` once, as its session opens, and every file it names then lies in one version's folder
- so a run holds one complete, unchanging bundle for its life however many pulls or rollbacks come after it, and the
folder it was handed is the same folder. A version is removed (``--keep N``: the newest N, the one it runs always among
them) only once no engine can be running it: never the current one, never one a live lease may hold (a run's lease
covers every version current from its start on; a pull's covers the version it is preparing), and never any while a run
nobody accounts for is writing its log. A service is started again on each switch (pull, import, rollback), so it runs
the version its bundle runs; one that will not start on the new version is started again on the one before, and the
switch is undone.

A bundle from before versions (its files in its own folder, a manifest with no ``local_version``) is read as it is: its
one version is the folder itself (``"folder": "."``), its files never moved - a run of it may be going - and its next
pull adds the first ``versions/<id>`` beside it. Removing that version removes the files its manifest named.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import re
import secrets
import shutil
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pictograph.local._bundle import (
    DEFAULT_SETTINGS,
    Bundle,
    inside,
    read_json,
    write_json,
)
from pictograph.local._errors import LocalConflictError, LocalInputError, LocalNotFoundError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

    from pictograph.local._service import Services
    from pictograph.local._store import LocalHome

try:  # pragma: no cover - every device Pictograph local runs on has it (macOS, Linux)
    import fcntl
except (
    ImportError
):  # pragma: no cover - Windows: the SDK imports there; Pictograph local does not run there
    fcntl = None  # type: ignore[assignment]

VERSIONS_DIR = "versions"
STATE_FILE = "versions.json"
LEASES_DIR = ".leases"
#: A workflow's graph as it was last saved here, beside its versions (:mod:`pictograph.local._workflows`): all there is of one
#: still being built.
DRAFT_FILE = "draft.json"
#: The picture its lines and zones were last drawn on, and what it is (its name, when): kept beside its graph.
FRAME_FILE, FRAME_WORDS = "frame.jpg", "frame.json"
#: All there may be of a workflow that has no version yet.
BUILT_OF = frozenset({DRAFT_FILE, FRAME_FILE, FRAME_WORDS})
#: How many versions a pull or an import keeps by default: the one it runs and the one before it.
DEFAULT_KEEP = 2
#: The most versions a bundle keeps however many are asked for.
MAX_KEEP = 100
#: The version a bundle from before versions has: its own folder.
LEGACY_FOLDER = "."
#: The switches kept in versions.json's history (what a rollback reads), beyond those a live lease still needs.
HISTORY_KEPT = 100
#: The manifest's keys that name a file of the bundle (resolved inside its folder by both engines and the SDK).
FILE_KEYS = (
    ("spec", "spec.json"),
    ("configs", "configs.json"),
    ("visualization", "visualization.json"),
)
#: A model entry's keys that name a path of the bundle.
MODEL_PATH_KEYS = ("dir", "coreml", "onnx")
_ID = re.compile(r"^[0-9]{8}T[0-9]{6}Z(?:-[0-9]+)?$|^legacy$")

#: Each bundle's lock within this process (a hub pulls on threads of its own): flock serializes processes, this the
#: threads of one, so a lock is taken once whatever thread asks.
_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _iso(t: _dt.datetime) -> str:
    return t.isoformat().replace("+00:00", "Z")


def new_id(taken: Iterable[str], now: _dt.datetime | None = None) -> str:
    """A version's id: the UTC time it was added (``20261204T101500Z``), ``-2``, ``-3``... when that one is taken."""
    base = (now or _now()).strftime("%Y%m%dT%H%M%SZ")
    used = set(taken)
    found, n = base, 2
    while found in used:
        found = f"{base}-{n}"
        n += 1
    return found


def check_keep(keep: int | None) -> int | None:
    if keep is None:
        return None
    if isinstance(keep, bool) or not isinstance(keep, int) or not 1 <= keep <= MAX_KEEP:
        raise LocalInputError(
            f"--keep is how many versions are kept, 1 (the one it runs) to {MAX_KEEP}.",
            code="invalid_keep",
        )
    return keep


def _prefix(folder: str, path: str) -> str:
    return path if folder == LEGACY_FOLDER else f"{folder}/{path}"


def root_manifest(manifest: dict[str, Any], folder: str, version: str) -> dict[str, Any]:
    """The bundle's own ``bundle.json`` for running ``version``: its manifest with every file it names under the
    version's ``folder`` (none moved for a bundle from before versions), and ``local_version`` its id. ``settings``
    stays the bundle's own (every version's)."""
    out = dict(manifest)
    for key, default in FILE_KEYS:
        named = manifest.get(key)
        out[key] = _prefix(folder, str(named) if isinstance(named, str) and named else default)
    models: list[Any] = []
    for model in manifest.get("models") or []:
        if not isinstance(model, dict):
            models.append(model)
            continue
        entry = dict(model)
        for key in MODEL_PATH_KEYS:
            if isinstance(entry.get(key), str) and entry[key]:
                entry[key] = _prefix(folder, entry[key])
        models.append(entry)
    out["models"] = models
    mark = manifest.get("mark")
    if isinstance(mark, dict) and isinstance(mark.get("file"), str) and mark["file"]:
        out["mark"] = {**mark, "file": _prefix(folder, mark["file"])}
    graph = manifest.get("graph")
    if isinstance(graph, str) and graph:
        out["graph"] = _prefix(folder, graph)  # a workflow's, which the builder opens (_workflows)
    out["local_version"] = version
    return out


@dataclass
class Switched:
    """What a pull, an import or a rollback did: the version the bundle runs now, the one it ran before (None for a new
    bundle), the versions removed, its service as started again (None: it has none), and whether a removal waited for a
    run nobody accounts for."""

    bundle: Bundle
    version: str
    previous: str | None = None
    pruned: list[str] = field(default_factory=list)
    service: dict[str, Any] | None = None
    prune_deferred: bool = False


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class Versions:
    """The versions of the bundle in ``directory`` (``deployments/<name>``)."""

    def __init__(self, directory: Path, kind: str) -> None:
        self.dir = directory
        self.kind = kind
        self.name = directory.name

    def __repr__(self) -> str:
        return f"Versions({str(self.dir)!r})"

    # ------------------------------------------------------------------------------------------------ where

    @property
    def lock_path(self) -> Path:
        return self.dir.parent / f".{self.name}.lock"

    @property
    def state_path(self) -> Path:
        return self.dir / STATE_FILE

    @property
    def leases_dir(self) -> Path:
        return self.dir / LEASES_DIR

    def folder_of(self, entry: dict[str, Any]) -> Path:
        folder = str(entry.get("folder") or LEGACY_FOLDER)
        return self.dir if folder == LEGACY_FOLDER else self.dir / folder

    # ------------------------------------------------------------------------------------------------ the lock

    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        """Held while a version is added, switched to or removed (and while a lease is written): ``flock`` on the
        bundle's lock file beside its folder, and a lock of this process's for its threads. Never taken twice by one
        thread."""
        key = str(self.lock_path)
        with _THREAD_LOCKS_GUARD:
            local = _THREAD_LOCKS.setdefault(key, threading.Lock())
        with local:
            self.dir.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                if fcntl is not None:
                    with contextlib.suppress(OSError):
                        fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    # ------------------------------------------------------------------------------------------------ reading

    def _root(self) -> dict[str, Any] | None:
        found = read_json(self.dir / "bundle.json")
        return found if isinstance(found, dict) else None

    def state(self) -> dict[str, Any]:
        """What is kept (``versions.json``), the version the bundle runs read from its own manifest (the engines' word:
        a write cut between the two files leaves this one right). A bundle from before versions is read as one version,
        its own folder. :class:`LocalNotFoundError` when there is no bundle here."""
        root = self._root()
        if root is None:
            raise LocalNotFoundError(f"There is no local {self.kind} named {self.name!r}.")
        found = read_json(self.state_path)
        if isinstance(found, dict) and isinstance(found.get("versions"), list):
            state = dict(found)
            state["versions"] = [
                v for v in found["versions"] if isinstance(v, dict) and v.get("id")
            ]
        else:
            legacy = _legacy_id(root)
            state = {
                "format": 1,
                "current": legacy,
                "generation": 0,
                "history": [[0, legacy]],
                "versions": [
                    {
                        "id": legacy,
                        "folder": LEGACY_FOLDER,
                        "how": "legacy",
                        "added_at": root.get("pulled_at"),
                        "manifest": root,
                    }
                ],
            }
        current = root.get("local_version")
        if isinstance(current, str) and any(v["id"] == current for v in state["versions"]):
            state["current"] = current
        if not isinstance(state.get("generation"), int):
            state["generation"] = 0
        if not isinstance(state.get("history"), list):
            state["history"] = [[state["generation"], state.get("current")]]
        return state

    def manifest_of(self, entry: dict[str, Any]) -> dict[str, Any]:
        """A version's own manifest (its paths its own folder's)."""
        if str(entry.get("folder") or LEGACY_FOLDER) == LEGACY_FOLDER:
            manifest = entry.get("manifest")
            if isinstance(manifest, dict):
                return {k: v for k, v in manifest.items() if k != "local_version"}
            raise LocalInputError(
                f"{self.dir / STATE_FILE} keeps no manifest for version {entry.get('id')}.",
                code="unreadable_bundle",
            )
        found = read_json(self.folder_of(entry) / "bundle.json")
        if not isinstance(found, dict):
            raise LocalInputError(
                f"Version {entry.get('id')} of {self.name} has no bundle.json.",
                code="unreadable_bundle",
            )
        return found

    def entry(self, state: dict[str, Any], version: str) -> dict[str, Any]:
        for v in state["versions"]:
            if v["id"] == version:
                return dict(v)
        kept = ", ".join(v["id"] for v in state["versions"])
        raise LocalNotFoundError(
            f"{self.name} keeps no version {version!r} (it keeps {kept}).",
            fix=f"`pictograph local {self.kind}s get {self.name}` lists the versions.",
        )

    def version_bundle(self, entry: dict[str, Any]) -> Bundle:
        """A version as a bundle of its own (its folder and its own manifest): what its prepare is handed."""
        return Bundle(self.folder_of(entry), self.kind, self.name, self.manifest_of(entry))

    def listing(self, state: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Each version kept, oldest first: its id, whether it is the one the bundle runs, when it came and how, where
        it came from and its models."""
        state = state if state is not None else self.state()
        out = []
        for v in state["versions"]:
            try:
                manifest = self.manifest_of(v)
            except LocalInputError:
                manifest = {}
            models = [m for m in manifest.get("models") or [] if isinstance(m, dict)]
            out.append(
                {
                    "version": v["id"],
                    "current": v["id"] == state.get("current"),
                    "how": v.get("how"),
                    "added_at": v.get("added_at"),
                    "pulled_at": manifest.get("pulled_at"),
                    "made_at": manifest.get("made_at"),
                    "source": manifest.get("source"),
                    "models": [
                        {
                            "name": m.get("name"),
                            "version": m.get("version"),
                            "sha256": m.get("sha256"),
                        }
                        for m in models
                    ],
                }
            )
        return out

    def models_by_sha256(self) -> dict[str, Path]:
        """Each kept model folder by its program's SHA-256 (a model whose program did not change is linked into the
        next version, its compiled program with it, never fetched again)."""
        try:
            state = self.state()
        except LocalNotFoundError:
            return {}
        out: dict[str, Path] = {}
        for v in state["versions"]:
            try:
                manifest = self.manifest_of(v)
            except LocalInputError:
                continue
            root = self.folder_of(v)
            models_dir = (root / "models").resolve()
            for m in manifest.get("models") or []:
                if not isinstance(m, dict):
                    continue
                folder, sha = m.get("dir"), m.get("sha256")
                if not isinstance(folder, str) or not isinstance(sha, str):
                    continue
                try:
                    path = inside(root, folder)
                except LocalInputError:
                    continue  # a folder its manifest names outside the version is never reused
                if path.is_dir() and path.parent == models_dir:
                    out.setdefault(sha.lower(), path)
        return out

    # ------------------------------------------------------------------------------------------------ writing

    def _write_state(self, state: dict[str, Any]) -> None:
        write_json(self.state_path, state)

    def _switch(self, state: dict[str, Any], version: str) -> str | None:
        """Make ``version`` the one the bundle runs (the lock held): its manifest renamed over the bundle's own, then
        the record of it. Answers the version it ran before."""
        entry = self.entry(state, version)
        previous = state.get("current")
        manifest = self.manifest_of(entry)
        write_json(
            self.dir / "bundle.json",
            root_manifest(manifest, str(entry.get("folder") or LEGACY_FOLDER), version),
        )
        state["generation"] = int(state.get("generation") or 0) + 1
        state["history"] = [*state.get("history", []), [state["generation"], version]]
        state["current"] = version
        self._write_state(state)
        return str(previous) if previous is not None else None

    def add(self, staged: Path, *, how: str, now: _dt.datetime | None = None) -> str:
        """``staged`` (a complete bundle made in a hidden folder beside this one) moved into ``versions/<id>`` whole
        and recorded - not yet the one the bundle runs. Answers its id."""
        with self.lock():
            state = self.state()
            version = new_id([v["id"] for v in state["versions"]], now)
            versions_dir = self.dir / VERSIONS_DIR
            versions_dir.mkdir(exist_ok=True)
            staged.rename(versions_dir / version)
            manifest = read_json(versions_dir / version / "bundle.json")
            state["versions"].append(
                {
                    "id": version,
                    "folder": f"{VERSIONS_DIR}/{version}",
                    "how": how,
                    "added_at": _iso(now or _now()),
                    "pulled_at": manifest.get("pulled_at") if isinstance(manifest, dict) else None,
                }
            )
            self._write_state(state)
        return version

    def create(self, staged: Path, *, how: str, now: _dt.datetime | None = None) -> str:
        """A new bundle: its folder made in a hidden place - ``staged`` its first version, the default settings, its
        manifest and record - and moved into place whole. Answers its version's id. :class:`LocalConflictError` when a
        bundle of this name came into being meanwhile (the caller adds a version to it instead)."""
        with self.lock():
            if (self.dir / "bundle.json").is_file():
                raise _AppearedError(self.name)
            version = new_id((), now)
            building = self.dir.parent / f".{self.name}.new-{secrets.token_hex(4)}"
            building.mkdir()
            try:
                (building / VERSIONS_DIR).mkdir()
                staged.rename(building / VERSIONS_DIR / version)
                manifest = read_json(building / VERSIONS_DIR / version / "bundle.json")
                if not isinstance(manifest, dict):
                    raise LocalInputError(
                        "The bundle being kept has no bundle.json.", code="unreadable_bundle"
                    )
                write_json(building / "settings.json", dict(DEFAULT_SETTINGS))
                folder = f"{VERSIONS_DIR}/{version}"
                state = {
                    "format": 1,
                    "current": version,
                    "generation": 1,
                    "history": [[1, version]],
                    "versions": [
                        {
                            "id": version,
                            "folder": folder,
                            "how": how,
                            "added_at": _iso(now or _now()),
                            "pulled_at": manifest.get("pulled_at"),
                        }
                    ],
                }
                write_json(building / STATE_FILE, state)
                write_json(building / "bundle.json", root_manifest(manifest, folder, version))
                if self.dir.exists():
                    # a workflow still being built comes along into its first version's folder
                    built = [p.name for p in self.dir.iterdir()]
                    if how != "edit" or not BUILT_OF.issuperset(built):
                        raise LocalConflictError(
                            f"{self.dir} is in the way: a folder that holds no bundle.json. Nothing was installed.",
                            code="name_taken",
                            fix=f"Move {self.dir} aside, or pass --name to keep the bundle under another name.",
                        )
                    for name in built:
                        shutil.copyfile(self.dir / name, building / name)
                    shutil.rmtree(self.dir)
                building.rename(self.dir)
            except BaseException:
                shutil.rmtree(building, ignore_errors=True)
                raise
        return version

    def switch(self, version: str) -> str | None:
        with self.lock():
            return self._switch(self.state(), version)

    # ------------------------------------------------------------------------------------------------ leases

    def take_lease(self, *, what: str, holds: Iterable[str] = ()) -> Path:
        """A lease of this process's, kept while it lives: a run's (no ``holds``) keeps every version current from now
        on - its engine reads the manifest as it opens, whichever version that is then, and a session opens again on
        whichever is current then; a pull's keeps the versions it ``holds`` by name (the one it prepares). Released by
        :meth:`release`, and by this process's end (a lease whose process is gone holds nothing)."""
        held = sorted(set(holds))
        with self.lock():
            generation: int | None = None
            if not held:
                try:
                    generation = int(self.state().get("generation") or 0)
                except LocalNotFoundError:
                    generation = 0
            self.leases_dir.mkdir(mode=0o700, exist_ok=True)
            path = self.leases_dir / f"{os.getpid()}-{secrets.token_hex(4)}.json"
            write_json(
                path,
                {
                    "pid": os.getpid(),
                    "generation": generation,
                    "holds": held,
                    "what": what,
                    "since": _iso(_now()),
                },
            )
        return path

    @staticmethod
    def release(lease: Path | None) -> None:
        if lease is not None:
            with contextlib.suppress(FileNotFoundError):
                lease.unlink()

    def live_leases(self) -> list[dict[str, Any]]:
        """The leases whose process lives (a dead one's file is removed)."""
        out: list[dict[str, Any]] = []
        try:
            files = sorted(self.leases_dir.glob("*.json"))
        except OSError:
            return out
        for path in files:
            try:
                found = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            pid = found.get("pid") if isinstance(found, dict) else None
            if not isinstance(pid, int) or isinstance(pid, bool) or not _pid_alive(pid):
                with contextlib.suppress(OSError):
                    path.unlink()
                continue
            out.append(found)
        return out

    def leased(self, state: dict[str, Any], leases: list[dict[str, Any]]) -> set[str]:
        """The versions the live leases keep: each one current at any switch from a lease's start on (and the one
        current as it started), and each a lease holds by name."""
        history = [
            (int(g), str(v))
            for g, v in (h for h in state.get("history", []) if isinstance(h, list) and len(h) == 2)
            if isinstance(g, int) and v is not None
        ]
        out: set[str] = set()
        for lease in leases:
            holds = [str(h) for h in lease.get("holds") or [] if isinstance(h, str)]
            out.update(holds)
            g0 = lease.get("generation")
            if g0 is None and holds:
                continue  # a pull's: the versions it names, nothing more
            if not isinstance(g0, int) or isinstance(g0, bool):
                out.update(v for _g, v in history)  # a lease that says nothing keeps everything
                out.update(str(v["id"]) for v in state.get("versions", []))
                continue
            before = [v for g, v in history if g <= g0]
            if before:
                out.add(before[-1])
            out.update(v for g, v in history if g > g0)
        return out

    # ------------------------------------------------------------------------------------------------ removing

    def prune(
        self,
        keep: int | None,
        *,
        home: LocalHome | None = None,
        services: Services | None = None,
    ) -> tuple[list[str], bool]:
        """The versions past ``keep`` (the newest, the one it runs always among them; None: what the bundle keeps, else
        DEFAULT_KEEP) removed - each only once no engine can be running it. Answers what was removed, and whether a
        removal waited for a run of the bundle nobody accounts for (a run started by an older pictograph)."""
        with self.lock():
            state = self.state()
            if keep is not None:
                state["keep"] = keep
            wanted = int(state.get("keep") or DEFAULT_KEEP)
            leases = self.live_leases()
            keep_ids = {str(state.get("current"))} | self.leased(state, leases)
            others = [v for v in state["versions"] if v["id"] not in keep_ids]
            room = max(0, wanted - 1)
            survivors = {v["id"] for v in others[len(others) - room :]} if room else set()
            doomed = [v for v in others if v["id"] not in survivors]
            deferred = False
            runs = [x for x in leases if isinstance(x.get("generation"), int)]
            if doomed and home is not None and not runs:
                # a run's log being written that no lease and no service accounts for (a run an older pictograph
                # started): which version it holds is unknown, so none goes until it ends
                has_service = (
                    services is not None and services.record(self.kind, self.name) is not None
                )
                if not has_service and home.live_run(self.kind, self.name) is not None:
                    deferred, doomed = True, []
            removed: list[str] = []
            for v in doomed:
                self._remove_files(v)
                removed.append(v["id"])
            gone = set(removed)
            state["versions"] = [v for v in state["versions"] if v["id"] not in gone]
            self._trim_history(state, leases)
            self._write_state(state)
        return removed, deferred

    def _trim_history(self, state: dict[str, Any], leases: list[dict[str, Any]]) -> None:
        """The switches kept: the last HISTORY_KEPT (what a rollback reads: the version run before), and every one a
        live lease may still need."""
        history = [
            h
            for h in state.get("history", [])
            if isinstance(h, list) and len(h) == 2 and isinstance(h[0], int)
        ]
        floors = [int(x["generation"]) for x in leases if isinstance(x.get("generation"), int)]
        needed: list[list[Any]] = []
        if floors:
            floor = min(floors)
            before = [h for h in history if h[0] <= floor]
            needed = before[-1:] + [h for h in history if h[0] > floor]
        recent = history[-HISTORY_KEPT:]
        kept = {id(h) for h in needed} | {id(h) for h in recent}
        state["history"] = [h for h in history if id(h) in kept]

    def _remove_files(self, entry: dict[str, Any]) -> None:
        """A version's files removed: its folder - or, the version from before versions, each file its manifest named
        (its spec, configs, look and watermark, each model's folder), never the bundle's own (its settings, secrets,
        outputs, versions)."""
        folder = str(entry.get("folder") or LEGACY_FOLDER)
        if folder != LEGACY_FOLDER:
            path = self.folder_of(entry)
            if path.resolve().parent == (self.dir / VERSIONS_DIR).resolve():
                shutil.rmtree(path, ignore_errors=True)
            return
        manifest = self.manifest_of(entry)
        named: list[str] = [str(manifest.get(key) or default) for key, default in FILE_KEYS]
        mark = manifest.get("mark")
        if isinstance(mark, dict) and isinstance(mark.get("file"), str):
            named.append(mark["file"])
        for name in named:
            with contextlib.suppress(LocalInputError, OSError):
                path = inside(self.dir, name)
                if path.parent == self.dir.resolve() and path.is_file():
                    path.unlink()
        models = (self.dir / "models").resolve()
        for m in manifest.get("models") or []:
            if isinstance(m, dict) and isinstance(m.get("dir"), str):
                with contextlib.suppress(LocalInputError, OSError):
                    path = inside(self.dir, m["dir"])
                    if path.parent == models and path.is_dir():
                        shutil.rmtree(path, ignore_errors=True)
        with contextlib.suppress(OSError):
            (self.dir / "models").rmdir()  # only when empty

    # ------------------------------------------------------------------------------------------------ the switch

    def activate(
        self,
        home: LocalHome,
        version: str,
        *,
        keep: int | None = None,
        prune: bool = True,
        services: Services | None = None,
    ) -> Switched:
        """``version`` made the one the bundle runs, its service (if it has one) started again on it, then the
        versions past ``keep`` removed (``prune``). A service that will not start on it is started again on the
        version before, the switch undone, and the failure raised in words."""
        from pictograph.exceptions import PictographError
        from pictograph.local._errors import EngineError
        from pictograph.local._service import Services, restart_plan

        services = services or Services(home)
        restart = restart_plan(home, self.kind, self.name, services=services)
        previous = self.switch(version)
        service: dict[str, Any] | None = None
        if restart is not None and previous != version:
            try:
                service = restart()
            except PictographError as e:
                tail = ""
                if previous is not None and self._undo(previous):
                    try:
                        restart()
                        tail = f" The service runs version {previous} again."
                    except PictographError as e2:
                        tail = (
                            f" The bundle runs version {previous} again, and the service did not start on "
                            f"that one either: {e2.message.rstrip('.')}."
                        )
                raise EngineError(
                    f"{self.name}'s service did not start on version {version}: {e.message.rstrip('.')}.{tail} "
                    f"Version {version} is kept: `pictograph local {self.kind}s rollback {self.name} --version "
                    f"{version}` tries that version again.",
                    details={"version": version, "previous": previous},
                ) from e
        pruned: list[str] = []
        deferred = False
        if prune:
            pruned, deferred = self.prune(keep, home=home, services=services)
        bundle = Bundle.load(self.dir, self.kind)
        return Switched(bundle, version, previous, pruned, service, deferred)

    def _undo(self, previous: str) -> bool:
        try:
            self.switch(previous)
        except (LocalInputError, LocalNotFoundError):
            return False
        return True


class _AppearedError(LocalConflictError):
    """A bundle of the name came into being while a new one was made: a version is added to it instead."""

    def __init__(self, name: str) -> None:
        super().__init__(f"A bundle named {name!r} came into being meanwhile.", code="appeared")


def _legacy_id(root: dict[str, Any]) -> str:
    """The id of a bundle from before versions: the time it was pulled (``20261129T100000Z``), else ``legacy``."""
    stamp = root.get("pulled_at")
    if isinstance(stamp, str):
        digits = re.sub(r"[^0-9]", "", stamp)
        if len(digits) >= 14:
            return f"{digits[:8]}T{digits[8:14]}Z"
    return "legacy"


def staging(home: LocalHome, kind: str, name: str) -> Path:
    """A fresh hidden folder beside the bundle's (``.<name>.pull-<random>``, never listed) to make a version in: on the
    bundle's own file system, so it is moved into place whole."""
    kind_dir = home.make(home.kind_dir(kind))
    folder = kind_dir / f".{name}.pull-{secrets.token_hex(4)}"
    folder.mkdir()
    return folder


def keep_version(
    home: LocalHome,
    kind: str,
    name: str,
    staged: Path,
    *,
    how: str,
    keep: int | None = None,
    prepare: Callable[[Bundle], Any] | None = None,
    services: Services | None = None,
    now: _dt.datetime | None = None,
    on_switched: Callable[[Switched], Any] | None = None,
) -> Switched:
    """``staged`` (a complete bundle made in :func:`staging`'s folder) kept as the newest version of the bundle
    ``name`` and made the one it runs. A new bundle's folder is made whole and moved into place; an existing one's
    version is moved into ``versions/<id>``, prepared there (``prepare``: Core ML makes its program for the path it
    is loaded from, so a version is prepared where it stays) while the bundle still runs the version before, then
    switched to (its service started again on it) and the versions past ``keep`` removed. ``on_switched`` is told what
    was done."""
    keep = check_keep(keep)
    versions = Versions(home.kind_dir(kind) / name, kind)
    switched: Switched | None = None
    if not (versions.dir / "bundle.json").is_file():
        try:
            version = versions.create(staged, how=how, now=now)
        except _AppearedError:
            pass
        else:
            if keep is not None:
                with versions.lock():
                    state = versions.state()
                    state["keep"] = keep
                    versions._write_state(state)
            state = versions.state()
            if prepare is not None:
                prepare(versions.version_bundle(versions.entry(state, version)))
            switched = Switched(Bundle.load(versions.dir, kind), version, None)
    if switched is None:
        version = versions.add(staged, how=how, now=now)
        lease = versions.take_lease(what=f"{how} of version {version}", holds=[version])
        try:
            if prepare is not None:
                state = versions.state()
                prepare(versions.version_bundle(versions.entry(state, version)))
            switched = versions.activate(home, version, keep=keep, services=services)
        finally:
            Versions.release(lease)
    if on_switched is not None:
        on_switched(switched)
    return switched


def rollback(
    home: LocalHome,
    kind: str,
    name: str,
    *,
    version: str | None = None,
    services: Services | None = None,
) -> Switched:
    """The bundle switched to ``version`` - by default the one it ran before the version it runs now - atomically, its
    service started again on it. Nothing is removed."""
    bundle = home.bundle(kind, name)
    versions = Versions(bundle.dir, kind)
    state = versions.state()
    current = state.get("current")
    if version is not None:
        target = versions.entry(state, version.strip())["id"]
    else:
        target = _previous(state)
        if target is None:
            raise LocalConflictError(
                f"{bundle.name} keeps no other version to roll back to (it keeps {current} alone).",
                code="no_previous_version",
                fix=f"`pictograph local {kind}s pull` brings a new version; each pull keeps the one before.",
            )
    if target == current:
        raise LocalConflictError(
            f"{bundle.name} runs version {target} already.", code="already_current"
        )
    return versions.activate(home, target, prune=False, services=services)


def _previous(state: dict[str, Any]) -> str | None:
    """The version the bundle ran before the one it runs now (still kept), else the newest kept one before it."""
    kept = [v["id"] for v in state["versions"]]
    current = state.get("current")
    history = [h[1] for h in state.get("history", []) if isinstance(h, list) and len(h) == 2]
    for v in reversed(history[:-1] if history and history[-1] == current else history):
        if v != current and v in kept:
            return str(v)
    others = [str(v) for v in kept if v != current]
    if current in kept:
        older = kept[: kept.index(current)]
        if older:
            return str(older[-1])
    return others[-1] if others else None


@contextlib.contextmanager
def lease(bundle: Bundle, *, what: str) -> Iterator[None]:
    """A run's lease on its bundle while it lives (the CLI's ``run --headless``, ``bench``): no version its engine
    may hold is removed meanwhile."""
    versions = Versions(bundle.dir, bundle.kind)
    taken = versions.take_lease(what=what)
    try:
        yield
    finally:
        Versions.release(taken)


__all__ = [
    "DEFAULT_KEEP",
    "LEGACY_FOLDER",
    "MAX_KEEP",
    "STATE_FILE",
    "VERSIONS_DIR",
    "Switched",
    "Versions",
    "check_keep",
    "keep_version",
    "lease",
    "new_id",
    "rollback",
    "root_manifest",
    "staging",
]
