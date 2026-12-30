"""What this device's engine has made ready of each model: its program, kept once by its content whatever runs it
(``LocalHome.programs_dir``, the silicon engine's; a Linux + CUDA device's plans are in Docker's volume, and what is kept here
of them is who built them).

Core ML makes a program again for every engine and every macOS, and TensorRT for every engine's image, so after an update the
next run of each model waits for it: 13 to 36 s on a Mac, a minute or two on a GPU. The local UI's hub makes them again as it
opens instead (:class:`Keeper`): in the background, one at a time, and never while something runs.
"""

from __future__ import annotations

import shutil
import threading
import time
from typing import TYPE_CHECKING, Any

from pictograph.local._bundle import KINDS, MODEL, Bundle, read_json, write_json
from pictograph.local._errors import LocalInputError, LocalNotFoundError
from pictograph.local._versions import Versions

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from pictograph.local._store import LocalHome

PREPARED_FILE = "prepared.json"
#: A program no bundle names is let go once it is this old: one being pulled now is named by its bundle a moment later.
QUIET_S = 3600.0
#: How often the keeper looks again whether what runs has ended.
WAIT_S = 5.0


def made_by(home: LocalHome, sha256: str) -> dict[str, Any] | None:
    """What last made the program ready, in the engine's own words; None when nothing has."""
    found = read_json(home.programs_dir / sha256 / PREPARED_FILE)
    return found if isinstance(found, dict) else None


def say_made(home: LocalHome, bundle: Bundle, by: dict[str, Any]) -> None:
    """Said once ``bundle``'s plans were built, for an engine that keeps them where only it looks (Linux + CUDA)."""
    for sha in _named(bundle):
        write_json(home.make(home.programs_dir / sha) / PREPARED_FILE, by)


def _named(bundle: Bundle) -> set[str]:
    return {str(m.get("sha256") or "").lower() for m in bundle.models} - {""}


def is_ready(home: LocalHome, bundle: Bundle, by: dict[str, Any]) -> bool:
    """Whether every program of ``bundle`` was made ready by ``by``, the engine that is here now."""
    named = _named(bundle)
    return bool(named) and all(made_by(home, sha) == by for sha in named)


def stale(home: LocalHome, by: dict[str, Any], accelerator: str) -> list[Bundle]:
    """The bundles to prepare so that every program that runs here is made by ``by`` (the engine that is here now): what runs
    first, each program once."""
    out: list[Bundle] = []
    seen: set[str] = set()
    for bundle in [*home.bundles(), *home.bundles(MODEL)]:
        if bundle.accelerator != accelerator:
            continue
        named = _named(bundle) - seen
        wanted = {sha for sha in named if made_by(home, sha) != by}
        seen |= named
        if wanted:
            out.append(bundle)
    return out


def prune(home: LocalHome, *, quiet_s: float = QUIET_S) -> list[str]:
    """The programs no version of anything here names, removed. Answers their SHA-256s."""
    root = home.programs_dir
    if not root.is_dir():
        return []
    named: set[str] = set()
    try:
        for kind in (*KINDS, MODEL):
            for bundle in home.bundles(kind):
                versions = Versions(bundle.dir, kind)
                for entry in versions.state()["versions"]:
                    models = versions.manifest_of(entry).get("models") or []
                    named |= {str(m.get("sha256") or "") for m in models if isinstance(m, dict)}
    except (LocalInputError, LocalNotFoundError):
        return []  # one that cannot be read may name any of them
    named = {sha.lower() for sha in named}
    gone = []
    for folder in root.iterdir():
        try:
            old = time.time() - folder.stat().st_mtime > quiet_s
        except OSError:
            continue
        if folder.is_dir() and old and folder.name not in named:
            shutil.rmtree(folder, ignore_errors=True)
            gone.append(folder.name)
    return gone


class Keeper:
    """Makes ready again, in the background, what an update of the engine or of the system left unmade."""

    def __init__(
        self,
        home: LocalHome,
        *,
        prepare: Callable[[Bundle], Any],
        busy: Callable[[], bool],
    ) -> None:
        self.home = home
        self._prepare = prepare
        self._busy = busy
        self._lock = threading.Lock()
        self._pending: frozenset[str] = frozenset()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def pending(self) -> frozenset[str]:
        """The programs still to be made ready, by SHA-256."""
        with self._lock:
            return self._pending

    def start(self, bundles: Iterable[Bundle]) -> None:
        """Begins on ``bundles`` (:func:`stale`'s)."""
        todo = list(bundles)
        self._say(todo)
        if todo:
            self._thread = threading.Thread(
                target=self._run, args=(todo,), name="pictograph-local-programs", daemon=True
            )
            self._thread.start()

    def _say(self, todo: list[Bundle]) -> None:
        with self._lock:
            self._pending = frozenset(sha for b in todo for sha in _named(b))

    def _run(self, todo: list[Bundle]) -> None:
        while todo and not self._stop.is_set():
            if self._busy():
                self._stop.wait(WAIT_S)
                continue
            bundle = todo[0]
            if bundle.dir.is_dir():  # deleted since: nothing to make ready
                self._prepare(bundle)
            todo.pop(0)
            self._say(todo)

    def wait(self, timeout: float | None = None) -> None:
        """Until it has gone through them all (a test's)."""
        if self._thread is not None:
            self._thread.join(timeout)

    def stop(self) -> None:
        self._stop.set()


__all__ = ["PREPARED_FILE", "Keeper", "is_ready", "made_by", "prune", "say_made", "stale"]
