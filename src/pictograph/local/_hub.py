"""The CLI's hub: the local UI and its API on ``http://127.0.0.1:<port>/`` (pictograph-local's README, "The local
UI's API"). Python's own ``ThreadingHTTPServer``; nothing else.

Who may talk to it:

- **127.0.0.1 alone**, port 8370 by default (a free one when 8370 is taken; a port asked for is never swapped).
- **Its own name in ``Host``** (``127.0.0.1:<port>`` or ``localhost:<port>``), else 403 - for the page too: a site
  rebinding its own name to 127.0.0.1 must not read the hub (DNS rebinding).
- **The token**: one per hub start, never in a page the hub serves. The CLI prints a link carrying it in its fragment
  (``/#token=...``, which no request sends) for a person to click, and opens a browser at a one-time code instead
  (``/#code=...``: a browser's command line is every user's to read), which the page exchanges for the token
  (``POST /api/local/token``: taken once, within 60 s, the one call made without the token); the page keeps the token
  once the hub took it and takes either out of the address bar. It is required in ``X-Pictograph-Local`` on every other
  API request (401). No CORS: a page of another site can neither send that header nor read an answer; a request whose
  ``Origin`` is not the hub's own is refused (403).

What it serves: the UI's files - the wheel's ``pictograph/local/ui/`` (filled when the SDK is published), or
``PICTOGRAPH_LOCAL_UI=<dir>`` - with ``index.html`` for a path with no extension (the app routes it), never a file
outside that folder; a short page saying the UI is not bundled when there is none. The API under ``/api/local/``;
its errors are ``{"detail": "..."}`` (and a ``code``); its lists ``{"data": [...], "pagination": {...}}``.

Engine sessions: one per bundle, started by ``POST .../session`` (``--keep-open``, its log under the home, its own
token, the hub's page as the one other origin it lets open its WebSocket), followed by its stdout lines (its runs'
states), all ended when the hub closes.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hmac
import json
import mimetypes
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from pictograph._version import __version__
from pictograph.exceptions import PictographError
from pictograph.local import (
    _device,
    _doctor,
    _engine,
    _facts,
    _library,
    _media,
    _programs,
    _workflows,
)
from pictograph.local._bundle import MODEL, Bundle, check_kind, check_name, check_source, shown
from pictograph.local._errors import (
    LOCAL_DOCS,
    EngineError,
    EngineNotFoundError,
    EngineUnsupportedError,
    LocalConflictError,
    LocalInputError,
    LocalNotFoundError,
)
from pictograph.local._logfiles import BatchIndex, LruCache, RunFolder, recent
from pictograph.local._records import (
    MAX_PAGE as RECORDS_MAX_PAGE,
    as_time,
    list_of,
    page_answer,
    parse_time,
    query_of,
    read_page as read_records,
)
from pictograph.local._runlog import (
    DEFAULT_PAGE,
    MAX_PAGE,
    SummaryState,
    filters_for,
    read_summary,
    run_log_page,
)
from pictograph.local._service import Services, restart_services, start_service
from pictograph.local._store import LocalHome
from pictograph.local._versions import Versions

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pictograph.client import Client
    from pictograph.local._names import LogNames

DEFAULT_PORT = 8370
UI_ENV = "PICTOGRAPH_LOCAL_UI"
TOKEN_HEADER = "X-Pictograph-Local"  # noqa: S105 - a header's name, not a token
#: A file handed to a bundle (``POST .../media``) names itself here, percent-encoded: a header carries no other text.
MEDIA_NAME_HEADER = "X-Pictograph-Local-Name"
API_PREFIX = "/api/local"
#: The largest request body the API reads.
MAX_BODY = 1 << 20
#: A connection that sends or reads nothing for this long is closed (an idle keep-alive, a stalled upload, a client
#: that never finishes its request): no thread is held by one forever (the pre-release review's L5). Per socket read or
#: write, so a steady upload of any length goes through.
IDLE_TIMEOUT_S = 60.0
#: Connections open at once; one past it is closed as it arrives. A page holds a handful (a browser opens at most six
#: to a host), so only a flood ever meets it (L5).
MAX_CONNECTIONS = 64
#: How long a session's engine may take to listen (its models compiled and loaded: the first time, a minute or more).
READY_TIMEOUT_S = 300.0
#: A run with no summary whose log was written this recently is still running (in another process: a headless run).
LIVE_WITHIN_S = 10.0
#: What runs of a bundle now, as the page's cards read it (:meth:`Hub.live`), and the states it has.
LIVE_KEYS = ("state", "run", "source", "started_at", "results_per_second", "error")
LIVE_STATES = ("opening", "running", "waiting")
#: A session a page started ends once no page has held its WebSocket for this long (a page that went away - a killed
#: browser - sends no DELETE): the engine says how many pages hold it each second - in a run's `run_stats`, and while
#: idle in a `pages` line.
UNWATCHED_S = 10.0
#: Runs whose logs the hub keeps read between requests - each one's batch index and its summary so far, the least
#: recently asked for let go first: a week's batch index is some 40 MB (its columns: pictograph.local._logfiles), so a
#: few.
RUNS_KEPT = 4
#: Runs whose rows (the runs route's) the hub keeps counted between requests, so a running run's batch index is read
#: as it grows, never again whole: each is its counts alone.
ROWS_KEPT = 64
#: The runs a session keeps the beginning of (the newest): a camera that drops begins a run each time, for weeks.
BEGUN_KEPT = 100
#: The finished pulls the hub keeps to answer (the newest): a pull still going is never let go.
JOBS_KEPT = 100
#: How long a one-time code a browser was opened with may be exchanged for the hub's token (:meth:`Hub.open_url`).
CODE_TTL_S = 60.0
#: The UI's own policy: its scripts, styles and fonts from this server alone, its WebSocket to this device's engines.
PAGE_CSP = (
    "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; font-src 'self' data:; media-src 'self' blob:; worker-src 'self' blob:; "
    "connect-src 'self' ws://127.0.0.1:* ws://localhost:*; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)

_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".map": "application/json",
    ".svg": "image/svg+xml",
    ".wasm": "application/wasm",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
    ".webmanifest": "application/manifest+json",
}

NOT_BUNDLED = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pictograph local</title>
<style>body{{font-family:system-ui,sans-serif;max-width:40rem;margin:3rem auto;padding:0 1rem;line-height:1.5}}
code{{font-family:ui-monospace,monospace}}</style>
</head>
<body>
<h1>Pictograph local</h1>
<p>This install of pictograph has no local UI. Runs still work headless:
<code>pictograph local deployments run NAME --headless</code>.</p>
<p>The hub's API answers at <code>{api}/</code>.</p>
</body>
</html>
"""


def ui_dir() -> Path | None:
    """The UI's folder: ``PICTOGRAPH_LOCAL_UI``, else the wheel's ``pictograph/local/ui/``; None when neither holds
    an ``index.html``."""
    named = os.environ.get(UI_ENV, "").strip()
    folder = Path(named).expanduser() if named else Path(__file__).with_name("ui")
    return folder if (folder / "index.html").is_file() else None


# ------------------------------------------------------------------------------------------------------- sessions


class Session:
    """A bundle's engine session: the engine kept open (``--keep-open``), its port once it listens, its runs' states
    from its stdout. A CUDA bundle's engine is a container given what its source needs (``reach``, :class:`Reach`): a
    source it does not reach starts it again in a container that does (:meth:`relaunch`), the session the same."""

    def __init__(
        self,
        hub: Hub,
        bundle: Bundle,
        engine: Path,
        source: str | None,
        *,
        reach: str | None = None,
        confidence: float | None = None,
        max_rate: float | None = None,
        seconds: float | None = None,
        camera_format: str | None = None,
        once: bool = False,
        reconnect: bool = False,
        end_when_unwatched: bool = False,
        gpu: str | None = None,
    ) -> None:
        self.hub = hub
        self.bundle = bundle
        self.engine = engine
        self.kind, self.name = bundle.kind, bundle.name
        self.end_when_unwatched = end_when_unwatched
        # Whether a page has held it. A page's session started with no source runs only what a page sends over its own
        # socket (it connects as it starts the session), so its every run had a page: one gone in its first second,
        # before any `run_stats` counted it, is still a page gone. Started with a source, a run needs no page: a page
        # must be seen first.
        self._watched = end_when_unwatched and source is None
        self._unwatched_since: float | None = None
        self._ending = False
        #: When this hub saw each run begin (``run`` id -> ISO time) and its source: a running run's row. The newest
        #: BEGUN_KEPT (an older run's row says when its folder was made).
        self.begun: dict[str, dict[str, Any]] = {}
        self.token = secrets.token_urlsafe(32)
        self.ready = threading.Event()
        self.port: int | None = None
        self.error: str | None = None
        self.run: dict[str, Any] | None = None
        self.stats: dict[str, Any] | None = None
        #: The engine's `proof` lines: each platform program held to the trained model's answer as it opened (before it
        #: listens, so before any subscriber).
        self.proofs: list[dict[str, Any]] = []
        self.started_at = time.time()
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        self.logs = hub.home.make(hub.home.logs_dir(bundle.kind, bundle.name))
        # the run's own flags alone: the engine reads the bundle's settings.json itself, and applies a change to it
        # (the page's Configuration, `pictograph local ... update`) while it runs
        self._flags: dict[str, Any] = {
            "confidence": confidence,
            "max_rate": max_rate,
            "seconds": seconds,
            "camera_format": camera_format,
            "once": once,
            "reconnect": reconnect,
        }
        self.reach = self._reach_of(source or reach)
        #: The GPU a CUDA session's engine is pinned to (checked by its caller), kept by a relaunch
        self.gpu = gpu
        #: Engines this session ended to start again (:meth:`relaunch`): their end is not the session's.
        self._retired: set[_engine.EngineProcess] = set()
        self._relaunching = False
        self._launching = threading.Lock()
        # its lease on the bundle's versions while it lives: no version its engine may hold (the one current as it
        # opens, and any it opens again on) is removed by a pull meanwhile (pictograph.local._versions)
        self._lease: Path | None = Versions(bundle.dir, bundle.kind).take_lease(
            what=f"the local UI's session of {bundle.name}"
        )
        try:
            self.process = self._launch(source)
        except BaseException:
            self._release_lease()
            raise

    def _release_lease(self) -> None:
        lease, self._lease = self._lease, None
        Versions.release(lease)

    def _reach_of(self, source: str | None) -> _engine.Reach | None:
        """What a CUDA container needs for ``source`` (None for the silicon engine: it opens what this device opens)."""
        if self.bundle.accelerator != "cuda":
            return None
        return _engine.Reach.of(source, holds=(self.bundle.dir, self.logs))

    def _launch(self, source: str | None) -> _engine.EngineProcess:
        args = _engine.run_args(
            self.bundle.dir,
            source=source,
            keep_open=True,
            port=0,
            allow_origins=self.hub.origins(),
            log_dir=self.logs,
            **self._flags,
        )
        command = _engine.engine_command(
            self.engine,
            args,
            accelerator=self.bundle.accelerator,
            bundle_dir=self.bundle.dir,
            log_dir=self.logs,
            source=source,
            reach=self.reach,
            offline=self.hub.home.offline,
            gpu=self.gpu,
            device_dir=self.hub.home.device_dir,
        )
        process = _engine.EngineProcess(
            command.program, command.args, token=self.token, env=command.env, on_line=self._on_line
        )
        self.process = process
        threading.Thread(
            target=self._watch, args=(process,), name=f"pictograph-local-{self.name}", daemon=True
        ).start()
        return process

    def reaches(self, source: str) -> bool:
        """Whether this session's engine opens ``source`` (checked words): the silicon engine any, a CUDA container what
        it was given."""
        if self.reach is None:
            return True
        return self.reach.covers(_engine.Reach.of(source, holds=(self.bundle.dir, self.logs)))

    def relaunch(self, *, reach: str, source: str | None = None) -> None:
        """A CUDA session's engine started again in a container that reaches ``reach`` (a source the one before could not
        open): the run going ends with its log sealed, and the page connects again at the new engine's port
        (:meth:`describe`). ``source``: the new engine's first run."""
        with self._launching:
            old = self.process
            self._retired.add(old)
            self._relaunching = True
            try:
                self.ready.clear()
                self.port = None
                self.error = None
                self._unwatched_since = None
                self.reach = self._reach_of(reach)
                old.end()
                self._launch(source)
            except Exception:
                # no engine to start again (Docker gone): the session ends, and whoever waits for it learns so at once
                self.ready.set()
                self.hub.sessions.forget(self)
                self._release_lease()
                raise
            finally:
                self._relaunching = False

    def __repr__(self) -> str:
        return f"Session({self.kind!r}, {self.name!r}, port={self.port})"

    @property
    def alive(self) -> bool:
        return self._relaunching or self.process.alive

    def subscribe(self, listener: Callable[[dict[str, Any]], None]) -> None:
        """Each line the engine says from now on (``run``, ``run_stats``, ...), on its reader thread."""
        self._listeners.append(listener)

    def _on_line(self, line: dict[str, Any]) -> None:
        kind = line.get("type")
        if kind == "ready":
            with contextlib.suppress(TypeError, ValueError):
                self.port = int(line.get("port") or 0) or None
            self.ready.set()
        elif kind == "run":
            self.run = line
            run = line.get("run")
            if line.get("state") == "opening":
                self._unwatched_since = None  # each run has its own grace
            if (
                line.get("state") in ("opening", "running")
                and isinstance(run, str)
                and run not in self.begun
            ):
                self.begun[run] = {"started_at": _iso_now(), "source": line.get("source")}
                while len(self.begun) > BEGUN_KEPT:
                    del self.begun[next(iter(self.begun))]
        elif kind == "run_stats":
            self.stats = line
            self._watch_pages(line.get("pages"))
        elif kind == "pages":
            self._watch_pages(line.get("pages"))
        elif kind == "proof":
            self.proofs.append(line)
        elif kind == "error":
            self.error = str(line.get("message") or "the engine failed")
        for listener in list(self._listeners):
            with contextlib.suppress(Exception):
                listener(line)

    def _watch_pages(self, pages: Any) -> None:
        """A session a page started ends once no page has held it for UNWATCHED_S after one had (each second's
        ``run_stats``, or while idle each second's ``pages`` line, say how many pages hold it)."""
        if not isinstance(pages, int) or isinstance(pages, bool):
            return
        if pages > 0:
            self._watched, self._unwatched_since = True, None
            return
        if not (self._watched and self.end_when_unwatched) or self._ending:
            return
        now = time.monotonic()
        if self._unwatched_since is None:
            self._unwatched_since = now
        elif now - self._unwatched_since >= UNWATCHED_S:
            self._ending = True
            threading.Thread(
                target=self.hub.sessions.end_session, args=(self,), daemon=True
            ).start()

    def _watch(self, process: _engine.EngineProcess) -> None:
        process.wait_ended()
        if process in self._retired or process is not self.process:
            return  # an engine this session ended to start again: the session goes on
        self.ready.set()  # whoever waits for it to listen learns it will not
        self.hub.sessions.forget(self)
        self._release_lease()  # its engine is gone: it holds no version any more

    def wait_ready(self, timeout: float = READY_TIMEOUT_S) -> None:
        """Until the engine listens; :class:`EngineError` when it ends first or takes longer than ``timeout``."""
        if not self.ready.wait(timeout):
            self.process.end()
            raise EngineError(f"The engine did not open {self.name} within {int(timeout)} s.")
        if self.port is None:
            said = self.error or self.process.stderr_tail(5) or f"exit {self.process.returncode}"
            raise EngineError(
                f"The engine could not open {self.name}: {said}",
                details={"exit": self.process.returncode},
            )

    @property
    def ws(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws?token={urllib.parse.quote(self.token, safe='')}"

    def engine_session(self) -> dict[str, Any]:
        """The engine's own ``GET /api/session``: ``{session, state}``."""
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/session", headers={TOKEN_HEADER: self.token}
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=10) as answer:
                found = json.loads(answer.read())
        except (OSError, ValueError, urllib.error.URLError) as e:
            raise EngineError(f"The engine of {self.name} did not answer: {e}") from e
        return found if isinstance(found, dict) else {}

    def describe(self) -> dict[str, Any]:
        """What ``POST .../session`` answers: where the page connects and what the engine says it is (its last run line
        with its source's password hidden)."""
        found = self.engine_session()
        return {
            "ws": self.ws,
            "session": found.get("session"),
            "state": found.get("state"),
            "run": shown_row(self.run),
            "proofs": [
                {k: p.get(k) for k in ("model", "passed", "kind", "words")} for p in self.proofs
            ],
        }

    def control(self, message: Mapping[str, Any]) -> None:
        """Send the engine one control message (``{"type": "source", "source": ...}``) as the page does."""
        from websockets.sync.client import connect
        from websockets.typing import Origin

        sock = socket.create_connection(("127.0.0.1", int(self.port or 0)), timeout=10)
        try:
            with connect(
                self.ws, sock=sock, origin=Origin(self.hub.origins()[0]), open_timeout=10
            ) as ws:
                ws.send(json.dumps(dict(message)))
        except Exception as e:
            raise EngineError(
                f"The engine of {self.name} did not take {message.get('type')}: {e}"
            ) from e
        finally:
            with contextlib.suppress(OSError):
                sock.close()

    def end(self) -> None:
        self.process.end()


class Sessions:
    """The hub's engine sessions, one per bundle."""

    def __init__(self, hub: Hub) -> None:
        self.hub = hub
        self._lock = threading.Lock()
        self._by: dict[tuple[str, str], Session] = {}

    def get(self, kind: str, name: str) -> Session | None:
        with self._lock:
            found = self._by.get((kind, name))
        return found if found is not None and found.alive else None

    def all(self) -> list[Session]:
        with self._lock:
            return [s for s in self._by.values() if s.alive]

    def forget(self, session: Session) -> None:
        with self._lock:
            if self._by.get((session.kind, session.name)) is session:
                del self._by[(session.kind, session.name)]

    def start(
        self,
        kind: str,
        name: str,
        *,
        source: str | None = None,
        reach: str | None = None,
        confidence: float | None = None,
        max_rate: float | None = None,
        seconds: float | None = None,
        camera_format: str | None = None,
        once: bool = False,
        reconnect: bool = False,
        end_when_unwatched: bool = False,
        gpu: str | None = None,
    ) -> Session:
        """The bundle's session - the one open, or one started now (``source``: its first run's; an open session is
        switched to it) - once its engine listens. ``reach``: a source the page will send it (a CUDA container is given
        what that source needs: one open that does not reach it is started again, :meth:`Session.relaunch`).
        ``confidence`` / ``max_rate`` override the bundle's settings for a session started now; ``seconds`` ends it after
        that long; ``camera_format`` tunes its camera sources (``1280x720@30`` by default, the engine's); ``once``: its
        files play once, where a page's loop; ``reconnect``: a camera or stream that drops is opened again, where a
        page's run ends; ``gpu`` pins a CUDA session's engine to one GPU (:func:`pictograph.local._engine.check_gpu`).
        409 when the bundle's accelerator is not on this device."""
        bundle = self.hub.ready(kind, name)
        gpu = _engine.check_gpu(gpu, accelerator=bundle.accelerator)
        with self._lock:
            held = self._by.get((kind, bundle.name))
        if (
            kind == _workflows.KIND
            and held is not None
            and held.bundle.local_version != bundle.local_version
        ):
            self.end(kind, bundle.name)  # changed since its session opened: it runs what was saved
        if source is not None:
            source = check_source(source)
        if reach is not None:
            reach = check_source(reach)
        needed = source or reach
        with self._lock:
            open_now = self._by.get((kind, bundle.name))
            if open_now is not None and not open_now.alive:
                open_now = None
            if open_now is None:
                if Services(self.hub.home).running(kind, bundle.name):
                    raise LocalConflictError(
                        f"{bundle.name} runs as a service on this device: stop the service to run here.",
                        code="running_as_service",
                    )
                engine = self.hub.engine_for(bundle)
                session = Session(
                    self.hub,
                    bundle,
                    engine,
                    source,
                    reach=reach,
                    confidence=confidence,
                    max_rate=max_rate,
                    seconds=seconds,
                    camera_format=camera_format,
                    once=once,
                    reconnect=reconnect,
                    end_when_unwatched=end_when_unwatched,
                    gpu=gpu,
                )
                self._by[(kind, bundle.name)] = session
                fresh = True
            else:
                session, fresh = open_now, False
        relaunched = False
        if not fresh and needed is not None and not session.reaches(needed):
            # a CUDA container is given what its source needs and nothing more: a source it does not reach (another
            # camera, a file in another folder) is opened by a container that does
            session.relaunch(reach=needed, source=source)
            relaunched = True
        try:
            session.wait_ready()
        except EngineError:
            self.forget(session)
            raise
        if source is not None and not fresh and not relaunched:
            session.control({"type": "source", "source": source})
        return session

    def end_session(self, session: Session) -> None:
        """End this one session (a page that went away): forgotten, then ended."""
        self.forget(session)
        session.end()

    def end(self, kind: str, name: str) -> bool:
        with self._lock:
            session = self._by.pop((kind, name), None)
        if session is None or not session.alive:
            return False
        session.end()
        return True

    def end_all(self) -> None:
        with self._lock:
            sessions = list(self._by.values())
            self._by.clear()
        threads = [threading.Thread(target=s.end, daemon=True) for s in sessions]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=_engine.END_GRACE_S + 15)


# ------------------------------------------------------------------------------------------------------- the hub


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False
    hub: Hub

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._slots = threading.BoundedSemaphore(MAX_CONNECTIONS)

    def process_request(self, request: Any, client_address: Any) -> None:
        # a connection past MAX_CONNECTIONS is closed as it arrives, never queued on a thread of its own
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


class Jobs:
    """The page's pulls and refreshes, each on a thread of its own (a platform build can take minutes): read by the
    page as they go (``GET /api/local/jobs/{id}``) - ``waiting`` (the platform builds the program), ``downloading``,
    ``preparing`` (the engine makes it ready here), then ``done`` or ``failed``."""

    def __init__(self, hub: Hub) -> None:
        self.hub = hub
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            found = self._jobs.get(job_id)
            if found is None:
                raise LocalNotFoundError("There is no such pull.")
            return dict(found)

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(j)
                for j in sorted(self._jobs.values(), key=lambda j: j["started_at"], reverse=True)
            ]

    def _set(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            self._jobs[job_id].update(changes)
            if changes.get("state") in ("done", "failed"):
                # The JOBS_KEPT pulls that ended last are kept - one that just ended is the newest (its page reads
                # how it ended) - and those that ended first go; one still going, always.
                self._jobs[job_id] = self._jobs.pop(job_id)
                finished = [
                    j for j, job in self._jobs.items() if job["state"] in ("done", "failed")
                ]
                for gone in finished[: max(0, len(finished) - JOBS_KEPT)]:
                    del self._jobs[gone]

    def start(
        self,
        kind: str,
        ref: str,
        *,
        model: bool,
        name: str | None,
        accelerator: str | None,
        precision: str | None,
        fork: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        """A pull begun: ``ref`` of the platform kept as ``name`` (``kind="model"``: a model added to the device; a model as
        a deployment when ``model``); with ``fork`` (``(organization, model)``: an Explore model) the organization's copy
        of the public model is what is pulled, made first when it has none."""
        home = self.hub.home
        home.require_connected("Pulling")
        chosen = accelerator or _doctor.device_accelerator()
        if chosen not in ("silicon", "cuda"):
            raise LocalConflictError(
                "This device is neither a Mac with Apple silicon nor an NVIDIA GPU with Docker: name the "
                "accelerator to pull for.",
                code="no_accelerator",
            )
        if precision not in (None, "fp16", "fp32"):
            raise LocalInputError("The precision is fp16 or fp32.", code="invalid_body")
        client = self.hub.client()
        job_id = secrets.token_hex(6)
        job: dict[str, Any] = {
            "id": job_id,
            "kind": kind,
            "ref": ref,
            "model": model,
            "name": name,
            "state": "waiting",
            "message": None,
            "progress": None,
            "bundle": None,
            "prepared": None,
            "error": None,
            "started_at": _now(),
        }
        with self._lock:
            self._jobs[job_id] = job
        threading.Thread(
            target=self._run,
            args=(job_id, client, kind, ref, model, name, chosen, precision, fork),
            name=f"pictograph-local-pull-{job_id}",
            daemon=True,
        ).start()
        return dict(job)

    def _run(
        self,
        job_id: str,
        client: Client,
        kind: str,
        ref: str,
        model: bool,
        name: str | None,
        accelerator: str,
        precision: str | None,
        fork: tuple[str, str] | None,
    ) -> None:
        from pictograph.local._prepare import prepare_bundle
        from pictograph.local._pull import pull
        from pictograph.local._registry import own_copy

        home = self.hub.home

        def waiting(_delay: float, _waited: float, message: str) -> None:
            self._set(job_id, state="waiting", message=message)

        def progress(_label: str, done: int, total: int) -> None:
            self._set(job_id, state="downloading", progress={"done": done, "total": total})

        prepared: dict[str, Any] = {}

        def prepare(version: Bundle) -> None:
            # the new version made ready where it stays, while the bundle still runs the one before it
            self._set(job_id, state="preparing", message=None, bundle=version.summary())
            done = prepare_bundle(version, home)
            prepared.update(state=done.state, ms=done.ms, error=done.error)

        try:
            if fork is not None:
                self._set(job_id, state="waiting", message="Adding the model to your organization")
                # asked only while connected: a device switched offline since the pull began sends nothing (the pull
                # itself asks the same before each of its requests)
                home.require_connected("Adding the model to your organization")
                ref = own_copy(client, fork[0], fork[1])
            bundle = pull(
                client,
                home,
                kind,
                ref,
                name=name,
                model=model,
                accelerator=accelerator,  # type: ignore[arg-type]
                precision=precision,  # type: ignore[arg-type]
                on_wait=waiting,
                progress=progress,
                prepare=prepare,
            )
            self._set(
                job_id,
                state="done",
                prepared=dict(prepared) or None,
                bundle=home.bundle(bundle.kind, bundle.name).summary(),
            )
        except PictographError as e:
            self._set(job_id, state="failed", error=e.message)
        except Exception as e:  # a pull's thread never dies unsaid
            traceback.print_exc(file=sys.stderr)
            self._set(job_id, state="failed", error=f"The pull failed: {type(e).__name__}.")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class _KeptRun:
    """A run's log as the hub has read it: its folder (its batch index) and its summary so far."""

    def __init__(self, folder: RunFolder) -> None:
        self.folder = folder
        self.summary = SummaryState()


class Hub:
    """The hub: a server on 127.0.0.1, its token, its sessions."""

    def __init__(
        self,
        home: LocalHome | None = None,
        *,
        port: int | None = None,
        client: Callable[[], Client] | None = None,
    ) -> None:
        self.home = home or LocalHome()
        self.token = secrets.token_urlsafe(32)
        #: The one-time codes a browser was opened with (:meth:`open_url`), each until its deadline (monotonic).
        self._codes: dict[str, float] = {}
        self._codes_lock = threading.Lock()
        self.sessions = Sessions(self)
        self.jobs = Jobs(self)
        self.keeper = _programs.Keeper(
            self.home,
            prepare=self.prepare,
            busy=lambda: any(s.alive for s in self.sessions.all()),
        )
        # the platform's client, made when a connected page first asks (the CLI's: its API key's)
        self._client_factory = client
        self._engine: Path | None = None
        self._engine_info: dict[str, Any] | None = None
        self._engine_said: dict[str, Any] = {}
        # each run's log as read so far, by its folder's path: a few runs' (each holds its batch index), and many
        # runs' row counts (each its counts alone)
        self._runs: LruCache[_KeptRun] = LruCache(RUNS_KEPT)
        self._rows: LruCache[BatchIndex] = LruCache(ROWS_KEPT)
        self._thread: threading.Thread | None = None
        self.server = self._bind(port)
        self.server.hub = self

    @staticmethod
    def _bind(port: int | None) -> _Server:
        if port is not None:
            try:
                return _Server(("127.0.0.1", port), _Handler)
            except OSError as e:
                raise LocalConflictError(
                    f"Port {port} of 127.0.0.1 is taken: {e.strerror or e}.",
                    code="port_taken",
                    fix="Pass another --port, or none (8370, else a free one).",
                ) from e
        try:
            return _Server(("127.0.0.1", DEFAULT_PORT), _Handler)
        except OSError:
            return _Server(("127.0.0.1", 0), _Handler)

    @property
    def port(self) -> int:
        return int(self.server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    @property
    def link(self) -> str:
        """The UI's address as the CLI prints it for a person to click: the hub's token in its fragment (``#token=``),
        which a browser never sends to any server - the page keeps it, and the hub serves it to no one. A browser the
        CLI opens itself is given :meth:`open_url` instead (a browser's command line is every user's to read)."""
        return f"{self.url}#token={urllib.parse.quote(self.token, safe='')}"

    def _page(self, kind: str | None, name: str | None, view: str) -> str:
        if kind is None or name is None:
            return self.url
        bundle = f"{urllib.parse.quote(kind, safe='')}/{urllib.parse.quote(name, safe='')}"
        return f"{self.url}?bundle={bundle}&view={urllib.parse.quote(view, safe='')}"

    def page_url(self, kind: str, name: str, view: str = "run") -> str:
        """A bundle's page in the UI, as the CLI prints it: ``/?bundle=<kind>/<name>&view=run#token=...`` (its Run view;
        ``configuration``, ``logs``)."""
        return f"{self._page(kind, name, view)}#token={urllib.parse.quote(self.token, safe='')}"

    def open_url(self, kind: str | None = None, name: str | None = None, view: str = "run") -> str:
        """The UI's address as the CLI opens a browser at it (a bundle's page with ``kind`` and ``name``): a one-time code
        in its fragment (``#code=``), never the token - every user of the device can read a browser's command line. The
        page exchanges it for the token (``POST /api/local/token``) once, within CODE_TTL_S of this call."""
        code = secrets.token_urlsafe(32)
        with self._codes_lock:
            self._codes[code] = time.monotonic() + CODE_TTL_S
        return f"{self._page(kind, name, view)}#code={urllib.parse.quote(code, safe='')}"

    def redeem(self, code: str) -> str | None:
        """The token for a code :meth:`open_url` minted, used now (never again) and not expired; None for any other."""
        now = time.monotonic()
        offered = code.encode("utf-8")
        with self._codes_lock:
            for minted, deadline in list(self._codes.items()):
                if deadline < now:
                    del self._codes[minted]
            found = next(
                (m for m in self._codes if hmac.compare_digest(m.encode("utf-8"), offered)), None
            )
            if found is None:
                return None
            del self._codes[found]
        return self.token

    def origins(self) -> list[str]:
        return [f"http://127.0.0.1:{self.port}", f"http://localhost:{self.port}"]

    def hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}", f"[::1]:{self.port}"}

    def start(self) -> Hub:
        self._thread = threading.Thread(
            target=self.server.serve_forever, name="pictograph-local-hub", daemon=True
        )
        self._thread.start()
        return self

    def close(self) -> None:
        """Every session ended, then the server."""
        self.keeper.stop()
        self.sessions.end_all()
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self) -> Hub:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---------------------------------------------------------------------------------------------- what it knows

    def client(self) -> Client:
        """The platform's client, for a connected page's registry and pulls; refused offline before it is made."""
        self.home.require_connected("Reaching your organization")
        if self._client_factory is None:
            raise LocalConflictError(
                "This hub was started without the platform: `pictograph local ui` starts a connected one, with your API key.",
                code="no_client",
            )
        try:
            return self._client_factory()
        except PictographError as e:
            raise LocalConflictError(
                f"Your organization cannot be reached: {e.message}",
                code="no_api_key",
                fix="`pictograph login` stores an API key; `--api-key` names one.",
            ) from e

    def has_key(self) -> bool:
        """Whether this hub was started with an API key to ask the platform with; nothing is asked."""
        if self._client_factory is None:
            return False
        try:
            self._client_factory().close()
        except PictographError:
            return False
        return True

    def engine(self) -> Path:
        if self._engine is None:
            self._engine = _engine.find_engine()
        return self._engine

    def engine_info(self) -> dict[str, Any]:
        """The silicon engine as the page reads it: ``state`` ``ready`` (its ``path`` and what its ``version`` says),
        ``missing`` (not installed), ``unsupported`` (this Mac cannot run it), ``failed`` (it did not answer) or
        ``none`` (no Mac: a Linux + CUDA device runs Docker) - and, when it is not ready, ``detail`` (why), ``fix`` (what to
        do) and ``docs_url``. Found once ready; asked again otherwise (one installed meanwhile is found)."""
        if self._engine_info is not None:
            return self._engine_info
        try:
            path = self.engine()
        except EngineUnsupportedError as e:
            return {
                "state": "unsupported",
                "detail": e.message,
                "fix": e.fix,
                "docs_url": e.docs_url,
            }
        except EngineNotFoundError as e:
            if _doctor.device().get("system") != "macOS":
                return {"state": "none"}
            # the one command, whole (the page offers it to copy): the CLI's error says it with its reason
            fix = f"pip install '{_engine.engine_requirement()}'"
            return {"state": "missing", "detail": e.message, "fix": fix, "docs_url": e.docs_url}
        try:
            said = _engine.version(path)
        except EngineError as e:
            return {
                "state": "failed",
                "path": str(path),
                "detail": f"The engine at {path} did not answer: {e.message}",
                "fix": f"pip install --force-reinstall '{_engine.engine_requirement()}'",
                "docs_url": _errors_install_docs(),
            }
        self._engine_info = {
            "state": "ready",
            "path": str(path),
            "version": said.get("version"),
            "engine": said.get("engine"),
            "accelerator": said.get("accelerator"),
        }
        self._engine_said = said
        return self._engine_info

    def signature(self) -> dict[str, Any]:
        """What this device's engine signs a program it made ready with; empty when it says none, or is not here."""
        from pictograph.local._prepare import signature

        accelerator = _doctor.device_accelerator()
        if accelerator not in ("silicon", "cuda"):
            return {}
        if accelerator == "silicon":
            self.engine_info()
        try:
            return signature(accelerator, self._engine_said)
        except EngineNotFoundError:
            return {}

    def prepare(self, version: Bundle) -> None:
        """A version just made here, made ready where it stays: nothing to do when this engine made each of its programs
        ready before."""
        from pictograph.local._prepare import prepare_bundle

        by = self.signature()
        if by and _programs.is_ready(self.home, version, by):
            return
        prepare_bundle(version, self.home)

    def ready(self, kind: str, name: str, *, serving: bool = False) -> Bundle:
        """The bundle an engine is about to run (:func:`pictograph.local._workflows.to_run`). One that runs as a service keeps
        the version it runs, unless it is its service that is started (``serving``)."""
        services = Services(self.home)
        if not serving and services.running(kind, name):
            return self.home.bundle(kind, name)
        return _workflows.to_run(self.home, kind, name, prepare=self.prepare, services=services)

    def keep_ready(self) -> None:
        """Every model here made ready again after an update of the engine or of the system, in the background, and what
        nothing here names any more let go: the local UI's hub does it as it opens."""
        threading.Thread(
            target=self._keep_ready, name="pictograph-local-keep-ready", daemon=True
        ).start()

    def _keep_ready(self) -> None:
        try:
            _programs.prune(self.home)
            by, accelerator = self.signature(), _doctor.device_accelerator()
            if by and accelerator is not None:
                self.keeper.start(_programs.stale(self.home, by, accelerator))
        except (PictographError, OSError):
            traceback.print_exc(file=sys.stderr)  # a run prepares what it needs itself

    def preparing(self) -> frozenset[str]:
        """The programs being made ready again, by SHA-256."""
        return self.keeper.pending

    def engine_for(self, bundle: Bundle) -> Path:
        """The engine to run ``bundle`` with (a CUDA bundle's: Docker, running the CUDA engine's image); 409 when its
        accelerator is not on this device."""
        if bundle.accelerator == "cuda":
            if not _doctor.cuda_present():
                raise LocalConflictError(
                    f"{bundle.name} is a CUDA bundle, for an NVIDIA GPU and Docker, and this device lacks one of the two.",
                    code="accelerator_unavailable",
                    fix="Use a device with an NVIDIA GPU, Docker and the NVIDIA Container Toolkit.",
                )
            try:
                return _engine.find_docker()
            except EngineNotFoundError as e:
                raise LocalConflictError(
                    str(e.message), code="engine_not_installed", fix=e.fix
                ) from e
        if bundle.accelerator != "silicon":
            raise LocalConflictError(
                f"{bundle.name} is for {bundle.accelerator!r}.", code="accelerator_unavailable"
            )
        found = _doctor.device()
        if not found["apple_silicon"]:
            raise LocalConflictError(
                f"{bundle.name} runs on Apple silicon, and this is {found['system']} on {found['arch']}.",
                code="accelerator_unavailable",
            )
        try:
            return self.engine()
        except EngineNotFoundError as e:
            raise LocalConflictError(str(e.message), code="engine_not_installed", fix=e.fix) from e

    def folder(self, kind: str, name: str, run: str | None) -> RunFolder:
        """A run's folder (None: the newest), kept between requests for the RUNS_KEPT runs asked for last (its batch
        index is read once, then its new lines)."""
        found = self.home.run(kind, name, run)
        return self._runs.get(str(found.path), lambda: _KeptRun(found)).folder

    def summary(self, folder: RunFolder, names: LogNames | None = None) -> dict[str, Any]:
        """The run's log summary, kept as it is read: a running run's next one reads only its new batches. ``names``: its
        workflow's, whose Conditions' cases it counts."""
        kept = self._runs.get(str(folder.path), lambda: _KeptRun(folder))
        return read_summary(folder, kept.summary, names)

    def row_index(self, folder: RunFolder) -> BatchIndex:
        """The run's batch index as its row counts it - kept between requests for the ROWS_KEPT runs listed last, and
        read: each line once, so a running run's next row reads only its new lines."""
        index = self._rows.get(str(folder.path), lambda: BatchIndex(folder.path / "batches.jsonl"))
        index.read()
        return index

    def run_row(self, bundle: Bundle, folder: RunFolder) -> dict[str, Any]:
        """A run as the runs route lists it: its ``run.json`` (every key the engine may leave out, present) and its
        ``state`` - or, for a run still running, the same keys from what is known so far: its frames, its rate and
        latency (this hub's session's last ``run_stats``; else the log's frame count), its log."""
        state = self.run_state(bundle.kind, bundle.name, folder)
        found = folder.summary()
        if found is not None:
            return shown_row({**dict.fromkeys(RUN_KEYS), **found, "state": state})
        session = self.sessions.get(bundle.kind, bundle.name)
        begun = session.begun.get(folder.id) if session is not None else None
        stats = session.stats if session is not None and session.stats else None
        if stats is not None and stats.get("run") != folder.id:
            stats = None
        index = self.row_index(folder)
        log = log_of(folder, index)
        started = begun["started_at"] if begun else _born(folder)
        start_time = as_time(started)
        running = state == "running"
        # A run still running has run until now; one that stopped without its summary (its engine killed), until its
        # last batch: when it stopped, so its time and rate stand still.
        last = index.last
        end_time = _dt.datetime.now(_dt.timezone.utc) if running else last
        seconds = (
            max(0.0, (end_time - start_time).total_seconds())
            if start_time is not None and end_time is not None
            else None
        )
        frames = int(stats.get("frames") or 0) if stats else int(log["records"].get("frames", 0))
        rate = stats.get("results_per_second") if stats else None
        if rate is None and seconds:
            rate = frames / seconds
        latency = (
            stats.get("latency_ms") if stats and isinstance(stats.get("latency_ms"), dict) else {}
        )
        return shown_row(
            {
                **dict.fromkeys(RUN_KEYS),
                "run": folder.id,
                "kind": bundle.kind,
                "name": bundle.name,
                "source": begun.get("source") if begun else None,
                "started_at": started,
                "ended_at": None if running or last is None else _iso(last),
                "error": None if running else "The run stopped before writing a summary.",
                "frames": frames,
                "seconds": seconds,
                "results_per_second": rate,
                "latency_ms": latency,
                "log": log,
                "state": state,
            }
        )

    def now(self, bundle: Bundle, services: Services) -> dict[str, Any]:
        """A bundle's row's own state on this device: its ``service`` and what of it runs (``live``)."""
        service = services.describe(bundle.kind, bundle.name)
        return {"service": service, "live": self.live(bundle, service)}

    def live(self, bundle: Bundle, service: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """What of the bundle runs on this device now, whoever started it - a page, an agent or a terminal, or its
        ``service`` (as :meth:`Services.describe` says it) - or None. ``state``: ``running``, ``opening`` (its source is
        being opened) or ``waiting`` (its source dropped, ``error`` says why, and is opened again); its ``run``,
        ``source``, ``started_at`` and ``results_per_second``, each None when nothing here says it. Asked every few
        seconds of every bundle: a run another process writes is read from the end of its log's index alone."""
        kind, name = bundle.kind, bundle.name
        found: dict[str, Any] = dict.fromkeys(LIVE_KEYS)
        session = self.sessions.get(kind, name)
        line = session.run if session is not None else None
        if session is not None and line is not None and line.get("state") in LIVE_STATES:
            run = line.get("run")
            begun = session.begun.get(run, {}) if isinstance(run, str) else {}
            stats = session.stats or {}
            found.update(
                state=line["state"],
                run=run,
                source=line.get("source") or begun.get("source"),
                started_at=begun.get("started_at"),
                error=line.get("error"),
            )
            if line["state"] == "running" and stats.get("run") == run:
                found["results_per_second"] = stats.get("results_per_second")
            return shown_row(found)
        run_id = self.home.live_run(kind, name)
        source = service.get("source") if service is not None else None
        if run_id is not None:
            folder = RunFolder(self.home.logs_dir(kind, name) / run_id)
            rate, _written = recent(folder.path / "batches.jsonl")
            found.update(state="running", run=run_id, source=source, started_at=_born(folder))
            found["results_per_second"] = rate
            return shown_row(found)
        if service is None or service.get("state") != "running":
            return None
        # its engine is up and writes no run: it opens its source, or waits to open again one that dropped (the run
        # that lost it ended since the service began, with why)
        last = self.home.last_run(kind, name)
        ended = (last.summary() if last is not None else None) or {}
        at, since = as_time(ended.get("ended_at")), as_time(service.get("started_at"))
        dropped = bool(ended.get("error")) and at is not None and since is not None and at >= since
        found.update(state="waiting" if dropped else "opening", source=source)
        found["error"] = ended.get("error") if dropped else None
        return shown_row(found)

    def run_state(self, kind: str, name: str, folder: RunFolder) -> str:
        """``running`` (this hub's session runs it, or its log is being written), ``ended``, ``failed`` or
        ``incomplete`` (it stopped without its summary)."""
        session = self.sessions.get(kind, name)
        if session is not None and session.run is not None:
            line = session.run
            if line.get("run") == folder.id and line.get("state") in ("opening", "running"):
                return "running"
        summary = folder.summary()
        if summary is not None:
            return "failed" if summary.get("error") else "ended"
        try:
            changed = (folder.path / "batches.jsonl").stat().st_mtime
        except OSError:
            changed = 0.0
        return "running" if time.time() - changed < LIVE_WITHIN_S else "incomplete"


# ------------------------------------------------------------------------------------------------------- the handler


#: How long an opener has to say it cannot. One still at work after it has opened the folder: ``xdg-open`` may become the file
#: manager itself, which ends as its window is closed.
OPENED_WITHIN_S = 3.0


def _opener() -> str | None:
    """What opens a folder in this device's own file manager."""
    return "/usr/bin/open" if sys.platform == "darwin" else shutil.which("xdg-open")


def _opened(folder: Path) -> bool:
    """``folder`` opened in this device's file manager, or False where there is none to open it in."""
    opener = _opener()
    if opener is None:
        return False
    try:
        # (its output nobody's: a file manager holds what it was handed for as long as it is open)
        opening = subprocess.Popen(  # noqa: S603 - the system's opener, on this folder alone
            [opener, str(folder)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return False
    try:
        return opening.wait(timeout=OPENED_WITHIN_S) == 0
    except subprocess.TimeoutExpired:
        threading.Thread(target=opening.wait, daemon=True).start()  # let go as its window closes
        return True


def open_captures(bundle: Bundle) -> dict[str, Any]:
    """The folder a bundle's captures are kept in, opened in this device's own file manager (the page is on it too: the hub
    serves its loopback alone). Refused where there is none to open it in, saying where the folder is."""
    from pictograph.local import _captures

    top = _captures.root(bundle.dir)
    if not top.is_dir():
        raise LocalNotFoundError(f"{bundle.name} has captured no frame yet.")
    if not _opened(top):
        raise LocalConflictError(
            f"This device has no file manager to open the folder in. The frames are in {top}.",
            code="no_file_manager",
        )
    return {"path": str(top)}


class _RefusedError(Exception):
    def __init__(self, status: int, detail: str, code: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail
        self.code = code


def _params(query: str) -> dict[str, list[str]]:
    return urllib.parse.parse_qs(query, keep_blank_values=True)


def _with_fix(message: str, fix: str | None) -> str:
    """A refusal's words with what to do after them."""
    return f"{message} {fix}" if fix else message


def _errors_install_docs() -> str:
    from pictograph.local._errors import INSTALL_DOCS

    return INSTALL_DOCS


def _object(
    body: Any, takes: set[str], *, needs: set[str] | None = None, shape: str
) -> dict[str, Any]:
    """A request's body as the object it has to be: no key but ``takes``, every one of ``needs``."""
    if not isinstance(body, dict) or set(body) - takes or (needs or set()) - set(body):
        raise LocalInputError(f"The body is {shape}.", code="invalid_body")
    return body


def _allowed(params: Mapping[str, list[str]], *names: str) -> None:
    unknown = sorted(set(params) - set(names) - {"organization_id"})
    if unknown:
        raise LocalInputError(
            f"Unknown parameter(s) {', '.join(map(repr, unknown))}: this route takes "
            f"{', '.join(names) or 'none'}.",
            code="unknown_parameter",
        )


def _one(params: Mapping[str, list[str]], name: str) -> str | None:
    values = params.get(name)
    if not values:
        return None
    if len(values) > 1:
        raise LocalInputError(f"`{name}` is given more than once.", code="invalid_parameter")
    return values[0]


def _int(
    params: Mapping[str, list[str]], name: str, *, low: int, high: int | None = None
) -> int | None:
    text = _one(params, name)
    if text is None or text == "":
        return None
    try:
        value = int(text)
    except ValueError:
        raise LocalInputError(
            f"`{name}` is a whole number, not {text!r}.", code="invalid_parameter"
        ) from None
    if value < low or (high is not None and value > high):
        bound = f"between {low} and {high}" if high is not None else f"at least {low}"
        raise LocalInputError(f"`{name}` is {bound}.", code="invalid_parameter")
    return value


def _float(params: Mapping[str, list[str]], name: str, *, low: float, high: float) -> float | None:
    text = _one(params, name)
    if text is None or text == "":
        return None
    try:
        value = float(text)
    except ValueError:
        raise LocalInputError(
            f"`{name}` is a number, not {text!r}.", code="invalid_parameter"
        ) from None
    if not low <= value <= high:
        raise LocalInputError(
            f"`{name}` is between {low:g} and {high:g}.", code="invalid_parameter"
        )
    return value


def _bool(params: Mapping[str, list[str]], name: str) -> bool | None:
    text = _one(params, name)
    if text is None or text == "":
        return None
    lowered = text.lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    raise LocalInputError(f"`{name}` is true or false, not {text!r}.", code="invalid_parameter")


def _text(params: Mapping[str, list[str]], name: str, *, limit: int) -> str | None:
    text = _one(params, name)
    if text is None or text == "":
        return None
    if len(text) > limit:
        raise LocalInputError(f"`{name}` is at most {limit} characters.", code="invalid_parameter")
    return text


_KIND_STREAM = {
    "frame": "frames",
    "event": "events",
    "capture": "events",
    "status": "events",
    "stats": "stats",
}


def _envelope(
    rows: list[Any],
    params: Mapping[str, list[str]],
    *,
    default: int,
    row: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """A list in the API's envelope, paged by ``limit`` / ``offset``. ``row`` makes a row of an entry, for the page's
    entries alone."""
    limit = _int(params, "limit", low=1, high=1000) or default
    offset = _int(params, "offset", low=0) or 0
    page = rows[offset : offset + limit]
    return {
        "data": page if row is None else [row(entry) for entry in page],
        "pagination": {
            "total": len(rows),
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(page) < len(rows),
        },
    }


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    server_version = "pictograph-local"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    #: socketserver sets it on the connection: every read and write of it (IDLE_TIMEOUT_S)
    timeout = IDLE_TIMEOUT_S

    def log_message(self, format: str, *args: Any) -> None:
        if os.environ.get("PICTOGRAPH_LOCAL_DEBUG"):
            sys.stderr.write("hub: " + (format % args) + "\n")

    @property
    def hub(self) -> Hub:
        return self.server.hub

    # ---------------------------------------------------------------------------------------------- methods

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_HEAD(self) -> None:
        self._dispatch("HEAD")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_OPTIONS(self) -> None:
        self._dispatch("OPTIONS")

    # ---------------------------------------------------------------------------------------------- answers

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        cache: str = "no-store",
        head: bool = False,
        extra: Mapping[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        for header, value in (extra or {}).items():
            self.send_header(header, value)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            PAGE_CSP if content_type.startswith("text/html") else "frame-ancestors 'none'",
        )
        if self._unread_body():
            # A body nobody read is left on the connection: it is closed, never read as the next request.
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _json(self, value: Any, status: int = 200) -> None:
        self._send(
            status,
            json.dumps(value, default=str).encode("utf-8"),
            "application/json",
            head=self.command == "HEAD",
        )

    def _error(self, status: int, detail: str, code: str) -> None:
        # an engine's words or a refused source can name a stream: its password is never in an answer
        self._json({"detail": shown(detail), "code": code}, status)

    def _body(self) -> Any:
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise _RefusedError(400, "Content-Length is not a number.", "invalid_body") from None
        if size > MAX_BODY:
            raise _RefusedError(413, "The request body is too large.", "payload_too_large")
        self._body_read = True
        if size <= 0:
            return None
        raw = self.rfile.read(size)
        try:
            return json.loads(raw)
        except ValueError:
            raise LocalInputError("The request body is not JSON.", code="invalid_json") from None

    # ---------------------------------------------------------------------------------------------- dispatch

    def _dispatch(self, method: str) -> None:
        self._body_read = False
        try:
            self._route(method)
        finally:
            if self._unread_body():
                self.close_connection = True

    def _unread_body(self) -> bool:
        """Whether the request sent a body this handler has not read."""
        if getattr(self, "_body_read", False):
            return False
        return (self.headers.get("Content-Length") or "0").strip() not in ("", "0")

    def _route(self, method: str) -> None:
        try:
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in self.hub.hosts():
                raise _RefusedError(
                    403, "This server answers only at its own address.", "forbidden_host"
                )
            target = urllib.parse.urlsplit(self.path)
            path = target.path or "/"
            if path == API_PREFIX or path.startswith(API_PREFIX + "/"):
                self._api(method, path, _params(target.query))
            elif path.startswith("/api/"):
                raise _RefusedError(404, "Not found.", "not_found")
            elif method in ("GET", "HEAD"):
                self._static(path, head=method == "HEAD")
            else:
                raise _RefusedError(405, "The UI's files are read with GET.", "method_not_allowed")
        except _RefusedError as e:
            self._error(e.status, e.detail, e.code)
        except LocalNotFoundError as e:
            self._error(404, e.message, e.code or "not_found")
        except LocalInputError as e:
            self._error(400, e.message, e.code or "invalid")
        except LocalConflictError as e:
            self._error(409, e.message, e.code or "conflict")
        except EngineUnsupportedError as e:
            self._error(409, _with_fix(e.message, e.fix), "engine_unsupported")
        except EngineNotFoundError as e:
            self._error(409, _with_fix(e.message, e.fix), "engine_not_installed")
        except EngineError as e:
            self._error(502, e.message, "engine_failed")
        except (BrokenPipeError, ConnectionResetError):
            return
        except PictographError as e:
            self._error(500, e.message, "error")
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            self._error(
                500, f"Pictograph local's hub failed: {type(e).__name__}.", "internal_error"
            )

    def _check_origin(self) -> None:
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() not in self.hub.origins():
            raise _RefusedError(
                403, "Another site's page may not call Pictograph local.", "forbidden_origin"
            )

    def _check_token(self) -> None:
        offered = self.headers.get(TOKEN_HEADER) or ""
        if not hmac.compare_digest(offered.encode("utf-8"), self.hub.token.encode("utf-8")):
            raise _RefusedError(
                401, f"Every request carries the page's token in {TOKEN_HEADER}.", "token_required"
            )

    def _code(self, method: str, params: dict[str, list[str]]) -> None:
        """``POST /api/local/token`` ``{"code": "..."}``: a page the CLI opened (``#code=``, :meth:`Hub.open_url`)
        exchanges its one-time code for the hub's token - the one call made without the token, its Host and Origin
        checked as every other's. A code is taken once and lives CODE_TTL_S: one used, expired or never minted is
        refused (401)."""
        _allowed(params)
        if method != "POST":
            raise _RefusedError(405, "A code is exchanged with POST.", "method_not_allowed")
        body = self._body()
        if not isinstance(body, dict) or set(body) != {"code"} or not isinstance(body["code"], str):
            raise LocalInputError('The body is {"code": "..."}.', code="invalid_body")
        token = self.hub.redeem(body["code"])
        if token is None:
            raise _RefusedError(
                401,
                "This link's code was used or has expired: open Pictograph local from the CLI again "
                "(pictograph local ui).",
                "code_refused",
            )
        return self._json({"token": token})

    def _api(self, method: str, path: str, params: dict[str, list[str]]) -> None:
        self._check_origin()
        parts = [urllib.parse.unquote(p) for p in path[len(API_PREFIX) :].split("/") if p]
        if parts == ["token"]:
            return self._code(method, params)
        self._check_token()
        if parts == ["status"] and method in ("GET", "HEAD"):
            _allowed(params)
            return self._json(self._status())
        if parts == ["mode"]:
            _allowed(params)
            if method != "PUT":
                raise _RefusedError(405, "The mode is set with PUT.", "method_not_allowed")
            body = self._body()
            if (
                not isinstance(body, dict)
                or set(body) != {"mode"}
                or not isinstance(body["mode"], str)
            ):
                raise LocalInputError(
                    'The body is {"mode": "offline" | "connected"}.', code="invalid_body"
                )
            was = self.hub.home.mode()
            self.hub.home.set_mode(body["mode"])
            if self.hub.home.mode() != was:
                # each service's engine learns the mode as it starts (its unit carries it): started again, off the
                # request's thread (a service's start is watched for seconds)
                threading.Thread(
                    target=restart_services,
                    args=(self.hub.home,),
                    name="pictograph-local-mode-services",
                    daemon=True,
                ).start()
            return self._json(self._status())
        if parts == ["cameras"] and method in ("GET", "HEAD"):
            _allowed(params)
            # as the CLI's `cameras` says them: the engine's on a Mac (one that cannot run it refuses, saying why),
            # this device's V4L2 cameras elsewhere (a Linux + CUDA device's engine opens `/dev/videoN`)
            if _doctor.device().get("system") == "macOS":
                said = _engine.cameras(self.hub.engine())
            else:
                said = _engine.v4l2_cameras()
            return self._json({"access": said.get("access"), "cameras": said.get("cameras") or []})
        if parts and parts[0] == "registry":
            return self._registry(method, parts[1:], params)
        if parts and parts[0] == "models":
            return self._models(method, parts[1:], params)
        if parts == ["deployments"]:
            _allowed(params)
            return self._deploy(method)
        if parts and parts[0] == "workflows":
            return self._builder(method, parts[1:], params)
        if parts and parts[0] == "marks":
            _allowed(params)
            return self._mark(method, parts[1:])
        if parts and parts[0] == "jobs" and method in ("GET", "HEAD"):
            _allowed(params)
            if len(parts) == 1:
                return self._json(_envelope(self.hub.jobs.all(), params, default=50))
            if len(parts) == 2:
                return self._json(self.hub.jobs.get(parts[1]))
            raise _RefusedError(404, "No such route.", "not_found")
        if parts == ["bundles"] and method in ("GET", "HEAD"):
            _allowed(params, "kind", "limit", "offset")
            kind = _one(params, "kind")
            wanted = _kind(kind) if kind else None
            bundles: list[Bundle | dict[str, Any]] = list(self.hub.home.bundles(wanted))
            if wanted in (
                None,
                _workflows.KIND,
            ):  # and those still being built, which nothing runs yet
                bundles += [
                    d
                    for d in (
                        _workflows.draft_summary(self.hub.home, n)
                        for n in _workflows.names(self.hub.home)
                    )
                    if d is not None
                ]
            services = Services(self.hub.home)
            preparing = self.hub.preparing()

            def row(b: Bundle | dict[str, Any]) -> dict[str, Any]:
                if isinstance(b, dict):
                    return b
                return {
                    **b.summary(running=self.hub.sessions.get(b.kind, b.name) is not None),
                    "draft": False,
                    "preparing": any(m.get("sha256") in preparing for m in b.models),
                    **self.hub.now(b, services),
                }

            return self._json(_envelope(bundles, params, default=100, row=row))
        if parts and parts[0] == "device" and method in ("GET", "HEAD"):
            _allowed(params)
            if len(parts) == 1:
                return self._json(self._about())
            if parts[1:] == ["checks"]:
                found = _doctor.checks(self.hub.home.root, api_key=self.hub.has_key)
                return self._json(_envelope(found, params, default=100))
            raise _RefusedError(404, "No such route.", "not_found")
        if len(parts) >= 3 and parts[0] == "bundles":
            kind, name, rest = _kind(parts[1]), check_name(parts[2]), parts[3:]
            return self._bundle(method, kind, name, rest, params)
        raise _RefusedError(
            404 if method in ("GET", "HEAD") else 405, "No such route.", "not_found"
        )

    def _registry(self, method: str, rest: list[str], params: dict[str, list[str]]) -> None:
        """What the Add window lists (connected only): ``GET registry/models?q=`` (the organization's) and ``GET
        registry/explore?q=`` (every public model, and the organization's own)."""
        from pictograph.local._registry import REGISTRY_KINDS, registry

        if len(rest) == 1 and rest[0] in REGISTRY_KINDS and method in ("GET", "HEAD"):
            _allowed(params, "q")
            rows = registry(
                self.hub.client(), self.hub.home, rest[0], search=_text(params, "q", limit=200)
            )
            return self._json(
                {"data": rows, "pagination": {"total": len(rows), "limit": len(rows), "offset": 0}}
            )
        raise _RefusedError(
            404 if method in ("GET", "HEAD") else 405, "No such route.", "not_found"
        )

    def _models(self, method: str, rest: list[str], params: dict[str, list[str]]) -> None:
        """The models on this device (:mod:`pictograph.local._library`): ``GET models`` lists them, ``POST models``
        ``{"type": "model" | "public_model", "ref", "name"?, "precision"?, "accelerator"?}`` adds one as a job (202, connected),
        ``POST models/{name}/refresh`` brings its newest version (202), ``DELETE models/{name}`` removes it. What was made of
        a model keeps its own files: it runs on."""
        hub = self.hub
        if not rest and method in ("GET", "HEAD"):
            _allowed(params, "limit", "offset")
            used = _library.used_by(hub.home)
            preparing = hub.preparing()
            return self._json(
                _envelope(
                    _library.models(hub.home),
                    params,
                    default=200,
                    row=lambda m: _library.summary(m, used, preparing),
                )
            )
        _allowed(params)
        if not rest and method == "POST":
            body = _object(
                self._body(),
                {"type", "ref", "name", "precision", "accelerator"},
                needs={"type", "ref"},
                shape='{"type": "model" | "public_model", "ref": "...", "name"?: "..."}',
            )
            ref = body["ref"].strip() if isinstance(body["ref"], str) else ""
            if body["type"] not in (MODEL, "public_model") or not ref:
                raise LocalInputError(
                    "`type` is model or public_model; `ref` the model's name.", code="invalid_body"
                )
            fork = None
            if body["type"] == "public_model":  # an Explore model, organization/model
                org, _, public = ref.partition("/")
                if not org or not public:
                    raise LocalInputError(
                        "An Explore model is named organization/model.", code="invalid_body"
                    )
                fork = (org, public)
            job = hub.jobs.start(
                MODEL,
                ref,
                model=True,
                name=check_name(body["name"]) if body.get("name") else None,
                accelerator=body.get("accelerator"),
                precision=body.get("precision"),
                fork=fork,
            )
            return self._json(job, 202)
        if len(rest) == 2 and rest[1] == "refresh" and method == "POST":
            return self._refresh(hub.home.bundle(MODEL, check_name(rest[0])))
        if len(rest) == 1 and method == "DELETE":
            return self._json(hub.home.delete(MODEL, check_name(rest[0])))
        raise _RefusedError(
            404 if method in ("GET", "HEAD") else 405, "No such route.", "not_found"
        )

    def _refresh(self, bundle: Bundle) -> None:
        """The bundle pulled again from where it came from, as a job (202)."""
        from pictograph.local._registry import refresh_target

        target = refresh_target(bundle)
        job = self.hub.jobs.start(
            target["kind"],
            target["ref"],
            model=target["model"],
            name=target["name"],
            accelerator=target["accelerator"],
            precision=target["precision"],
        )
        return self._json(job, 202)

    def _deploy(self, method: str) -> None:
        """``POST deployments`` ``{"model": "...", "name"?: "..."}``: a deployment of a model that is here (201). Nothing is
        asked of the platform, so it works offline, and its program is the model's own, ready already."""
        if method != "POST":
            raise _RefusedError(405, "A deployment is made with POST.", "method_not_allowed")
        body = _object(
            self._body(),
            {"model", "name"},
            needs={"model"},
            shape='{"model": "...", "name"?: "..."}',
        )
        if not isinstance(body["model"], str) or not isinstance(body.get("name") or "", str):
            raise LocalInputError("`model` and `name` are text.", code="invalid_body")
        hub = self.hub
        made = _library.deploy(
            hub.home,
            _library.find(hub.home, body["model"]),
            body.get("name") or None,
            prepare=hub.prepare,
        )
        return self._json(self._detail(made), 201)

    def _builder(self, method: str, rest: list[str], params: dict[str, list[str]]) -> None:
        """The workflow builder's (:mod:`pictograph.local._workflows`): ``POST workflows`` ``{"name", "graph"}`` begins one
        (201), ``GET workflows/{name}`` opens it, ``PUT workflows/{name}`` ``{"graph"?, "name"?}`` saves its graph and renames
        it, ``DELETE workflows/{name}`` removes it, one still being built too. Each answers the workflow as the builder
        reads it - its graph, what is wrong with it and why it cannot run - and none touches a run. ``POST
        workflows/{name}/version`` makes the version its graph asks for, when it changed, and answers it as a bundle."""
        home = self.hub.home
        _allowed(params)
        if not rest:
            if method != "POST":
                raise _RefusedError(405, "A workflow is made with POST.", "method_not_allowed")
            body = _object(
                self._body(),
                {"name", "graph"},
                needs={"name", "graph"},
                shape='{"name": "...", "graph": {...}}',
            )
            return self._json(_workflows.create(home, body["name"], body["graph"]), 201)
        name = check_name(rest[0])
        if rest[1:] == ["version"] and method == "POST":  # what a page asks before it opens its Run
            return self._json(self._detail(self.hub.ready(_workflows.KIND, name)))
        if rest[1:] == ["frame"]:
            return self._frame(method, name)
        if len(rest) != 1:
            raise _RefusedError(404, "No such route.", "not_found")
        if method in ("GET", "HEAD"):
            return self._json(_workflows.get(home, name))
        if method == "PUT":
            body = _object(
                self._body(), {"graph", "name"}, shape='{"graph"?: {...}, "name"?: "..."}'
            )
            if body.get("name") is not None:
                name = _workflows.rename(home, name, body["name"])
            if body.get("graph") is not None:
                return self._json(_workflows.save(home, name, body["graph"]))
            return self._json(_workflows.get(home, name))
        if method == "DELETE":
            if self.hub.sessions.get(_workflows.KIND, name) is not None:
                raise LocalConflictError(f"{name} is running: stop the run first.", code="running")
            Services(home).uninstall(_workflows.KIND, name)
            return self._json(_workflows.delete(home, name))
        raise _RefusedError(
            405,
            "A workflow is read with GET, saved with PUT and deleted with DELETE.",
            "method_not_allowed",
        )

    def _mark(self, method: str, rest: list[str]) -> None:
        """A workflow's own watermark: ``POST marks``, the image in the body (201 and ``{uri}``, what its Visualize block names
        it by); ``GET marks/{file}`` reads it back."""
        if method == "POST" and not rest:
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 < size <= _workflows.MAX_MARK_BYTES:
                raise _RefusedError(
                    413,
                    f"A watermark is at most {_workflows.MAX_MARK_BYTES >> 20} MB.",
                    "payload_too_large",
                )
            data = self.rfile.read(size)
            self._body_read = True
            uri = _workflows.keep_mark(self.hub.home, data, self.headers.get("Content-Type") or "")
            return self._json({"uri": uri}, 201)
        if method in ("GET", "HEAD") and len(rest) == 1:
            found = _workflows.mark_file(self.hub.home, _workflows.MARK_URI + rest[0])
            if found is not None:
                return self._send(200, found[0], found[1], head=method == "HEAD")
        raise _RefusedError(
            404 if method in ("GET", "HEAD") else 405, "No such watermark.", "not_found"
        )

    def _frame(self, method: str, name: str) -> None:
        """The picture a workflow's lines and zones are drawn on: ``GET`` reads the one kept (404: none yet), ``POST``
        ``{"source": "...", "name"?: "..."}`` takes one of a camera, a stream or a file - opened as a run opens it and let go at
        once - and keeps it, ``PUT`` keeps the one in the body, called what ``X-Pictograph-Local-Name`` says. Each answers the
        picture, its own words in that header and in ``Last-Modified``."""
        home = self.hub.home
        if method == "POST":
            from pictograph.local._frames import frame_of

            body = _object(
                self._body(),
                {"source", "name"},
                needs={"source"},
                shape='{"source": "...", "name"?: "..."}',
            )
            source = check_source(body["source"]) if isinstance(body["source"], str) else None
            if source is None or not isinstance(body.get("name") or "", str):
                raise LocalInputError(
                    "Name a source: camera, camera:N, rtsp://... or a file.", code="invalid_body"
                )
            _workflows.keep_frame(
                home, name, frame_of(home, source), body.get("name") or shown(source)
            )
        elif method == "PUT":
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 < size <= _workflows.MAX_FRAME_BYTES:
                raise _RefusedError(413, "The picture is too large.", "payload_too_large")
            picture = self.rfile.read(size)
            self._body_read = True
            called = urllib.parse.unquote(self.headers.get(MEDIA_NAME_HEADER) or "")
            _workflows.keep_frame(home, name, picture, called)
        elif method not in ("GET", "HEAD"):
            raise _RefusedError(405, "A picture is read, taken or kept.", "method_not_allowed")
        picture, said = _workflows.frame(home, name)
        kind = (
            "image/png"
            if picture.startswith(b"\x89PNG")
            else ("image/webp" if picture.startswith(b"RIFF") else "image/jpeg")
        )
        return self._send(
            200,
            picture,
            kind,
            head=method == "HEAD",
            extra={
                MEDIA_NAME_HEADER: urllib.parse.quote(str(said.get("name") or "")),
                "X-Pictograph-Local-At": str(said.get("at") or ""),
            },
        )

    def _media(self, kind: str, name: str) -> None:
        """``POST .../media``: a file a page hands the bundle to run - dropped on its Run view or picked with Choose a
        file - in the body, its own name in ``X-Pictograph-Local-Name`` (percent-encoded). Kept on this device for the
        bundle's engine to open by its path (:mod:`pictograph.local._media`): 201 and ``{path, name, kind, bytes,
        sha256, reused}``, the path the source the page then runs. Refused in words before a byte is kept: a file the
        bundle's engine does not open, an empty or too large one, one the disk has no room for."""
        bundle = self.hub.home.bundle(kind, name)
        file_name = _media.clean_name(
            urllib.parse.unquote(self.headers.get(MEDIA_NAME_HEADER) or "")
        )
        media_kind = _media.media_kind(file_name, bundle.accelerator)
        length = self.headers.get("Content-Length")
        if length is None:
            raise _RefusedError(
                411, "A file must come with a length (Content-Length).", "length_required"
            )
        try:
            size = int(length)
        except ValueError:
            raise _RefusedError(400, "Content-Length is not a number.", "invalid_body") from None
        if size <= 0:
            raise LocalInputError(f"{file_name} is empty.", code="invalid_media")
        if size > _media.MAX_MEDIA:
            raise _RefusedError(
                413,
                f"A file is at most {_media.MAX_MEDIA >> 30} GB: {file_name} is larger.",
                "payload_too_large",
            )
        kept = _media.store(
            self.hub.home.root,
            self.rfile,
            size,
            file_name,
            kind=media_kind,
            in_use=self._sources_in_use(),
        )
        self._body_read = (
            True  # read whole, never as JSON: the connection goes on (a refusal above closes it)
        )
        return self._json(kept, 201)

    def _sources_in_use(self) -> set[str]:
        """Every source a bundle's settings name or a run of this hub opened: what is never let go of the kept files."""
        hub = self.hub
        found: set[str] = set()
        for bundle in hub.home.bundles():
            with contextlib.suppress(PictographError):
                source = bundle.settings().get("source")
                if isinstance(source, str) and source:
                    found.add(source)
        for session in hub.sessions.all():
            runs = [session.run or {}, *session.begun.values()]
            found.update(str(r["source"]) for r in runs if isinstance(r, dict) and r.get("source"))
        return found

    def _status(self) -> dict[str, Any]:
        engine = self.hub.engine_info()
        home = self.hub.home
        return {
            "version": __version__,
            "home": str(home.root),
            "accelerators": _doctor.accelerators(engine["state"] == "ready"),
            "engine": engine,
            # offline: nothing leaves this device; connected: the platform is reached when the page asks
            "mode": home.mode(),
            "mode_locked": home.mode_lock() is not None,
            "device": {"name": _facts.name_of(home), "platform": _device.this_platform()},
            "docs_url": LOCAL_DOCS,
        }

    def _about(self) -> dict[str, Any]:
        """This device, as its page reads it: its facts and storage (pictograph.local._facts), the SDK's version, the
        engine and its license as this device holds it (nothing asked of the platform)."""
        home = self.hub.home
        held = _device.check_here(home)
        return {
            **_facts.facts(home),
            "version": __version__,
            "engine": self.hub.engine_info(),
            "license": {"state": held.state, "detail": held.words},
        }

    def _detail(self, bundle: Bundle) -> dict[str, Any]:
        """A bundle in full, as the page reads it: its session's state and its service's."""
        return {
            **bundle.detail(running=self.hub.sessions.get(bundle.kind, bundle.name) is not None),
            **self.hub.now(bundle, Services(self.hub.home)),
        }

    def _service(self, method: str, kind: str, name: str) -> None:
        """``POST``: the bundle kept running as a service of this device, on its saved settings (a body may name
        ``source``, ``confidence``, ``max_rate``, ``camera_format`` for it) - 201 and the service; refused while the page
        has its session open. ``DELETE``: its service ended (its run ends cleanly) and removed."""
        hub = self.hub
        services = Services(hub.home)
        if method == "DELETE":
            if not services.uninstall(kind, name):
                raise _RefusedError(404, f"{name} does not run as a service here.", "no_service")
            return self._json({"kind": kind, "name": name, "state": "stopped"})
        if method != "POST":
            raise _RefusedError(
                405, "A service is started with POST and stopped with DELETE.", "method_not_allowed"
            )
        body = self._body() if int(self.headers.get("Content-Length") or 0) else {}
        allowed = {"source", "confidence", "max_rate", "camera_format"}
        if not isinstance(body, dict) or set(body) - allowed:
            raise LocalInputError(
                "The body names any of source, confidence, max_rate, camera_format.",
                code="invalid_body",
            )
        if hub.sessions.get(kind, name) is not None:
            raise LocalConflictError(
                f"{name} is open in the local UI: end the run there, then start the service.",
                code="running",
            )
        bundle = hub.ready(kind, name, serving=True)
        source = body.get("source") or bundle.settings().get("source")
        if not source:
            raise LocalInputError(
                f"{bundle.name} has no source to run as a service.",
                code="no_source",
                fix="Choose one in Configuration (camera, camera:N, rtsp://... or a video file).",
            )
        found = start_service(
            hub.home,
            bundle,
            hub.engine_for(bundle),
            source=str(check_source(str(source))),
            confidence=body.get("confidence"),
            max_rate=body.get("max_rate"),
            camera_format=body.get("camera_format"),
            services=services,
        )
        return self._json(found, status=201)

    def _bundle(
        self, method: str, kind: str, name: str, rest: list[str], params: dict[str, list[str]]
    ) -> None:
        hub = self.hub
        if not rest:
            if method in ("GET", "HEAD"):
                _allowed(params)
                bundle = hub.home.bundle(kind, name)
                return self._json(self._detail(bundle))
            if method == "PATCH":
                _allowed(params)
                body = self._body()
                if not isinstance(body, dict) or set(body) - {"settings"} or "settings" not in body:
                    raise LocalInputError('The body is {"settings": {...}}.', code="invalid_body")
                bundle = hub.home.bundle(kind, name)
                bundle.update_settings(body["settings"], offline=hub.home.offline)
                return self._json(self._detail(bundle))
            if method == "DELETE":
                _allowed(params)
                if hub.sessions.get(kind, name) is not None:
                    raise LocalConflictError(
                        f"{name} is running: stop the run first.", code="running"
                    )
                Services(hub.home).uninstall(
                    kind, name
                )  # its service first: no engine runs a bundle deleted
                return self._json(hub.home.delete(kind, name))
            raise _RefusedError(
                405,
                "A bundle is read with GET, changed with PATCH and deleted with DELETE.",
                "method_not_allowed",
            )
        if rest == ["service"]:
            _allowed(params)
            return self._service(method, kind, name)
        if rest == ["media"]:
            _allowed(params)
            if method != "POST":
                raise _RefusedError(405, "A file is handed over with POST.", "method_not_allowed")
            return self._media(kind, name)
        if rest == ["captures", "open"]:
            _allowed(params)
            if method != "POST":
                raise _RefusedError(405, "The folder is opened with POST.", "method_not_allowed")
            return self._json(open_captures(hub.home.bundle(kind, name)))
        if rest == ["refresh"]:
            _allowed(params)
            if method != "POST":
                raise _RefusedError(405, "A refresh is begun with POST.", "method_not_allowed")
            return self._refresh(hub.home.bundle(kind, name))
        if rest == ["session"]:
            _allowed(params)
            if method in ("GET", "HEAD"):
                # The one open, as POST answers it, and none started: a page that opens on what runs already (an
                # agent's stream, another window's run) watches it.
                open_now = hub.sessions.get(kind, hub.home.bundle(kind, name).name)
                if open_now is None or not open_now.port:
                    raise _RefusedError(404, f"Nothing is running {name}.", "not_running")
                return self._json(open_now.describe())
            if method == "POST":
                body = self._body()
                if body is not None and (
                    not isinstance(body, dict) or set(body) - {"source", "reach"} or len(body) > 1
                ):
                    raise LocalInputError(
                        'The body is empty, {"source": "..."} or {"reach": "..."}.',
                        code="invalid_body",
                    )
                named = next(iter(body.items()), None) if isinstance(body, dict) else None
                if named is not None and named[1] is None:
                    named = None  # null: none named
                if named is not None and not isinstance(named[1], str):
                    raise LocalInputError(f"`{named[0]}` is text.", code="invalid_body")
                checked = check_source(named[1]) if named is not None else None
                # A page's session ends when no page holds it any more (a killed browser sends no DELETE). `reach`: the
                # source the page sends next (a CUDA engine's container is given what it needs).
                session = hub.sessions.start(
                    kind,
                    name,
                    source=checked if named is not None and named[0] == "source" else None,
                    reach=checked if named is not None and named[0] == "reach" else None,
                    end_when_unwatched=True,
                )
                # `source`: the source as this device names it (a file's path made absolute), which the page sends
                return self._json({**session.describe(), "source": checked})
            if method == "DELETE":
                hub.home.bundle(kind, name)
                return self._json({"ended": hub.sessions.end(kind, name)})
            raise _RefusedError(
                405,
                "A session is read with GET, started with POST and ended with DELETE.",
                "method_not_allowed",
            )
        if method not in ("GET", "HEAD"):
            raise _RefusedError(405, "This route is read with GET.", "method_not_allowed")
        bundle = hub.home.bundle(kind, name)
        if rest == ["runs"]:
            _allowed(params, "limit", "offset")
            runs = hub.home.runs(kind, bundle.name)
            return self._json(
                _envelope(runs, params, default=50, row=lambda folder: hub.run_row(bundle, folder))
            )
        if rest == ["captures"]:
            # the frames its runs saved here: how many, in which folders, and where they are kept
            from pictograph.local import _captures

            _allowed(params)
            return self._json(_captures.held(bundle.dir))
        if rest == ["logs"]:
            return self._json(self._logs(bundle, params))
        if rest == ["logs", "summary"]:
            _allowed(params, "run")
            folder = hub.folder(kind, bundle.name, _text(params, "run", limit=200))
            return self._json(
                {"success": True, **hub.summary(folder, bundle.names()), "run": folder.id}
            )
        if rest == ["records"]:
            return self._json(self._records(bundle, params))
        if rest == ["analytics"]:
            # a run's analytics from its local log (pictograph.local._analytics): the same offline as connected
            from pictograph.local._analytics import run_analytics

            _allowed(params, "run")
            folder = hub.folder(kind, bundle.name, _text(params, "run", limit=200))
            found = run_analytics(folder)
            row = hub.run_row(bundle, folder)
            if not found["ended"]:
                # it goes on, or stopped before it wrote its summary: its time and rate are its row's
                found.update(seconds=row["seconds"], results_per_second=row["results_per_second"])
            return self._json(
                {**found, "state": row["state"], "runs": len(hub.home.runs(kind, bundle.name))}
            )
        raise _RefusedError(404, "No such route.", "not_found")

    def _logs(self, bundle: Bundle, params: dict[str, list[str]]) -> dict[str, Any]:
        """``RunLogPage``: the app's own query words (its ``runLogParams``), and this page's README words too
        (``kinds`` naming one stream, ``classes`` one class, ``every``, ``since``, ``until``)."""
        _allowed(
            params,
            "run", "stream", "limit", "order", "cursor", "full", "class", "track_id", "branch", "case", "text",
            "min_confidence", "source", "type", "trigger", "engine_run", "seq", "record_index",
            "kinds", "classes", "every", "since", "until",
        )  # fmt: skip
        stream = _text(params, "stream", limit=16)
        kinds = list_of(params.get("kinds"))
        if kinds:
            streams = {_KIND_STREAM.get(k) for k in kinds}
            if None in streams:
                raise LocalInputError(
                    f"`kinds` names a kind there is none of: {', '.join(kinds)}.",
                    code="invalid_kinds",
                )
            if len(streams) > 1 or (stream is not None and streams != {stream}):
                raise LocalInputError(
                    "A page reads one stream: frames, events or stats.", code="invalid_kinds"
                )
            stream = streams.pop()
        class_name = _text(params, "class", limit=200)
        classes = list_of(params.get("classes"))
        if classes:
            if len(classes) > 1 or (class_name is not None and classes != [class_name]):
                raise LocalInputError("A page reads one class at a time.", code="invalid_classes")
            class_name = classes[0]
        now = _dt.datetime.now(_dt.timezone.utc)
        filters = filters_for(
            class_name=class_name,
            track_id=_text(params, "track_id", limit=64),
            branch=_bool(params, "branch"),
            text=_text(params, "text", limit=200),
            min_confidence=_float(params, "min_confidence", low=0.0, high=1.0),
            source=_text(params, "source", limit=200),
            event_type=_text(params, "type", limit=64),
            trigger=_text(params, "trigger", limit=200),
            engine_run=_text(params, "engine_run", limit=64),
            seq=_int(params, "seq", low=0),
            record_index=_int(params, "record_index", low=0),
            every=_int(params, "every", low=1, high=100_000),
            since=parse_time(_text(params, "since", limit=64), now=now, what="since"),
            until=parse_time(_text(params, "until", limit=64), now=now, what="until"),
        )
        order = _text(params, "order", limit=8) or "asc"
        folder = self.hub.folder(bundle.kind, bundle.name, _text(params, "run", limit=200))
        page = run_log_page(
            folder,
            stream=stream or "events",
            limit=_int(params, "limit", low=1, high=MAX_PAGE) or DEFAULT_PAGE,
            cursor=_text(params, "cursor", limit=512),
            order=order,
            full=bool(_bool(params, "full")),
            filters=filters,
            names=bundle.names(),
            case=_text(params, "case", limit=200),
        )
        return {"success": True, **page, "run": folder.id}

    def _records(self, bundle: Bundle, params: dict[str, list[str]]) -> dict[str, Any]:
        """A page in the cloud log's ONE record shape (``pictograph deployments logs``'): ``kinds``, ``classes``,
        ``min_confidence``, ``every``, ``source``, ``since``, ``until``, ``limit``, ``cursor``."""
        _allowed(
            params, "run", "kinds", "classes", "min_confidence", "every", "source", "since", "until", "limit",
            "cursor",
        )  # fmt: skip
        q = query_of(
            kinds=params.get("kinds"),
            classes=params.get("classes"),
            min_confidence=_float(params, "min_confidence", low=0.0, high=1.0),
            every=_int(params, "every", low=1, high=100_000),
            source=_text(params, "source", limit=200),
            since=_text(params, "since", limit=64),
            until=_text(params, "until", limit=64),
            limit=_int(params, "limit", low=1, high=RECORDS_MAX_PAGE) or 100,
            cursor=_text(params, "cursor", limit=512),
        )
        folder = self.hub.folder(bundle.kind, bundle.name, _text(params, "run", limit=200))
        page = read_records(folder, q, bundle.context())
        return {**page_answer(bundle.kind, bundle.name, q, page), "run": folder.id}

    # ---------------------------------------------------------------------------------------------- the UI's files

    def _static(self, path: str, *, head: bool) -> None:
        root = ui_dir()
        if root is None:
            # The page says the UI is not in this install (the API is the hub's, UI or none: a local client takes the
            # token from the link the CLI printed, never from a page).
            body = NOT_BUNDLED.format(api=API_PREFIX).encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8", head=head)
            return
        names = [urllib.parse.unquote(p) for p in path.split("/") if p]
        if any(n in ("..", ".") or n.startswith(".") or "\\" in n or "\x00" in n for n in names):
            raise _RefusedError(404, "Not found.", "not_found")
        base = root.resolve()
        index = base / "index.html"
        resolved = (base.joinpath(*names) if names else index).resolve()
        if resolved != base and base not in resolved.parents:
            raise _RefusedError(404, "Not found.", "not_found")
        if resolved.is_dir():
            resolved = resolved / "index.html"
        if not resolved.is_file():
            if names and "." in names[-1]:
                raise _RefusedError(404, "Not found.", "not_found")
            resolved = index  # a route of the app: it reads the path itself
        if resolved == index:
            # never with the token: it reaches the page only in the link the CLI opens (`#token=`, a fragment no
            # browser sends), so no other program or user of this device can ask the hub for it
            self._send(200, resolved.read_bytes(), "text/html; charset=utf-8", head=head)
            return
        content_type = (
            _TYPES.get(resolved.suffix.lower())
            or mimetypes.guess_type(resolved.name)[0]
            or "application/octet-stream"
        )
        cache = "public, max-age=31536000, immutable" if "assets" in names[:-1] else "no-cache"
        self._send(200, resolved.read_bytes(), content_type, cache=cache, head=head)


#: Every key a run's row carries (``run.json``'s, the engine leaving out the ones it has none of).
RUN_KEYS = (
    "run",
    "kind",
    "name",
    "source",
    "started_at",
    "ended_at",
    "frames",
    "seconds",
    "results_per_second",
    "latency_ms",
    "error",
    "log",
    "engine",
    "models",
)


@overload
def shown_row(row: dict[str, Any]) -> dict[str, Any]: ...
@overload
def shown_row(row: None) -> None: ...
def shown_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
    """A run's row (or an engine's run line) as the hub shows it: its source and its error with an address's password
    hidden (:func:`shown`). The run's own ``run.json`` keeps them as the engine wrote them."""
    if row is None:
        return None
    out = dict(row)
    for key in ("source", "error"):
        if isinstance(out.get(key), str):
            out[key] = shown(out[key])
    return out


def _iso(t: _dt.datetime) -> str:
    """A time as the engine writes one (``run.json``'s): UTC, to the millisecond."""
    t = t.astimezone(_dt.timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def _iso_now() -> str:
    return _iso(_dt.datetime.now(_dt.timezone.utc))


def _born(folder: RunFolder) -> str | None:
    """When a run's folder was made (a run this hub did not start: a headless one), as the engine writes a time."""
    try:
        st = folder.path.stat()
    except OSError:
        return None
    born = float(getattr(st, "st_birthtime", st.st_ctime))
    return _iso(_dt.datetime.fromtimestamp(born, _dt.timezone.utc))


def log_of(folder: RunFolder, index: BatchIndex | None = None) -> dict[str, Any]:
    """What a run has logged so far, from its batch index (``index.json``'s account, fresher): its batches and records
    by stream, its bytes and segments. ``index``: its batch index as read so far (the hub's, kept between requests),
    else the whole index read now."""
    if index is None:
        index = BatchIndex(folder.path / "batches.jsonl")
        index.read()
    written = folder.index() or {}
    pruned = written.get("pruned") if isinstance(written.get("pruned"), list) else []
    return {**index.account(), "pruned": pruned}


def _kind(text: str | None) -> str:
    value = (text or "").strip().lower()
    return check_kind(value[:-1] if value in ("deployments", "workflows") else value)


__all__ = [
    "DEFAULT_PORT",
    "TOKEN_HEADER",
    "UI_ENV",
    "Hub",
    "Session",
    "Sessions",
    "ui_dir",
]
