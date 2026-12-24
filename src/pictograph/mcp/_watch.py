"""One live run an agent watches: its feed, its pictures and its state, kept by a thread that reads it.

:class:`LocalWatch` reads a run on this device from its engine's live connection (:class:`pictograph.local.Hub`); the
run goes on whether or not anyone asks. :class:`LogWatch` reads any deployment's or workflow's Live log on the
platform, whatever device runs it: a browser, an iPhone, a GPU in the cloud. A log has no pictures but the ones the
stream captured.
"""

from __future__ import annotations

import contextlib
import json
import math
import secrets
import struct
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from pictograph.local._bundle import _CAMERA, _STREAM_SCHEMES, shown
from pictograph.mcp._album import Album
from pictograph.mcp._feed import Feed, Line, Scene
from pictograph.mcp._say import lasting, source_words
from pictograph.mcp._scenes import (
    Places,
    Residents,
    counted_since,
    happening_of_record,
    happenings_of_message,
    scene_of_message,
    scene_of_record,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from pictograph.models.live_log import LogRecord

#: How many stills a second a run's reader asks its engine for, and how large at most.
STILLS_RATE, STILLS_SIDE = 4, 1920
#: How long after its last word a live connection is tried again, and for how long a run may stay unreachable.
RETRY_S = 1.0
#: The kinds of line whose moment is worth a picture.
_PICTURED = frozenset({"appeared", "left", "event", "flicker"})
#: States a run does not come back from by itself.
OVER = frozenset({"ended", "failed", "stopped"})


class Watch:
    """What every watched run has, wherever it runs."""

    #: Where it runs, as a person says it.
    where = "this device"

    def __init__(self, name: str, *, run: str, source: str) -> None:
        self.name = name
        self.run = run
        self.source = source
        #: Which watch a cursor of its feed is of: a stream started over begins its cursors again.
        self.mark = secrets.token_hex(4)
        self.feed = Feed()
        self.album = Album()
        self.places = Places()
        self.colors: Mapping[str, str] | None = None
        self.skeletons: Mapping[str, Mapping[str, Any]] | None = None
        self.state = "starting"
        self.error: str | None = None
        self.stats: dict[str, Any] = {}
        self.read_to = 0  # the cursor an agent's last read ended at
        #: Where its source began: the feed's cursor, and the time of its first frame (infinity before it).
        self.began: tuple[int, float] = (0, math.inf)
        self._told = 0
        self._wall: float | None = None  # the clock's time at the feed's 0
        self._ready = threading.Event()
        self._closing = threading.Event()
        self._thread: threading.Thread | None = None
        #: Told each line as it is written, and each frame's scene as it comes (a capture's rule).
        self.on_line: list[Callable[[Line], None]] = []
        self.on_scene: list[Callable[[Scene], None]] = []

    # ---------------------------------------------------------------------------------------------- what it is asked

    @property
    def over(self) -> bool:
        return self.state in OVER

    def wall(self, t: float) -> float:
        """The clock's time (Unix seconds) at a time of the feed."""
        return (self._wall if self._wall is not None else time.time() - self.feed.now) + t

    def wait_ready(self, timeout: float) -> bool:
        """Until its first answer, or its end."""
        return self._ready.wait(timeout)

    def close(self) -> None:
        """Stop watching."""
        self._closing.set()
        if self.state not in OVER:
            self.state = "stopped"
        self._hang_up()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5)

    def start(self) -> Watch:
        self._thread = threading.Thread(
            target=self._run, name=f"pictograph-mcp-{self.name}", daemon=True
        )
        self._thread.start()
        return self

    # ---------------------------------------------------------------------------------------------------- its thread

    def _run(self) -> None:
        try:
            self._read()
        except Exception as e:
            if not self._closing.is_set():
                self._fail(str(e) or type(e).__name__)
        finally:
            self._ready.set()

    def _read(self) -> None:
        raise NotImplementedError

    def _hang_up(self) -> None:
        """End what its thread is waiting on."""

    def _fail(self, why: str) -> None:
        self.state, self.error = "failed", why
        self.feed.note(None, f"failed: {why}")

    def _seen(self, scene: Scene) -> Scene:
        """A frame's answer, into the feed and the album; the picture of anything it said happened is kept."""
        scene = self.feed.see(scene)
        if math.isinf(self.began[1]):
            self.began = (self.began[0], scene.t)
        self.album.answer(scene)
        self._keep_pictures()
        for listener in list(self.on_scene):
            with contextlib.suppress(Exception):
                listener(scene)
        self._ready.set()
        return scene

    def _keep_pictures(self) -> None:
        since, self._told = self._told, self.feed.cursor
        if since == self._told:
            return
        for line in self.feed.lines_after(since):
            if line.kind in _PICTURED:
                self.album.keep(line.t)
            for listener in list(self.on_line):
                with contextlib.suppress(Exception):
                    listener(line)


# ------------------------------------------------------------------------------------------------------ on this device


class LocalWatch(Watch):
    """A run of a bundle on this device."""

    def __init__(self, name: str, *, session: Any, origin: str, run: str, source: str) -> None:
        super().__init__(name, run=run, source=source)
        self._session = session
        self._origin = origin
        self._ws: Any = None
        self._asked: str | None = source  # the source to send as soon as the engine is reached
        self._due = True  # that source's run has not begun: what comes is still the one before it
        self._answered = False  # it has given a frame
        self._dropped_at = 0.0
        self._counts: dict[
            str, Any
        ] = {}  # what its lines have counted, and had when it last dropped
        self._counts_before: dict[str, Any] = {}
        self._run_id: str | None = None
        self._changing = threading.RLock()  # what a tool asks for, and what the reader is told
        self._ahead: float | None = (
            None  # the feed's time less the source's own; None: at the next frame
        )
        self._stills = False
        self._whole = False  # the engine answers a file's every frame when asked
        bundle = session.bundle
        self.places = Places.of(
            bundle.spec(), bundle.manifest.get("events"), bundle.manifest.get("measures")
        )
        self.colors = {c["name"]: c["color"] for c in bundle.classes() if c.get("color")} or None
        self.skeletons = bundle.skeletons() or None
        self._residents = Residents(self.places)

    @property
    def loaded(self) -> bool:
        """Whether its engine is up, its models loaded: it takes another source, or a file again."""
        reading = self._thread is not None and self._thread.is_alive()
        return reading and not self._closing.is_set() and bool(self._session.alive)

    def goes_on(self, source: str) -> bool:
        """Whether this is watching that camera or stream now, or waiting for it to come back. A file is played again."""
        return source == self.source and _live(source) and not self.over

    def switch(self, source: str) -> None:
        """Watch another source, or a file again, with the same engine."""
        with self._changing:
            self.source, self.error = source, None
            self._due, self._answered = True, False
            self.state = "starting"
            self._ready.clear()
        if not self._session.reaches(source):  # a Linux container is given the one source it needs
            self._asked = source
            self._session.relaunch(reach=source)
        elif not self._play(source):
            self._asked = source

    def confidence(self, value: float) -> None:
        """What the model needs to be sure of an object, from the next frame."""
        self._tell({"type": "confidence", "value": value})

    def close(self) -> None:
        super().close()
        with contextlib.suppress(Exception):
            self._session.hub.sessions.end_session(self._session)

    def _hang_up(self) -> None:
        ws = self._ws
        if ws is not None:
            with contextlib.suppress(Exception):
                ws.close()

    def _read(self) -> None:
        from websockets.exceptions import ConnectionClosed
        from websockets.sync.client import connect
        from websockets.typing import Origin

        while not self._closing.is_set():
            try:
                with connect(
                    self._session.ws,
                    origin=Origin(self._origin),
                    max_size=None,
                    proxy=None,
                    open_timeout=10,
                ) as ws:
                    self._ws = ws
                    self._listen(ws)
            except (ConnectionClosed, OSError, TimeoutError) as e:
                if not self._closing.is_set() and not self._session.alive:
                    if self.state not in OVER:
                        self._fail(self._session.error or f"the engine stopped ({e})")
                    return
            finally:
                self._ws = None
            self._closing.wait(RETRY_S)

    def _listen(self, ws: Any) -> None:
        while not self._closing.is_set():
            try:
                message = ws.recv(timeout=0.5)
            except TimeoutError:
                continue
            if isinstance(message, bytes):
                self._picture(message)
            else:
                with self._changing:
                    self._take(json.loads(message))

    # ------------------------------------------------------------------------------------------- what the engine says

    def _take(self, m: Mapping[str, Any]) -> None:
        kind = m.get("type")
        if kind in ("frame", "event"):
            if self._due:
                return  # the source before, its last frames on their way
            t = self._time(m)
            if self.state == "waiting":
                self._begin(t, f"the source is back after {lasting(t - self._dropped_at)}")
            self.state, self._answered = "running", True
            self._counts = counted_since(m.get("measures"), self._counts_before)
            counted = {**m, "measures": self._counts}
            scene = scene_of_message(counted, self.places, t, self.skeletons)
            self._residents.see(scene)  # an event's frame too: its own message may have been let go
            if kind == "frame":
                self._seen(scene)
                return
            for event in happenings_of_message(m, self.places, self._residents, t):
                self.feed.tell(event)
            self._keep_pictures()
        elif kind == "run_stats":
            self.stats = dict(m)
        elif kind == "run":
            self._ran(m)
        elif kind == "session":
            can = m.get("session") or {}
            self._stills, self._whole = bool(can.get("stills")), bool(can.get("every_frame"))
            self._pictures(m.get("state") or {})
            if self._stills:
                self._tell({"type": "stills", "rate": STILLS_RATE, "max_side": STILLS_SIDE})
            asked, self._asked = self._asked, None
            if asked is not None:
                self._play(asked)
        elif kind == "state":
            self._pictures(m.get("state") or {})

    def _time(self, m: Mapping[str, Any]) -> float:
        """A frame's time in the feed: its source's own, which begins again when the source does - the clock on the
        wall says how much later that was."""
        own = float(m.get("pts") or 0.0)
        if self._ahead is None:
            taken = m.get("capture_ns")
            now = taken / 1e9 if taken else time.time()
            if self._wall is None:
                self._wall = now - own
            self._ahead = max(self.feed.now, now - self._wall) - own
        return own + self._ahead

    def _play(self, source: str) -> bool:
        """Have the engine open a source: a camera's newest frames, a file's every frame where it can."""
        whole = {"every_frame": True} if self._whole and not _live(source) else {}
        return self._tell({"type": "source", "source": source, **whole})

    def _tell(self, message: dict[str, Any]) -> bool:
        """Say something to the engine; False while it is not reached."""
        ws = self._ws
        if ws is None:
            return False
        ws.send(json.dumps(message))
        return True

    def _pictures(self, state: Mapping[str, Any]) -> None:
        """An engine that sends every connection the same pictures sends video once a page asks for it: this reader
        asks for pictures again, which the page also reads. One that has stills keeps the two apart."""
        if not self._stills and state.get("pictures") == "h264":
            self._tell({"type": "pictures", "as": "jpeg"})

    def _picture(self, message: bytes) -> None:
        if len(message) <= 16:
            return
        index, width, height, video = struct.unpack("<4I", message[:16])
        if video:
            return
        self.album.add(index, message[16:], width, height, self.feed.now)

    def _ran(self, m: Mapping[str, Any]) -> None:
        """What the engine says of its runs. A camera that drops ends its run with an error, then waits (of no run),
        then opens a new run for every try: each fails until one gives a frame."""
        state, run = m.get("state"), m.get("run")
        if state == "waiting":
            self._dropped(str(m.get("error") or "it stopped sending"))
        elif state in ("opening", "running") and run != self._run_id:
            self._opened(m)
        elif state in ("failed", "ended") and run == self._run_id and not self._due:
            self._ended(m)

    def _opened(self, m: Mapping[str, Any]) -> None:
        first, self._run_id = self._run_id is None, m.get("run")
        asked, self._due = self._due, False
        source = m.get("source")
        if not asked:
            if source is None or shown(source) == shown(self.source):
                if self.state in ("waiting", "failed"):
                    return  # tried again: its first frame says it is back
            else:
                self.source = source  # chosen on the person's own page
        self.state, self._ahead = "opening", None
        self._counts, self._counts_before = {}, {}
        if not first:
            self._begin(None, f"now watching {source_words(self.source)}")

    def _begin(self, t: float | None, words: str) -> None:
        """A run from its beginning: its objects are numbered from 1 again, so none of those before go on."""
        self.feed.restart()
        self.album.restart()
        self._residents = Residents(self.places)
        self.stats = {}
        self.feed.note(t, words)
        self.began = (self.feed.cursor, math.inf)

    def _dropped(self, why: str) -> None:
        if self.over or self.state == "waiting" or not self._answered:
            return
        self.feed.note(None, f"the source dropped ({why}); opening it again")
        self.state, self._ahead, self._dropped_at = "waiting", None, self.feed.now
        self._counts_before = self._counts

    def _ended(self, m: Mapping[str, Any]) -> None:
        summary = m.get("summary") or {}
        why = m.get("error") or summary.get("error")
        if self.over or (why and self._answered and _live(self.source)):
            return  # a camera that drops is opened again: the engine says next that it waits
        if why:
            self._fail(str(why))
        else:
            # a camera has no end: without an error, somebody pressed Stop in the live view
            words = "stopped in the live view" if _live(self.source) else "the source ended"
            frames = summary.get("frames")
            if frames:
                words += f" after {frames:,} frames"
                missed = self.stats.get("dropped")
                if missed and not _live(self.source):
                    # a file watched whole loses none to the device: what is missing is what its rate skips
                    why = (
                        "were skipped by its rate"
                        if self._whole
                        else "went by while this device was busy"
                    )
                    words += f"; {missed:,} more {why}"
            self.state = "ended"
            self.feed.note(None, words)
        self._ready.set()


def _live(source: str) -> bool:
    """Whether a source goes on by itself (a camera, a stream), where a file has an end."""
    return bool(_CAMERA.match(source)) or source.lower().startswith(_STREAM_SCHEMES)


# ----------------------------------------------------------------------------------------------------- on any device


class LogWatch(Watch):
    """A deployment's or a workflow's Live log on the platform: what its stream sees, whatever device runs it. One
    stream is followed at a time: the first to say something, then another once that one has ended."""

    where = "the platform's log"

    def __init__(
        self,
        name: str,
        *,
        run: str,
        records: Callable[[], Iterator[LogRecord]],
        session: str | None = None,
    ) -> None:
        super().__init__(name, run=run, source="its Live log")
        self._records = records
        self._only = session
        self._following: str | None = session
        #: The images its stream captured: (the feed's time, the record).
        self.captures: deque[tuple[float, LogRecord]] = deque(maxlen=200)

    def close(self) -> None:
        # The reader is inside a request the platform holds open: it ends with the process, or at its next record.
        self._closing.set()
        if self.state not in OVER:
            self.state = "stopped"

    def _read(self) -> None:
        self.state = "listening"
        self._ready.set()
        for record in self._records():
            if self._closing.is_set():
                return
            self._take(record)

    def _take(self, r: LogRecord) -> None:
        if r.kind == "gap":
            self.feed.note(None, "some of the log could not be carried live")
            return
        if r.time is None:
            return
        if self._wall is None:
            self._wall = r.time.timestamp()
        t = r.time.timestamp() - self._wall
        if r.source is not None and r.source.kind in _ON_THEIR_OWN and r.kind != "capture":
            self._one(r, t)
            return
        if self._following is None or (self.state == "ended" and self._only is None):
            if r.kind == "status" and r.status is not None and r.status.state == "ended":
                return
            if self._following is not None and r.session != self._following:
                self.feed.restart()
            self._following = r.session
            self.state = "running"
            device = r.source.device if r.source is not None else None
            self.feed.note(t, f"a stream on {_DEVICES.get(device or '', device or 'a device')}")
        if r.session != self._following:
            return
        if r.kind == "frame":
            scene = scene_of_record(r, t)
            if scene is not None:
                self._seen(scene)
        elif r.kind == "event":
            event = happening_of_record(r, t)
            if event is not None:
                self.feed.tell(event)
                self._keep_pictures()
        elif r.kind == "capture":
            self.captures.append((t, r))
        elif r.kind == "stats" and r.stats is not None:
            self.stats = r.stats.model_dump(exclude_none=True)
        elif r.kind == "status" and r.status is not None:
            self._status(t, r.status.state, r.status.reason)

    def _one(self, r: LogRecord, t: float) -> None:
        """An image on its own. Each one sent to an endpoint is a session that ends with it: no stream to follow."""
        scene = scene_of_record(r, t) if r.kind == "frame" else None
        event = happening_of_record(r, t) if r.kind == "event" else None
        if scene is not None:
            self.state = "running"
            self.feed.still(scene)
        elif event is not None:
            self.feed.tell(event)

    def _status(self, t: float, state: str, reason: str | None) -> None:
        if state == self.state:
            return
        self.state = state
        said = {"paused": "its source sends no frames", "stalled": "nothing heard from it"}.get(
            state
        )
        if state == "ended":
            said = f"the stream ended{f' ({reason})' if reason else ''}"
        if said:
            self.feed.note(t, said)


#: What a log's images were run from, where each has nothing to do with the one before.
_ON_THEIR_OWN = frozenset({"image", "dataset", "export"})
_DEVICES = {"ios": "an iPhone", "browser": "a browser", "cloud": "a cloud GPU", "edge": "a device"}


__all__ = ["OVER", "LocalWatch", "LogWatch", "Watch"]
