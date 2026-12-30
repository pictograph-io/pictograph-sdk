"""What has been seen on a stream: who is in view, who came and went, and what happened at its lines and zones.

The thread that reads a stream tells its :class:`History` each frame's scene and each event, in order; the tools read it
on theirs. It keeps an object's number from frame to frame (the engine's own where it tracks them), believes an object
only once it has been seen long enough to be no flicker of the model, and writes down what happens as
:class:`Happening`: the monitor (:mod:`pictograph.mcp._monitor`) decides what of it an agent is told of, and the last few
are what an event is told with. Pure: no clock, no network, no MCP.
"""

from __future__ import annotations

import math
import threading
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from pictograph.mcp._say import lasting
from pictograph.mcp._tracks import Follower

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from pictograph.mcp._tracks import Box

#: A class change on one object is a mix-up at this many in this long, noted again only after QUIET_S.
MIXED_CHANGES, MIXED_S, QUIET_S = 3, 2.0, 10.0
#: An object is believed once its best confidence times the seconds it has been seen reaches this: 0.2 s for a sure one,
#: over half a second for a faint one. A frame's noise is nothing that happened.
BELIEVED = 0.18
#: What happens at a workflow's lines and zones.
AT_PLACES = frozenset({"crossing", "entry", "exit", "dwell"})


@dataclass(frozen=True)
class Shape:
    """What an object is drawn as where that is more than its box: points as fractions of the frame, x and y in turn.

    ``polygon``: a ring each. ``polyline``: one path. ``turned``: a rotated box's centre, its own two sides (both as
    fractions of the frame's width, so turning keeps them) and its angle in degrees. ``joints``: a point for each of
    ``names``; ``whose``: which pose they are of, where each joint is an object of its own."""

    kind: Literal["polygon", "polyline", "turned", "joints"]
    paths: tuple[Sequence[float], ...]
    names: tuple[str, ...] = ()
    whose: int | None = None


@dataclass(frozen=True)
class Seen:
    """One object of a frame. ``box`` is ``(x, y, w, h)`` in fractions of the frame; None: a label of the whole frame.
    ``one_joint``: all that is seen of a pose, whose ``track`` may be the pose's or that joint's own
    (:class:`History`)."""

    name: str
    confidence: float
    box: Box | None
    track: int | None = None
    shape: Shape | None = field(default=None, compare=False, repr=False)
    one_joint: bool = field(default=False, compare=False, repr=False)


@dataclass(frozen=True)
class Scene:
    """What a model answered on one frame: when, what it saw, and what the workflow's lines and zones count by now."""

    t: float
    index: int
    seen: tuple[Seen, ...] = ()
    tallies: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Happening:
    """Something that happened. ``kind``: ``crossing``, ``entry``, ``exit`` or ``dwell`` at a line or zone (``place``);
    ``appeared``, ``left`` or ``mixed`` (one object taken for two classes) in view; ``image``, one on its own; ``note``,
    the stream itself, and ``began``, a source an agent itself asked for; or a workflow's other event, with its own words
    (``said``)."""

    t: float
    kind: str
    place: str | None = None
    #: A crossing: ``in`` or ``out``.
    way: str | None = None
    #: How long, in seconds: a dwell so far, or the whole of a visit that ended.
    stay: float | None = None
    name: str | None = None
    track: int | None = None
    said: str | None = None
    #: Every class it is about, lower case: its object's, and the joint's that crossed.
    among: frozenset[str] = frozenset()

    @property
    def who(self) -> str:
        """The object it is about, by the number drawn beside it: ``person #41``."""
        if self.name is None:
            return "something"
        return self.name if self.track is None else f"{self.name} #{self.track}"

    @property
    def words(self) -> str:
        """What happened, in a sentence without its full stop."""
        if self.said is not None:
            return f"{self.place}: {self.said}" if self.place else self.said
        where = self.place or "it"
        if self.kind == "crossing":
            return f"{self.who} crossed {where}" + (f", {self.way}" if self.way else "")
        if self.kind == "entry":
            return f"{self.who} entered {where}"
        if self.kind == "exit":
            return f"{self.who} left {where}" + _after(self.stay)
        if self.kind == "dwell":
            stayed = f" for {lasting(self.stay)}" if self.stay is not None else ""
            return f"{self.who} has been in {where}{stayed}"
        if self.kind == "appeared":
            return f"{self.who} came into view"
        if self.kind == "left":
            return f"{self.who} left the view" + _after(self.stay)
        return f"{self.place}: {self.kind}" if self.place else self.kind


def _after(stay: float | None) -> str:
    return f" after {lasting(stay)}" if stay is not None else ""


@dataclass
class _Track:
    number: int
    first: float
    last: float
    name: str  # what it mostly is
    latest: str  # what it was last taken for
    best: float
    votes: Counter[str]
    tag: bool = False  # a label of the whole frame, not an object in it
    hits: int = 1
    said: str | None = None  # the name it appeared as; None: not believed yet
    changes: deque[float] = field(default_factory=deque)
    quiet_until: float = -math.inf


class History:
    """One stream's: told each frame's scene and each event in order, read by any number of readers."""

    def __init__(self, *, gone_s: float = 1.0, keep: int = 5_000) -> None:
        self._gone_s = gone_s
        self._lock = threading.RLock()
        self._kept: deque[tuple[int, Happening]] = deque(maxlen=keep)
        self._seq = 0
        self._tracks: dict[int | str, _Track] = {}
        #: When each object no longer in view was: its first moment and its last.
        self._spans: dict[int, tuple[float, float]] = {}
        self._tallies: Mapping[str, str] = {}
        self._still: Scene | None = None  # the last image, where each is on its own
        self._follower = Follower(gone_s)
        self._numbered = False  # the run numbers its own objects
        # A pose's joints were seen to share a track (an engine before D-133 gives each its own).
        self._shared = False
        self._t = 0.0

    # ----------------------------------------------------------------------------------------------- what it is told

    def see(self, scene: Scene) -> Scene:
        """Take one frame's scene in; answers it with every followed object's number."""
        with self._lock:
            self._still = None
            t = self._t = max(self._t, scene.t)
            if scene.tallies:
                self._tallies = dict(scene.tallies)
            seen = self._number(t, scene.seen)
            for s in seen:
                self._sight(t, s)
            self._let_go(t)
            return replace(scene, t=t, seen=seen)

    def still(self, scene: Scene) -> None:
        """Take in an image that has nothing to do with the one before (one sent to an endpoint, a dataset's). Nothing
        is followed from one to the next."""
        with self._lock:
            self._still = scene
            self._t = max(self._t, scene.t)
            found = counted(s.name for s in scene.seen)
            among = frozenset(s.name.lower() for s in scene.seen)
            self._write(Happening(scene.t, "image", said=f"an image: {found}", among=among))

    def tell(self, event: Happening) -> None:
        """Take in an event of the workflow's own. Its object is named as the history knows it: a pose whose hand crossed
        a line is the person, and still among the crossings of hands."""
        with self._lock:
            self._t = max(self._t, event.t)
            among = event.among
            if event.name is not None:
                known = self._tracks.get(event.track) if event.track is not None else None
                name = known.name if known is not None else event.name
                among |= {name.lower(), event.name.lower()}
                event = replace(event, name=name)
            self._write(replace(event, among=among))

    def note(self, t: float | None, text: str, *, kind: str = "note") -> None:
        """Say something of the stream itself (``t``: when; None: now)."""
        with self._lock:
            t = self._t if t is None else t
            self._t = max(self._t, t)
            self._write(Happening(t, kind, said=text))

    def restart(self) -> None:
        """Another source, or the same one from its beginning: what was in view left with the old one."""
        with self._lock:
            self._let_go(math.inf)
            self._follower = Follower(self._gone_s)
            self._numbered = self._shared = False

    # ------------------------------------------------------------------------------------------------- what it keeps

    def _number(self, t: float, seen: tuple[Seen, ...]) -> tuple[Seen, ...]:
        if not self._shared:
            self._shared = any(
                s.track is not None and s.shape is not None and len(s.shape.names) > 1 for s in seen
            )
        if not self._shared:
            seen = tuple(replace(s, track=None) if s.one_joint else s for s in seen)
        boxes = [s for s in seen if s.box is not None]
        if not self._numbered and any(s.track is not None for s in boxes):
            # The run numbers its own objects (its tracker's first numbers come a frame or two in): from here on those
            # are the numbers, and what the history had been following itself is let go.
            self._numbered = True
            self._let_go(math.inf, tags=False)
        if self._numbered:
            return seen
        numbers = iter(self._follower.follow(t, [(s.name, s.box) for s in boxes if s.box]))
        return tuple(s if s.box is None else replace(s, track=next(numbers)) for s in seen)

    def _sight(self, t: float, s: Seen) -> None:
        if s.box is not None and s.track is None:
            return  # the run's tracker has not taken it up (yet)
        key: int | str = s.name if s.box is None or s.track is None else s.track
        track = self._tracks.get(key)
        if track is None:
            votes: Counter[str] = Counter({s.name: 1})
            self._tracks[key] = _Track(
                s.track or 0, t, t, s.name, s.name, s.confidence, votes, tag=s.box is None
            )
            return
        track.last = t
        track.hits += 1
        track.votes[s.name] += 1
        if s.name != track.latest:
            track.latest = s.name
            track.changes.append(t)
        track.name = track.votes.most_common(1)[0][0]
        track.best = max(track.best, s.confidence)
        if track.said is None:
            if track.hits < 2 or track.best * (t - track.first) < BELIEVED:
                return
            track.said = track.name
            self._of(track, "appeared", track.first)
        self._mixed(track, t)

    def _mixed(self, track: _Track, t: float) -> None:
        while track.changes and t - track.changes[0] > MIXED_S:
            track.changes.popleft()
        if len(track.changes) >= MIXED_CHANGES and t >= track.quiet_until:
            track.quiet_until = t + QUIET_S
            names = " or ".join(n for n, _ in track.votes.most_common(3))
            self._of(track, "mixed", t, said=f"#{track.number} was taken for {names} by turns")
        elif track.said not in (None, track.name):
            self._of(track, "mixed", t, said=f"{track.name} #{track.number} was {track.said}")
            track.said = track.name

    def _let_go(self, t: float, *, tags: bool = True) -> None:
        gone = [
            k
            for k, tr in self._tracks.items()
            if t - tr.last > self._gone_s and (tags or not tr.tag)
        ]
        for k in sorted(gone, key=lambda k: self._tracks[k].last):
            track = self._tracks.pop(k)
            if not track.tag:
                self._spans[track.number] = (track.first, track.last)
            if track.said is not None:
                self._of(track, "left", track.last, stay=track.last - track.first)
        while len(self._spans) > 20_000:
            del self._spans[next(iter(self._spans))]

    def _of(
        self,
        track: _Track,
        kind: str,
        t: float,
        *,
        stay: float | None = None,
        said: str | None = None,
    ) -> None:
        name = (track.said or track.name) if kind in ("appeared", "left") else track.name
        number = None if track.tag else track.number
        among = frozenset({name.lower()})
        self._write(Happening(t, kind, stay=stay, name=name, track=number, said=said, among=among))

    def _write(self, what: Happening) -> None:
        self._seq += 1
        self._kept.append((self._seq, what))

    # ----------------------------------------------------------------------------------------------- what it answers

    @property
    def cursor(self) -> int:
        """The newest happening's number: :meth:`after` it gives only what comes next."""
        with self._lock:
            return self._seq

    @property
    def now(self) -> float:
        """The stream's time, seconds."""
        with self._lock:
            return self._t

    def after(self, seq: int) -> list[Happening]:
        """What happened past a cursor, in the order it was told."""
        with self._lock:
            out = []
            for n, what in reversed(self._kept):
                if n <= seq:
                    break
                out.append(what)
            return out[::-1]

    def before(
        self, t: float, most: int, kinds: Collection[str], *, but: Collection[Happening] = ()
    ) -> list[Happening]:
        """The last ``most`` of these kinds up to a moment, the oldest first."""
        with self._lock:
            found = [h for _, h in self._kept if h.t <= t and h.kind in kinds and h not in but]
        return sorted(found, key=lambda h: h.t)[-most:]

    def in_view(self) -> str:
        """Who is in view now, counted: ``person 2, car 1``; ``nothing`` when nobody is."""
        with self._lock:
            if self._still is not None:
                return counted(s.name for s in self._still.seen)
            return counted(tr.name for tr in self._tracks.values() if tr.said is not None)

    @property
    def tallies(self) -> Mapping[str, str]:
        """What each line has counted and each zone holds, by its name."""
        with self._lock:
            return dict(self._tallies)

    def track_span(self, number: int) -> tuple[float, float] | None:
        """When an object was in view, by its number: from its first moment to its last, or now."""
        with self._lock:
            live = self._tracks.get(number)
            return (live.first, live.last) if live is not None else self._spans.get(number)


def counted(names: Iterable[str]) -> str:
    """Names counted, the most first: ``person 2, car 1``."""
    found = Counter(names)
    rows = sorted(found.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{name} {n}" for name, n in rows) or "nothing"


__all__ = ["AT_PLACES", "Happening", "History", "Scene", "Seen", "Shape", "counted"]
