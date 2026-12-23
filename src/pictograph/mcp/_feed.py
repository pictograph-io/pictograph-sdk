"""The compact feed a live run is read by: what changed, one short line each (ROADMAP Program E, "Event tokens").

    @12.0 S car:3[C4,E5,F5] person:1[B2] zone.door:0          what is in view (a keyframe)
    @12.4 + person#41 B3 .9                                   it appeared, with its best confidence so far
    @13.1 > person#41 zone.door enter                         the workflow's own event
    @15.3 ~ car#17 C4->D4                                     it moved a cell (kept; sent when asked for)
    @16.0 ! flicker car#17 car|truck x4/2s                    one object, two classes: a review signal
    @18.2 - person#41 dwell=5.1s                              it left
    @20.0 # the camera dropped; opening it again              the run itself
    @21.4 > image car:37 bus:1                                one image on its own, sent to an endpoint

Time is the run's own, to 0.1 s. A place in the picture is one of 8 x 8 cells, A1 the top left to H8 the bottom right,
by the box's centre (where the engine's lines and zones test it too). A confidence is its tenth. An object keeps its
track's number, the one drawn on a picture of it.

A read (:meth:`Feed.read`) costs at most what the reader allows. What does not fit is merged: the newest lines and the
rare ones stay whole, and the rest becomes spans, each class's arrivals, departures and most in view at once -

    @0.0-60.0 = car +31 -28 max9 | > line.Gate out car x14

- so a count is never lost, only the moments behind it. Pure: no clock, no network, no MCP.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, TypedDict

from pictograph.mcp._tracks import Box, Follower

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

GRID = 8
#: A line's kinds, and the mark each is written with.
MARKS = {
    "state": "S",
    "appeared": "+",
    "left": "-",
    "moved": "~",
    "event": ">",
    "flicker": "!",
    "note": "#",
}
#: What a read sends when it is not asked for kinds: everything but the moves.
DEFAULT_KINDS = frozenset(k for k in MARKS if k != "moved")
#: How far past a cell's edge a centre must be to have left it, in cells: an object on an edge does not flap.
EDGE = 0.1
#: A class change on one object is a flicker at this many in this long, said again only after QUIET_S.
FLICKER_CHANGES, FLICKER_S, QUIET_S = 3, 2.0, 10.0
#: An object is believed once its best confidence times the seconds it has been seen reaches this: 0.2 s for a sure one,
#: over half a second for a faint one. A frame's noise is never a line.
BELIEVED = 0.18
#: How many different cells a crowd's class lists.
CELLS_LISTED = 8
#: The widths a merged read's spans may have, in seconds.
SPANS = (5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600, 7200, 21600, 86400)
MOST_SPANS = 12
#: A thing that happened at most this often in what is being merged stays whole.
RARE = 2

_PIECE = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]")


def cell(x: float, y: float) -> str:
    """The cell a point is in (fractions of the frame from its top left)."""
    col, row = (min(GRID - 1, max(0, math.floor(v * GRID))) for v in (x, y))
    return f"{chr(65 + col)}{row + 1}"


def _centre(box: Box) -> tuple[float, float]:
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def band(confidence: float) -> str:
    """A confidence as its tenth: ``.9`` is 0.90 and up."""
    return f".{min(9, max(0, math.floor(confidence * 10 + 1e-9)))}"


def word(name: str) -> str:
    """A name as one word."""
    return "_".join(name.split()) or "object"


def tokens(text: str) -> int:
    """About what a text costs a model to read: a mark each, a word's six letters, a number's three digits."""
    n = text.count("\n")
    for piece in _PIECE.findall(text):
        if piece[0].isdigit():
            n += (len(piece) + 2) // 3
        elif piece[0].isalpha():
            n += (len(piece) + 5) // 6
        else:
            n += 1
    return n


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
    ``one_joint``: all that is seen of a pose, whose ``track`` may be the pose's or that joint's own (:class:`Feed`)."""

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
    """A workflow's event: where, what it says, and the object it is about when it is about one."""

    t: float
    kind: str
    place: str | None
    said: str
    name: str | None = None
    track: int | None = None


@dataclass(frozen=True)
class Line:
    """One line of the feed. ``key`` is what makes two lines the same thing happening again."""

    seq: int
    t: float
    kind: str
    text: str
    name: str | None = None
    track: int | None = None
    key: tuple[str, ...] = ()
    #: Every class in it, where that is not one ``name``.
    among: frozenset[str] = frozenset()


class Asked(TypedDict):
    """Which lines a reader wants: of these classes, of these kinds, at these lines and zones (as the feed writes them:
    ``line.gate``). None or empty: all."""

    classes: Iterable[str] | None
    kinds: Iterable[str] | None
    places: Iterable[str] | None


@dataclass(frozen=True)
class Digest:
    """A read: its text, the cursor the next one goes on from, how many lines had already been let go, and whether any
    of it was merged."""

    text: str
    cursor: int
    missed: int = 0
    merged: bool = False


@dataclass
class _Track:
    number: int
    first: float
    last: float
    cell_in: str | None
    cell: str | None
    name: str  # what it mostly is
    latest: str  # what it was last taken for
    best: float
    votes: Counter[str]
    hits: int = 1
    said: str | None = None  # the name its appearance was written with; None: not written yet
    changes: deque[float] = field(default_factory=deque)
    quiet_until: float = -math.inf

    @property
    def tag(self) -> bool:
        return self.cell is None

    def label(self) -> str:
        return word(self.name) if self.tag else f"{word(self.name)}#{self.number}"


def _outside(at: str, x: float, y: float) -> bool:
    """Whether a centre is clearly out of the cell ``at``."""
    col, row = ord(at[0]) - 65, int(at[1:]) - 1
    dx, dy = x * GRID - col, y * GRID - row
    return min(dx, dy) < -EDGE or max(dx, dy) > 1 + EDGE


class Feed:
    """One run's feed: told each frame's scene and each event in order, read by any number of readers."""

    def __init__(
        self,
        *,
        keyframe_s: float = 30.0,
        gone_s: float = 1.0,
        keep: int = 20_000,
    ) -> None:
        self._keyframe_s, self._gone_s = keyframe_s, gone_s
        self._lock = threading.RLock()
        self._lines: deque[Line] = deque()
        self._keep = keep
        self._seq = 0
        self._base: Counter[str] = (
            Counter()
        )  # who was in view when the oldest kept line was written
        self._tracks: dict[int | str, _Track] = {}
        self._tallies: Mapping[str, str] = {}
        self._still: Scene | None = None  # the last image, where each is on its own
        self._follower = Follower(gone_s)
        self._numbered = False  # the run numbers its own objects
        # A pose's joints were seen to share a track (an engine before D-133 gives each its own).
        self._shared = False
        self._t = 0.0
        self._keyed_at = 0.0
        self._keyed_seq = 0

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
            if t - self._keyed_at >= self._keyframe_s and self._seq > self._keyed_seq:
                self._write("state", t, self._state())
                self._keyed_at, self._keyed_seq = t, self._seq
            return replace(scene, t=t, seen=seen)

    def still(self, scene: Scene) -> None:
        """Take in an image that has nothing to do with the one before (one sent to an endpoint, a dataset's): what is
        in it, a line of its own. Nothing is followed from one to the next."""
        with self._lock:
            self._still = scene
            self._t = max(self._t, scene.t)
            found = Counter(word(s.name) for s in scene.seen)
            each = [f"{n}:{c}" for n, c in sorted(found.items(), key=lambda kv: (-kv[1], kv[0]))]
            self._write(
                "event",
                scene.t,
                f"image {' '.join(each) or 'nothing'}",
                key=("image", " ".join(sorted(found)) or "nothing"),
                among=frozenset(n.lower() for n in found),
            )

    def tell(self, event: Happening) -> None:
        """Take in an event of the workflow's own."""
        with self._lock:
            who, names = None, frozenset[str]()
            if event.name is not None:
                known = self._tracks.get(event.track) if event.track is not None else None
                who = word(known.name if known is not None else event.name)
                # what the line says, and what the engine called it: a joint, on a line that names joints
                names = frozenset({who.lower(), word(event.name).lower()})
            about = f"{who}#{event.track}" if who is not None and event.track is not None else who
            where = word(event.place) if event.place else event.kind
            parts = [p for p in (about, where, event.said) if p]
            self._t = max(self._t, event.t)
            self._write(
                "event",
                event.t,
                " ".join(parts),
                name=event.name,
                track=event.track,
                key=(where, re.sub(r"\s*\w+=.*", "", event.said), who or ""),
                among=names,
            )

    def note(self, t: float | None, text: str) -> None:
        """Say something of the run itself (``t``: when; None: now)."""
        with self._lock:
            t = self._t if t is None else t
            self._t = max(self._t, t)
            self._write("note", t, text, key=("note", text))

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
            # are the numbers, and what the feed had been following itself is let go.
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
        x, y = _centre(s.box) if s.box else (0.0, 0.0)
        track = self._tracks.get(key)
        if track is None:
            here = cell(x, y) if s.box else None
            votes: Counter[str] = Counter({s.name: 1})
            self._tracks[key] = _Track(
                s.track or 0, t, t, here, here, s.name, s.name, s.confidence, votes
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
            if track.cell is not None:
                track.cell = cell(x, y)
            if track.hits < 2 or track.best * (t - track.first) < BELIEVED:
                return
            track.said = track.name
            at = f" {track.cell_in}" if track.cell_in else ""
            self._of(track, "appeared", track.first, f"{track.label()}{at} {band(track.best)}")
        elif track.cell is not None and _outside(track.cell, x, y):
            now = cell(x, y)
            if now != track.cell:
                self._of(track, "moved", t, f"{track.label()} {track.cell}->{now}")
                track.cell = now
        self._flicker(track, t)

    def _flicker(self, track: _Track, t: float) -> None:
        while track.changes and t - track.changes[0] > FLICKER_S:
            track.changes.popleft()
        if len(track.changes) >= FLICKER_CHANGES and t >= track.quiet_until:
            track.quiet_until = t + QUIET_S
            names = "|".join(word(n) for n, _ in track.votes.most_common(3))
            said = f"flicker {track.label()} {names} x{len(track.changes)}/{FLICKER_S:g}s"
            self._of(track, "flicker", t, said)
        elif track.said not in (None, track.name):
            self._of(track, "flicker", t, f"flicker {track.label()} was {word(track.said or '')}")
            track.said = track.name

    def _let_go(self, t: float, *, tags: bool = True) -> None:
        gone = [
            k
            for k, tr in self._tracks.items()
            if t - tr.last > self._gone_s and (tags or not tr.tag)
        ]
        for k in sorted(gone, key=lambda k: self._tracks[k].last):
            track = self._tracks.pop(k)
            if track.said is None:
                continue
            path = f" {track.cell_in}->{track.cell}" if track.cell != track.cell_in else ""
            stay = f"dwell={track.last - track.first:.1f}s"
            self._of(track, "left", track.last, f"{track.label()}{path} {stay}")

    def _of(self, track: _Track, kind: str, t: float, text: str) -> None:
        # A departure is counted against the name its arrival was: the two always balance.
        name = (track.said or track.name) if kind in ("appeared", "left") else track.name
        self._write(
            kind, t, text, name=name, track=None if track.tag else track.number, key=(kind, name)
        )

    def _write(
        self,
        kind: str,
        t: float,
        text: str,
        *,
        name: str | None = None,
        track: int | None = None,
        key: tuple[str, ...] = (),
        among: frozenset[str] = frozenset(),
    ) -> None:
        self._seq += 1
        self._lines.append(
            Line(self._seq, t, kind, f"@{t:.1f} {MARKS[kind]} {text}", name, track, key, among)
        )
        while len(self._lines) > self._keep:
            old = self._lines.popleft()
            if old.name is not None and old.kind in ("appeared", "left"):
                self._base[old.name] += 1 if old.kind == "appeared" else -1

    def _state(self, classes: frozenset[str] | None = None) -> str:
        if self._still is None:
            seen = [(tr.name, tr.cell) for tr in self._tracks.values() if tr.said is not None]
        else:
            seen = [(s.name, cell(*_centre(s.box)) if s.box else None) for s in self._still.seen]
        shown = [x for x in seen if classes is None or word(x[0]).lower() in classes]
        cells: dict[str, Counter[str]] = {}
        for name, at in shown:
            if at is not None:
                cells.setdefault(name, Counter())[at] += 1
        parts = []
        for name, where in sorted(cells.items(), key=lambda kv: (-kv[1].total(), kv[0])):
            order = sorted(where.items(), key=lambda kv: (-kv[1], kv[0][1], kv[0][0]))
            listed = [c if n == 1 else f"{c}x{n}" for c, n in order[:CELLS_LISTED]]
            if len(order) > CELLS_LISTED:
                listed.append("..")
            parts.append(f"{word(name)}:{where.total()}[{','.join(listed)}]")
        parts += sorted(word(name) for name, at in shown if at is None)
        tallies = [f"{word(place)}:{count}" for place, count in self._tallies.items()]
        nothing = f"no {' or '.join(sorted(classes))}" if classes else "empty"
        return " ".join([*(parts or [nothing]), *tallies])

    # ----------------------------------------------------------------------------------------------- what it answers

    @property
    def cursor(self) -> int:
        """The newest line's number: a read from here gives only what comes after."""
        with self._lock:
            return self._seq

    @property
    def now(self) -> float:
        """The run's time, seconds."""
        with self._lock:
            return self._t

    def track_span(self, number: int) -> tuple[float, float] | None:
        """When an object was in view, by its number: from its first line to its last, or now."""
        with self._lock:
            live = self._tracks.get(number)
            if live is not None:
                return live.first, live.last
            at = [line.t for line in self._lines if line.track == number]
            return (min(at), max(at)) if at else None

    def lost(self, since: int) -> int:
        """How many lines past ``since`` were let go: only so many are kept."""
        with self._lock:
            first = self._lines[0].seq if self._lines else self._seq + 1
            return max(0, first - since - 1)

    def lines_after(self, since: int) -> list[Line]:
        """Every line past ``since``, as written."""
        with self._lock:
            if since >= self._seq:
                return []
            out = []
            for line in reversed(self._lines):
                if line.seq <= since:
                    break
                out.append(line)
            return out[::-1]

    def first_after(
        self,
        since: int,
        *,
        classes: Iterable[str] | None = None,
        kinds: Iterable[str] | None = None,
        places: Iterable[str] | None = None,
    ) -> Line | None:
        """The first line past ``since`` a reader asking for these would be woken by (a keyframe wakes no one)."""
        wanted = _wanted(classes, kinds, places)
        with self._lock:
            if since >= self._seq:
                return None
            return next(
                (x for x in self._lines if x.seq > since and x.kind != "state" and wanted(x)), None
            )

    def read(
        self,
        since: int,
        *,
        max_tokens: int = 800,
        classes: Iterable[str] | None = None,
        kinds: Iterable[str] | None = None,
        places: Iterable[str] | None = None,
    ) -> Digest:
        """What happened past ``since``, in at most about ``max_tokens``, then what is in view now."""
        named = _words(classes)
        wanted = _wanted(classes, kinds, places)
        with self._lock:
            missed = self.lost(since)
            every = sorted(self._lines, key=lambda x: (x.t, x.seq))
            base = Counter(self._base)
            now = f"@{self._t:.1f} S {self._state(named)}"
            cursor = self._seq
        lines = [x for x in every if x.seq > since and wanted(x)]
        text, merged = _fit(lines, every, base, now, max_tokens)
        return Digest(text, cursor, missed, merged)


def _words(names: Iterable[str] | None) -> frozenset[str] | None:
    out = frozenset(word(n).lower() for n in names or ())
    return out or None


def _wanted(
    classes: Iterable[str] | None, kinds: Iterable[str] | None, places: Iterable[str] | None
) -> _Wanted:
    at = _words(places)
    if at:
        kinds = ("event",)  # all that happens at a place
    # what is said of the source itself (it dropped, it ended) is told whatever was asked for
    return _Wanted(_words(classes), frozenset(kinds) | {"note"} if kinds else DEFAULT_KINDS, at)


@dataclass(frozen=True)
class _Wanted:
    classes: frozenset[str] | None
    kinds: frozenset[str]
    places: frozenset[str] | None = None

    def __call__(self, line: Line) -> bool:
        if line.kind not in self.kinds:
            return False
        if self.places and line.kind == "event" and line.key[0].lower() not in self.places:
            return False
        if self.classes is None or line.kind in ("state", "note"):
            return True
        named = line.among or ({word(line.name).lower()} if line.name is not None else set())
        return bool(self.classes & named)


# ---------------------------------------------------------------------------------------------------- fitting a read


def _cost(lines: Iterable[str]) -> int:
    return sum(tokens(x) + 1 for x in lines)


def _fit(
    lines: Sequence[Line], every: Sequence[Line], base: Counter[str], now: str, room: int
) -> tuple[str, bool]:
    """The lines and what is in view now, whole when they fit, else merged."""
    if _cost([*(x.text for x in lines), now]) <= room:
        return "\n".join([*(x.text for x in lines), now]), False
    lines = [
        x for x in lines if x.kind != "state"
    ]  # what is in view now says what a keyframe would
    if _cost([*(x.text for x in lines), now]) <= room:
        return "\n".join([*(x.text for x in lines), now]), False
    left = max(0, room - _cost([now]))
    tail = _take(reversed(lines), left / 3)
    older = [x for x in lines if x.seq not in tail]
    again = Counter(x.key for x in older)
    odd = sorted((x for x in older if again[x.key] <= RARE), key=lambda x: (again[x.key], -x.t))
    kept = tail | _take(odd, left / 4, stop=False)
    rest = [x for x in older if x.seq not in kept]
    whole = [x.text for x in lines if x.seq in kept]
    spans = _spans(rest, every, base, left - _cost(whole))
    return "\n".join([*spans, *whole, now]), True


def _take(lines: Iterable[Line], room: float, *, stop: bool = True) -> set[int]:
    """The lines that fit, in the order given (``stop``: up to the first that does not)."""
    out: set[int] = set()
    for x in lines:
        cost = tokens(x.text) + 1
        if cost > room:
            if stop:
                break
            continue
        room -= cost
        out.add(x.seq)
    return out


def _spans(lines: list[Line], every: Sequence[Line], base: Counter[str], room: int) -> list[str]:
    """``lines`` as spans of time, the narrowest that fit ``room``."""
    if not lines:
        return []
    start, end = lines[0].t, lines[-1].t
    crowd = _in_view(every, base)
    for width in (*SPANS, math.inf):
        if (end - start) / width > MOST_SPANS:
            continue
        out = [
            f"@{a:.1f}-{b:.1f} = {' | '.join(_counted(group, crowd, a, b))}"
            for a, b, group in _cut(lines, width)
        ]
        if _cost(out) <= room:
            return out
    counted = _counted(lines, crowd, start, end)
    while len(counted) > 1:
        counted.pop()
        one = f"@{start:.1f}-{end:.1f} = {' | '.join([*counted, '..'])}"
        if _cost([one]) <= room:
            return [one]
    return [f"@{start:.1f}-{end:.1f} = {len(lines)} lines"]


def _cut(lines: list[Line], width: float) -> list[tuple[float, float, list[Line]]]:
    """``lines`` in spans of ``width`` seconds of the run's time: from when, to when, which. A sliver at either end is
    part of the span beside it."""
    start, end = lines[0].t, lines[-1].t
    if math.isinf(width):
        return [(start, end, lines)]
    first, last = math.floor(start / width), math.floor(end / width)
    if first < last and (first + 1) * width - start < width / 4:
        first += 1
    if first < last and end - last * width < width / 4:
        last -= 1
    groups: dict[int, list[Line]] = {}
    for x in lines:
        groups.setdefault(min(last, max(first, math.floor(x.t / width))), []).append(x)
    return [
        (start if n == first else n * width, end if n == last else (n + 1) * width, group)
        for n, group in sorted(groups.items())
    ]


def _in_view(every: Sequence[Line], base: Counter[str]) -> dict[str, list[tuple[float, int]]]:
    """How many of each class were in view from each time one came or left."""
    now = Counter(base)
    out: dict[str, list[tuple[float, int]]] = {n: [(-math.inf, c)] for n, c in base.items()}
    for x in every:
        if x.name is not None and x.kind in ("appeared", "left"):
            now[x.name] += 1 if x.kind == "appeared" else -1
            out.setdefault(x.name, [(-math.inf, 0)]).append((x.t, now[x.name]))
    return out


def _most(steps: list[tuple[float, int]], a: float, b: float) -> int:
    """The most in view at once from ``a`` to ``b``."""
    before = [n for t, n in steps if t <= a]
    return max([before[-1] if before else 0, *(n for t, n in steps if a < t <= b)])


def _counted(
    lines: list[Line], crowd: dict[str, list[tuple[float, int]]], a: float, b: float
) -> list[str]:
    """A span's words: each class's comings and goings (the most seen first), its events, its flickers."""
    came: Counter[str] = Counter()
    went: Counter[str] = Counter()
    events: Counter[tuple[str, ...]] = Counter()
    other: Counter[str] = Counter()
    for x in lines:
        if x.kind == "appeared" and x.name is not None:
            came[x.name] += 1
        elif x.kind == "left" and x.name is not None:
            went[x.name] += 1
        elif x.kind == "event":
            events[x.key] += 1
        else:
            other[x.kind] += 1
    out = []
    for name in sorted({*came, *went}, key=lambda n: (-came[n] - went[n], n)):
        most = _most(crowd.get(name, []), a, b)
        out.append(f"{word(name)} +{came[name]} -{went[name]} max{most}")
    out += [f"> {' '.join(p for p in key if p)} x{n}" for key, n in events.most_common()]
    out += [f"{MARKS[kind]} x{n}" for kind, n in sorted(other.items())]
    return out


__all__ = [
    "DEFAULT_KINDS",
    "MARKS",
    "Digest",
    "Feed",
    "Happening",
    "Line",
    "Scene",
    "Seen",
    "band",
    "cell",
    "tokens",
    "word",
]
