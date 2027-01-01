"""The Agent monitor: the events somebody chose on a stream, and what an agent is sent of each.

An agent never reads a stream. It says what matters - a line crossed inwards, somebody in a zone for over half a minute, a
picture every ten minutes - and is sent, each time it happens, the picture of that moment under a caption that says what
it was, with what led up to it. A :class:`Monitor` hears each frame and each happening on the thread that reads the
stream, so nothing is missed while the agent is busy; what happens within ``every`` seconds goes out as one message.

Lines and zones are the deployment's own, and what crosses or enters them is the engine's word. How long somebody stays,
the average and the number inside are followed here (:class:`~pictograph.mcp._scenes.Residents`), so a monitor may ask for
any time or number, whatever the deployment was drawn with. Of a stream on another device there is its Live log: the
events its deployment has, and a picture where it captures one.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from pictograph.mcp._desk import ToldError
from pictograph.mcp._history import AT_PLACES, Happening, counted
from pictograph.mcp._say import lasting, letters, listed
from pictograph.mcp._watch import LocalWatch, LogWatch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from pictograph.mcp._history import Scene
    from pictograph.mcp._scenes import Place, Residents
    from pictograph.mcp._watch import Watch
    from pictograph.models.live_log import LogRecord

EventKind = Literal[
    "passive_capture",
    "active_capture",
    "appearance",
    "line_crossing",
    "zone_entry",
    "zone_exit",
    "dwell",
    "average_dwell",
    "zone_count",
    "text_read",
    "condition",
    "answer",
]
#: What each kind of happening is asked for as.
_ASKED = {
    "appeared": "appearance",
    "image": "appearance",  # an image on its own, sent to an endpoint: whatever is in it has just appeared
    "crossing": "line_crossing",
    "entry": "zone_entry",
    "exit": "zone_exit",
    "read": "text_read",
    "condition": "condition",
    "answer": "answer",
}
#: The events a workflow's own blocks make, and the block that makes each.
_OF_A_BLOCK = {"text_read": "read", "condition": "condition", "answer": "ask"}
_AT_A_ZONE = frozenset({"zone_entry", "zone_exit", "dwell", "average_dwell", "zone_count"})
#: How often a capture is taken when nobody says.
PASSIVE_S, ACTIVE_S = 60.0, 10.0
#: A count holds this long before it is told, and ends when it has been under for as long. Longer than somebody no longer
#: seen still counts as inside (``_scenes.UNSAID_S``), so a model's slip of half a second is neither.
HOLDS_S = 2.0
#: An average is told again only once it has been this much under its limit.
EASED = 0.9
#: What an agent's pause between two answers is counted by.
_clock = time.monotonic
#: What happens this close together is one moment, with one picture.
SAME_S = 0.3
#: How many events are kept for an agent that is busy.
KEPT = 1_000
#: How much of what came before an event it is told with: so many lines, none older than this.
CONTEXT, CONTEXT_S = 5, 600.0


class MonitorEvent(BaseModel):
    """Something to be told of."""

    model_config = ConfigDict(extra="forbid")

    event: EventKind = Field(
        description="passive_capture: a picture every so many seconds. active_capture: the same while a class is in view. "
        "appearance: an object comes into view. line_crossing. zone_entry. zone_exit. dwell: an object has been in a "
        "zone for so many seconds. average_dwell: the average stay in a zone over the last 5 minutes passes so many "
        "seconds. zone_count: so many are in a zone at once. Of a workflow's own blocks: text_read, something was read; "
        "condition, a case begins; answer, a question was answered."
    )
    place: str | None = Field(
        default=None, description="The line or zone, by its name. Default: every one there is."
    )
    direction: Literal["in", "out", "both"] = Field(
        default="both", description="line_crossing: which way."
    )
    seconds: float | None = Field(
        default=None,
        gt=0,
        le=86_400,
        description="passive_capture (default 60) and active_capture (10): how often. dwell and average_dwell: how long "
        "is too long.",
    )
    count: int | None = Field(default=None, ge=1, description="zone_count: how many.")
    classes: list[str] = Field(default_factory=list, description="Only these. Default: all.")
    text: str | None = Field(
        default=None,
        description="text_read, condition, answer: only one with this in it, such as a part of a plate or No.",
    )


@dataclass(frozen=True)
class Occurrence:
    """One event, as it is told: ``title``, its type and place; ``words``, what it was."""

    t: float
    title: str
    words: str
    track: int | None = None
    about: Happening | None = None
    pictured: bool = True


class _Rule:
    """One event somebody asked for, over one line or zone at most."""

    def __init__(self, asked: MonitorEvent, zone: str | None = None, name: str = "") -> None:
        self.asked = asked
        self.zone, self.name = zone, name
        self.classes = frozenset(c.lower() for c in asked.classes)

    @property
    def title(self) -> str:
        """The event's type, with its place and its limit."""
        a = self.asked
        only = f" of {listed(a.classes)}" if a.classes else ""
        if a.event == "passive_capture":
            return f"Passive capture every {lasting(a.seconds or PASSIVE_S)}"
        if a.event == "active_capture":
            return f"Active capture of {listed(a.classes) or 'anything'}"
        if a.event == "appearance":
            return f"Appearance of {listed(a.classes) or 'anything'}"
        if a.event == "line_crossing":
            way = "" if a.direction == "both" else f", {a.direction}"
            return f"Line crossing at {self.name}{way}{only}"
        if a.event in ("zone_entry", "zone_exit"):
            return f"Zone {a.event.partition('_')[2]} at {self.name}{only}"
        if a.event == "zone_count":
            return f"{a.count} or more{only} in {self.name}"
        if a.event in _OF_A_BLOCK:
            said = {"text_read": "Text read", "condition": "Condition", "answer": "Answer"}[a.event]
            return f"{said}: {a.text}" if a.text else said
        kind = "Dwell" if a.event == "dwell" else "Average dwell"
        return f"{kind}{only} in {self.name} over {lasting(a.seconds or 0)}"

    def _wants(self, name: str) -> bool:
        return not self.classes or name.lower() in self.classes

    def seen(self, scene: Scene, residents: Residents | None) -> Iterator[Occurrence]:
        """What a frame brings."""
        del scene, residents
        return iter(())

    def heard(self, what: Happening) -> Iterator[Occurrence]:
        """What something that happened brings."""
        del what
        return iter(())


class _Sample(_Rule):
    """Passive capture: a frame every so many seconds. Active capture: only one with something chosen in view."""

    _last = float("-inf")

    def seen(self, scene: Scene, residents: Residents | None) -> Iterator[Occurrence]:
        del residents
        active = self.asked.event == "active_capture"
        if scene.t - self._last < (self.asked.seconds or (ACTIVE_S if active else PASSIVE_S)):
            return
        if active and not any(self._wants(s.name) for s in scene.seen):
            return
        self._last = scene.t
        yield Occurrence(scene.t, self.title, f"In view: {counted(s.name for s in scene.seen)}")


class _Happens(_Rule):
    """An object that comes into view, crosses a line, enters or leaves a zone."""

    def heard(self, what: Happening) -> Iterator[Occurrence]:
        if _ASKED.get(what.kind) != self.asked.event or (what.kind == "image" and not what.among):
            return
        if self.name and (what.place or "").lower() != self.name.lower():
            return
        if self.asked.direction != "both" and what.way != self.asked.direction:
            return
        # (a log says that something crossed, not what: it is told, never held back in silence)
        if self.classes and what.among and not self.classes & what.among:
            return
        if self.asked.text and letters(self.asked.text) not in letters(what.words):
            return
        yield Occurrence(what.t, self.title, what.words, what.track, what)


class _Stays(_Rule):
    """An object that has been in a zone for so long, told once a visit."""

    def __init__(self, asked: MonitorEvent, zone: str, name: str) -> None:
        super().__init__(asked, zone, name)
        self._told: set[tuple[int | None, float]] = set()

    def seen(self, scene: Scene, residents: Residents | None) -> Iterator[Occurrence]:
        if residents is None or self.zone is None:
            return
        inside = [(who, since) for who, since in residents.inside(self.zone)]
        self._told &= {(who.track, since) for who, since in inside}
        for who, since in inside:
            stayed = scene.t - since
            if stayed < (self.asked.seconds or 0) or not self._wants(who.name):
                continue
            if (who.track, since) not in self._told:
                self._told.add((who.track, since))
                what = Happening(
                    scene.t, "dwell", self.name, stay=stayed, name=who.name, track=who.track
                )
                yield Occurrence(scene.t, self.title, what.words, who.track, what)


class _Average(_Rule):
    """A zone's average stay as it passes a limit; told again once it has eased and passes it anew."""

    _over = False

    def seen(self, scene: Scene, residents: Residents | None) -> Iterator[Occurrence]:
        limit = self.asked.seconds or 0
        if residents is None or self.zone is None:
            return
        average = residents.average(self.zone, scene.t, self.classes)
        if average is None or average < limit * EASED:
            self._over = False
        elif average >= limit and not self._over:
            self._over = True
            inside = sum(1 for who, _ in residents.inside(self.zone) if self._wants(who.name))
            words = f"The average stay in {self.name} over the last 5 minutes is {lasting(average)}, {inside} inside now"
            yield Occurrence(scene.t, self.title, words)


class _Count(_Rule):
    """So many in a zone at once, as it is reached; told again once it has gone under and is reached anew."""

    _over = False
    _changing: float | None = None

    def seen(self, scene: Scene, residents: Residents | None) -> Iterator[Occurrence]:
        if residents is None or self.zone is None:
            return
        inside = [who for who, _ in residents.inside(self.zone) if self._wants(who.name)]
        reached = len(inside) >= (self.asked.count or 1)
        if reached == self._over:
            self._changing = None
            return
        self._changing = scene.t if self._changing is None else self._changing
        if scene.t - self._changing < HOLDS_S:
            return
        self._over, self._changing = reached, None
        if reached:
            words = f"{self.name} holds {counted(who.name for who in inside)}"
            yield Occurrence(scene.t, self.title, words)


def _rules(asked: Iterable[MonitorEvent], watch: Watch) -> list[_Rule]:
    """What was asked for, over the lines and zones there are. What could never happen is refused in words."""
    out: list[_Rule] = []
    lines = {k: p for k, p in watch.places.by_id.items() if p.kind == "line"}
    zones = {k: p for k, p in watch.places.by_id.items() if p.kind == "zone"}
    far = isinstance(watch, LogWatch)
    for a in asked:
        _checked(a, watch)
        if a.event in ("passive_capture", "active_capture"):
            out.append(_Rule(a) if far else _Sample(a))
        elif a.event == "appearance" or a.event in _OF_A_BLOCK:
            out.append(_Happens(a))
        elif far:  # a log names its own lines and zones, one record at a time
            out.append(_Happens(a, None, a.place or ""))
        elif a.event == "line_crossing":
            there = _counting(a, _named(a, lines, "line", watch), "line", watch)
            out += [_Happens(a, k, p.name) for k, p in there]
        else:
            kinds: dict[str, type[_Rule]] = {
                "dwell": _Stays,
                "average_dwell": _Average,
                "zone_count": _Count,
            }
            kind = kinds.get(a.event, _Happens)
            there = _counting(a, _named(a, zones, "zone", watch), "zone", watch)
            out += [kind(a, k, p.name) for k, p in there]
    return out


def _named(
    a: MonitorEvent, there: Mapping[str, Place], kind: str, watch: Watch
) -> list[tuple[str, Place]]:
    """The line or zone an event is asked for at, or every one."""
    if not there:
        raise ToldError(
            f"{watch.name} has no {kind}, so {a.event} never happens. deploy(model, name={watch.name!r}, {kind}s=[...]) "
            "draws one; look(grid=true) shows where to put it."
        )
    if a.place is None:
        return list(there.items())
    found = [(k, p) for k, p in there.items() if p.name.lower() == a.place.strip().lower()]
    if not found:
        raise ToldError(
            f"{watch.name} has no {kind} named {a.place!r}. The names there: {listed(p.name for p in there.values())}."
        )
    return found


def _counting(
    a: MonitorEvent, found: list[tuple[str, Place]], kind: str, watch: Watch
) -> list[tuple[str, Place]]:
    """Of these lines or zones, those that count what is asked for: one drawn for cars is never entered by a person."""
    wanted = {c.lower() for c in a.classes}
    those = [
        (k, p)
        for k, p in found
        if not wanted or not p.classes or wanted & {c.lower() for c in p.classes}
    ]
    if those:
        return those
    counts = "; ".join(f"{p.name} counts only {listed(sorted(p.classes))}" for _, p in found)
    raise ToldError(
        f"{counts}. deploy(model, name={watch.name!r}, {kind}s=[...]) draws the {kind} again, for {listed(a.classes)} too."
    )


def _checked(a: MonitorEvent, watch: Watch) -> None:
    if a.event in ("dwell", "average_dwell") and a.seconds is None:
        raise ToldError(f"{a.event} needs seconds: how long is too long.")
    if a.event == "zone_count" and a.count is None:
        raise ToldError("zone_count needs count: how many is too many.")
    if a.place is not None and a.event not in _AT_A_ZONE | {"line_crossing"}:
        raise ToldError(f"{a.event} is of the whole picture and takes no place.")
    if a.text is not None and a.event not in _OF_A_BLOCK:
        raise ToldError(f"{a.event} has no text. {listed(_OF_A_BLOCK)} have.")
    if a.direction != "both" and a.event != "line_crossing":
        raise ToldError(f"{a.event} has no direction. line_crossing has.")
    known = {c.lower() for c in watch.classes}
    if known and (never := [c for c in a.classes if c.lower() not in known]):
        raise ToldError(
            f"{watch.name} never finds {listed(never)}, only {listed(watch.classes, 30)}."
        )
    if a.event in _OF_A_BLOCK and not isinstance(watch, LogWatch):
        block = _OF_A_BLOCK[a.event]
        makes = {e.get("kind") for e in watch.places.names.events.values()}
        if not {k for k, asked in _ASKED.items() if asked == a.event} & makes:
            why = (
                "an Ask block is silent on this device: it works in a browser and in the cloud"
                if a.event == "answer"
                else f"no {block} block leads to it"
            )
            raise ToldError(
                f"{a.event} never happens on {watch.name}: {why}. workflow_look({watch.name!r}) shows its blocks."
            )
    if isinstance(watch, LogWatch):
        if a.event in ("dwell", "average_dwell", "zone_count"):
            raise ToldError(
                f"{watch.name} runs on another device, whose log does not say who is in a zone, so {a.event} cannot be "
                f"followed there. Run the model on this device: stream({watch.name!r}, source='camera')."
            )
        if a.direction != "both":
            raise ToldError(
                f"{watch.name} runs on another device, whose log does not say which way. Ask for both directions, or "
                f"run the model on this device: stream({watch.name!r}, source='camera')."
            )


def usual(watch: Watch) -> list[MonitorEvent]:
    """What a stream is watched for when nobody says: what happens at its lines and zones, or a picture a minute where it
    has none."""
    kinds = {p.kind for p in watch.places.by_id.values()}
    asked: list[MonitorEvent] = []
    if "line" in kinds or isinstance(watch, LogWatch):
        asked.append(MonitorEvent(event="line_crossing"))
    if "zone" in kinds or isinstance(watch, LogWatch):
        asked += [MonitorEvent(event="zone_entry"), MonitorEvent(event="zone_exit")]
    return asked or [MonitorEvent(event="passive_capture")]


class Monitor:
    """The events asked for on one stream, those that came and wait for the agent, and when it was last sent any."""

    def __init__(self, asked: Sequence[MonitorEvent], every: float) -> None:
        self.asked = list(asked)
        self.every = every
        self.rules: list[_Rule] = []
        self.watch: Watch | None = None
        self._lock = threading.Lock()
        self._waiting: deque[Occurrence] = deque(maxlen=KEPT)
        self._lost = 0
        self._sent = float("-inf")
        self._undo: list[Callable[[], None]] = []

    def on(self, watch: Watch) -> Monitor:
        """Listen to a stream: from its next frame on. What is already waiting stays."""
        rules = _rules(self.asked, watch)
        self.off()
        self.rules, self.watch = rules, watch
        self._listen(watch.on_scene, self._seen)
        self._listen(watch.on_happening, self._heard)
        if isinstance(watch, LogWatch):
            self._listen(watch.on_capture, self._captured)
        return self

    def off(self) -> None:
        for undo in self._undo:
            undo()
        self._undo = []

    def _listen(self, to: list[Callable[..., None]], listener: Callable[..., None]) -> None:
        to.append(listener)
        self._undo.append(lambda: to.remove(listener) if listener in to else None)

    @property
    def titles(self) -> list[str]:
        """What it is set to, in words."""
        return [r.title for r in self.rules]

    # ------------------------------------------------------------------------------------------ on the stream's thread

    def _seen(self, scene: Scene) -> None:
        watch = self.watch
        residents = watch.residents if isinstance(watch, LocalWatch) else None
        for rule in self.rules:
            for o in rule.seen(scene, residents):
                if watch is not None:
                    watch.album.keep(o.t, about=() if o.track is None else (o.track,))
                self._add(o)

    def _heard(self, what: Happening) -> None:
        if what.kind == "note":
            self._add(Occurrence(what.t, "The stream", what.words, about=what, pictured=False))
            return
        for rule in self.rules:
            for o in rule.heard(what):
                self._add(o)

    def _captured(self, t: float, record: LogRecord) -> None:
        """A picture another device's stream took by itself: its Passive or its Active capture."""
        taken = record.capture.trigger if record.capture is not None else None
        kind = f"{(taken or '').partition('-')[0]}_capture"
        for rule in self.rules:
            if rule.asked.event == kind:
                self._add(Occurrence(t, rule.title, "Taken by the deployment itself"))

    def _add(self, o: Occurrence) -> None:
        with self._lock:
            self._lost += len(self._waiting) == KEPT
            self._waiting.append(o)

    # -------------------------------------------------------------------------------------------------- for the agent

    def ready(self) -> bool:
        """Whether there is something to send, and it may go now."""
        with self._lock:
            return bool(self._waiting) and _clock() - self._sent >= self.every

    def take(self) -> tuple[list[Occurrence], int]:
        """What came since the last time, the oldest first, and how many more had to be let go."""
        with self._lock:
            out, lost = sorted(self._waiting, key=lambda o: o.t), self._lost
            self._waiting.clear()
            self._lost = 0
            if out:
                self._sent = _clock()
            return out, lost


def moments_of(
    came: Sequence[Occurrence], most: int
) -> tuple[list[list[Occurrence]], list[Occurrence]]:
    """Which moments are sent with their picture, each with everything that happened in it, and what is left: the newest
    of each kind of event first, then the newest of all."""
    left = [o for o in reversed(came) if o.pictured]
    first = list({o.title: o for o in reversed(left)}.values())
    chosen: list[float] = []
    for o in [*first, *left]:
        if len(chosen) < most and all(abs(o.t - t) > SAME_S for t in chosen):
            chosen.append(o.t)
    moments = [
        [o for o in came if o.pictured and min(chosen, key=lambda t: abs(o.t - t)) == at]
        for at in sorted(chosen)
    ]
    moments = [
        [o for o in moment if abs(o.t - at) <= SAME_S]
        for moment, at in zip(moments, sorted(chosen), strict=True)
    ]
    shown = [o for moment in moments for o in moment]
    return moments, [o for o in came if o not in shown]


def context_of(watch: Watch, came: Sequence[Occurrence]) -> list[Happening]:
    """What led up to these events: the last things that happened at the lines and zones; where there are none, who came
    and who left."""
    told = [o.about for o in came if o.about is not None]
    places = bool(watch.places.by_id) or isinstance(watch, LogWatch)
    kinds = AT_PLACES if places else frozenset({"appeared", "left"})
    first = min(o.t for o in came)
    since = first - CONTEXT_S
    if not watch.live and not math.isinf(watch.began[1]):
        since = max(since, watch.began[1])  # a file played again: nothing of the time before
    # (Whoever was in view as the last play ended left at the very moment this one began.)
    return [
        h
        for h in watch.history.before(first, CONTEXT, kinds, but=told)
        if h.t > since or (h.t == since and h.kind != "left")
    ]


def in_kinds(came: Iterable[Occurrence]) -> str:
    """Events counted by their type: ``Line crossing at Door 12, Zone entry at Dock 3``."""
    return ", ".join(f"{title} {n}" for title, n in Counter(o.title for o in came).most_common())


__all__ = [
    "Monitor",
    "MonitorEvent",
    "Occurrence",
    "context_of",
    "in_kinds",
    "moments_of",
    "usual",
]
