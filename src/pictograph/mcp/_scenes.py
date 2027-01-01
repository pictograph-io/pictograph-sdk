"""An engine's messages and a log's records as scenes and happenings.

Two sources say the same things in two shapes: the engine on this device sends PRT's own ``frame`` and ``event``
messages on its live connection, and the platform's Live log carries every other device's (a browser, an iPhone, the
cloud) as :class:`~pictograph.models.live_log.LogRecord`. Both are read here, into :mod:`pictograph.mcp._history`'s
:class:`Scene` and :class:`Happening`, with a workflow's lines and zones by the names a person gave them.
"""

from __future__ import annotations

from array import array
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pictograph._keypoint import template_node_names
from pictograph.local._names import LogNames, describe_rule_values, text_read
from pictograph.mcp._history import Happening, Scene, Seen, Shape

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from pictograph.mcp._tracks import Box
    from pictograph.models.live_log import LogRecord

#: Where no skeleton says whose a pose's joints are: these two together are a person's.
_SHOULDERS = frozenset({"left_shoulder", "right_shoulder"})
#: The triggers that only take frames (Passive capture, Active capture), or start a question an Ask block puts (the answer
#: is what happened, and is told as one): a firing is a picture, nothing that happened.
_SAMPLERS = frozenset({"passive", "active", "ask"})
#: An object outside a zone this long has left it, though no exit was said. The engine says one after half a second
#: (pictograph-prt's ``ZoneConfig.exit_grace_s``), and only when the workflow fires on exits.
UNSAID_S = 1.0
#: How long a visit that has ended still counts in its zone's average stay.
AVERAGED_S = 300.0


@dataclass(frozen=True)
class Place:
    """A workflow's line or zone: its name, and its points in fractions of the frame (none when nobody said the frame
    it was drawn on)."""

    name: str
    kind: str  # line | zone
    points: tuple[tuple[float, float], ...] = ()
    color: str | None = None
    classes: frozenset[str] = frozenset()  # what it counts; none: everything
    stay_s: float | None = None  # a zone that says when something has stayed this long

    def holds(self, x: float, y: float) -> bool:
        """Whether a point is inside this zone."""
        inside, pts = False, self.points
        for (ax, ay), (bx, by) in zip(pts, (*pts[1:], *pts[:1]), strict=True):
            if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
                inside = not inside
        return inside

    def counts(self, s: Seen) -> bool:
        """Whether an object is one this zone counts, and in it, as the engine tests it: by the centre of its box, and by
        each joint of a pose that the zone names."""
        if s.box is None:
            return False
        middle = (s.box[0] + s.box[2] / 2, s.box[1] + s.box[3] / 2)
        if (not self.classes or s.name in self.classes) and self.holds(*middle):
            return True
        if s.shape is None or s.shape.kind != "joints":
            return False
        joints = zip(s.shape.names, s.shape.paths, strict=True)
        return any(name in self.classes and self.holds(p[0], p[1]) for name, p in joints)


@dataclass(frozen=True)
class Places:
    """A workflow's lines and zones by the id the engine counts them under, and its events' names."""

    by_id: Mapping[str, Place] = field(default_factory=dict)
    names: LogNames = field(default_factory=LogNames)

    @classmethod
    def of(cls, spec: Mapping[str, Any], events: Any = None, measures: Any = None) -> Places:
        """From a bundle: its compiled spec, and its manifest's ``events`` and ``measures``."""
        names = LogNames.of(events, measures)
        found = {}
        for m in spec.get("measures") or ():
            mid, kind = str(m.get("id")), "zone" if m.get("kind") == "zone" else "line"
            path = (m.get("polyline") or {}).get("path") or ()
            if kind == "zone":
                path = ((m.get("polygon") or {}).get("paths") or [()])[0]
            drawn = m.get("frame") or {}
            w, h = drawn.get("width"), drawn.get("height")
            points = tuple((p["x"] / w, p["y"] / h) for p in path) if w and h else ()
            name = names.measures.get(mid) or str(m.get("name") or mid)
            counted = frozenset(str(c) for c in m.get("classes") or ())
            stay = float(m.get("min_dwell_s") or 0) if m.get("measure") == "dwell" else None
            found[mid] = Place(name, kind, points, m.get("color"), counted, stay)
        return cls(found, names)

    def tallies(self, measures: Mapping[str, Any] | None) -> dict[str, str]:
        """What each line has counted and how many each zone holds: ``Door``: ``12 in, 9 out``."""
        out = {}
        for mid, counts in (measures or {}).items():
            place = self.by_id.get(mid) or Place(self.names.measures.get(mid, mid), "line")
            if place.kind == "line":
                out[place.name] = f"{_int(counts.get('in'))} in, {_int(counts.get('out'))} out"
            else:
                out[place.name] = f"{_int(counts.get('total'))} inside"
        return out


def counted_since(measures: Mapping[str, Any] | None, before: Mapping[str, Any]) -> dict[str, Any]:
    """A run's counts with what its lines had counted ``before`` it began added: a run counts from 0."""
    out = dict(measures or {})
    for mid, was in before.items():
        now = out.get(mid) or {}
        out[mid] = {**now, **{w: _int(now.get(w)) + _int(was.get(w)) for w in ("in", "out")}}
    return out


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _int(v: Any) -> int:
    return int(v) if _is_number(v) else 0


@dataclass
class _Stay:
    since: float
    last: float
    who: Seen
    outside: float | None = None
    stayed: bool = False  # as long as its zone asks for


class Residents:
    """Who is in each zone, since when, and how long people stay there. The engine's message counts the entries, the stays and the exits of a frame (pictograph-prt
    ``OccupancyEvaluator``, ``DwellEvaluator``); this says who they were: whom it names as in or out (an engine from
    0.1.6: an entry is said once it has held, a few frames after somebody is first inside), else who is first inside on
    it and who has been outside longest; and who has been there longest. The count is the engine's, never a clock of
    ours: a stay of exactly two seconds ends on whichever frame its arithmetic says."""

    def __init__(self, places: Places) -> None:
        self._zones = {k: p for k, p in places.by_id.items() if p.kind == "zone" and p.points}
        self._stays: dict[str, dict[int, _Stay]] = {k: {} for k in self._zones}
        #: The visits that have ended: when, how long, and what it was.
        self._visits: dict[str, deque[tuple[float, float, str]]] = {k: deque() for k in self._zones}
        self._came: dict[str, list[Seen]] = {}
        self._seen: dict[int, Seen] = {}
        self._index = -1

    def see(self, scene: Scene) -> None:
        """One frame, taken in once."""
        if scene.index == self._index:
            return
        self._index, t = scene.index, scene.t
        self._came = {}
        self._seen = {s.track: s for s in scene.seen if s.track is not None}
        for mid, zone in self._zones.items():
            stays = self._stays[mid]
            inside = {s.track: s for s in scene.seen if s.track is not None and zone.counts(s)}
            for track, s in inside.items():
                stay = stays.get(track)
                if stay is None:
                    stays[track] = _Stay(t, t, s)
                    self._came.setdefault(mid, []).append(s)
                else:
                    stay.last, stay.who, stay.outside = t, s, None
            for track in [k for k in stays if k not in inside]:
                stay = stays[track]
                if stay.outside is None:
                    stay.outside = t
                elif t - stay.outside > UNSAID_S:
                    self._end(mid, stays.pop(track))
            visits = self._visits[mid]
            while visits and t - visits[0][0] > AVERAGED_S:
                visits.popleft()

    def _end(self, zone: str, stay: _Stay) -> tuple[Seen, float]:
        """A visit that has ended, kept for the average; who it was, and how long: as long as the engine said it had already
        lasted, at least."""
        lasted = stay.last - stay.since
        if stay.stayed:
            lasted = max(lasted, self._zones[zone].stay_s or 0)
        self._visits[zone].append((stay.last, lasted, stay.who.name))
        return stay.who, lasted

    def inside(self, zone: str) -> list[tuple[Seen, float]]:
        """Who is in a zone now, and since when. One seen outside, or not at all, for a moment is still in."""
        return [(s.who, s.since) for s in self._stays.get(zone, {}).values()]

    def average(self, zone: str, t: float, classes: Collection[str] = ()) -> float | None:
        """The average stay in a zone over the last five minutes: each visit that ended in them, and everyone inside
        now for as long as they have been. None when nobody was there."""
        ended = [
            lasted
            for _, lasted, name in self._visits.get(zone, ())
            if not classes or name.lower() in classes
        ]
        going = [
            t - since
            for who, since in self.inside(zone)
            if not classes or who.name.lower() in classes
        ]
        stays = ended + going
        return sum(stays) / len(stays) if stays else None

    def came(self, zone: str, named: Sequence[int] | None = None) -> list[Seen]:
        """Who the engine says came in on this frame (``named``: their tracks), else who is first inside on it."""
        if named is None:
            return self._came.get(zone, [])
        return [self._seen[track] for track in named if track in self._seen]

    def stayed(self, zone: str, n: int) -> list[Seen]:
        """The ``n`` who have now stayed as long as the zone asks for."""
        waiting = [s for s in self._stays.get(zone, {}).values() if not s.stayed]
        found = sorted(waiting, key=lambda s: s.since)[:n]
        for stay in found:
            stay.stayed = True
        return [s.who for s in found]

    def left(
        self, zone: str, n: int, named: Sequence[int] | None = None
    ) -> list[tuple[Seen, float]]:
        """Who have now left - those the engine names, else the ``n`` who have been outside longest - and how long each
        was inside."""
        stays = self._stays.get(zone, {})
        if named is None:
            outside = [(s.outside, track) for track, s in stays.items() if s.outside is not None]
            named = [track for _, track in sorted(outside)[:n]]
        return [self._end(zone, stays.pop(track)) for track in named if track in stays]


# ------------------------------------------------------------------------------------------------------- what is seen


def seen_of(
    annotations: Iterable[Mapping[str, Any]],
    width: float,
    height: float,
    *,
    skeletons: Mapping[str, Mapping[str, Any]] | None = None,
    apart: bool = False,
) -> tuple[Seen, ...]:
    """A frame's annotations as objects, in fractions of it. A pose's joints are one object, named by the skeleton they
    belong to (``skeletons``: its model's or dataset's, by class), unless ``apart``."""
    out: list[Seen] = []
    poses: dict[Any, list[Mapping[str, Any]]] = {}
    for a in annotations:
        if a.get("type") == "keypoint" and a.get("instance_id") is not None and not apart:
            poses.setdefault(a["instance_id"], []).append(a)
            continue
        box = _box(a, width, height)
        if box is None:
            continue
        shape = _shape(a, width, height)
        out.append(Seen(str(a.get("name") or "object"), _confidence(a), box, _track(a), shape))
    for joints in poses.values():
        xs = [j["keypoint"]["x"] / width for j in joints]
        ys = [j["keypoint"]["y"] / height for j in joints]
        around = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        best = max(_confidence(j) for j in joints)
        points = tuple(array("f", xy) for xy in zip(xs, ys, strict=True))
        names = tuple(str(j.get("name")) for j in joints)
        shape = Shape("joints", points, names)
        # one track for the whole pose; joints that each have their own (an older engine's) say nothing of it
        tracks = {_track(j) for j in joints}
        track = tracks.pop() if len(tracks) == 1 else None
        name = _pose(names, skeletons or {})
        # (a landmark is a skeleton of one joint: its track is its own, and all of it is seen)
        part = len(names) == 1 and len(template_node_names((skeletons or {}).get(name))) != 1
        out.append(Seen(name, best, around, track, shape, one_joint=part))
    return tuple(out)


def _pose(joints: Collection[str], skeletons: Mapping[str, Mapping[str, Any]]) -> str:
    """What a pose is one of: the class whose skeleton has most of its joints, the first of two that have as many."""
    have = {c: len(set(joints) & set(template_node_names(t))) for c, t in skeletons.items()}
    if have and max(have.values()):
        return max(have, key=lambda c: have[c])
    return "person" if set(joints) >= _SHOULDERS else "pose"


def _track(a: Mapping[str, Any]) -> int | None:
    """The number a tracker gave an object. Only a live stream's annotation has one, in a mapping: a model's answer and a
    dataset's drafts carry a list of words there (``["auto-annotate"]``)."""
    attributes = a.get("attributes")
    number = attributes.get("track_id") if isinstance(attributes, dict) else None
    return int(number) if number is not None and str(number).isdigit() else None


def _confidence(a: Mapping[str, Any]) -> float:
    v = a.get("confidence")
    return float(v) if isinstance(v, int | float) else 1.0


def _shape(a: Mapping[str, Any], width: float, height: float) -> Shape | None:
    """What an annotation is, where its box is not all of it."""

    def flat(path: Iterable[Mapping[str, float]]) -> array[float]:
        return array("f", [v for p in path for v in (p["x"] / width, p["y"] / height)])

    if a.get("polygon"):
        return Shape("polygon", tuple(flat(p) for p in a["polygon"].get("paths") or ()))
    if a.get("polyline"):
        return Shape("polyline", (flat(a["polyline"].get("path") or ()),))
    if a.get("keypoint"):
        name = str(a.get("name") or "object")
        return Shape("joints", (flat([a["keypoint"]]),), (name,), a.get("instance_id"))
    b = a.get("oriented_box")
    if b:
        sides = (b["cx"] / width, b["cy"] / height, b["w"] / width, b["h"] / width)
        return Shape("turned", (array("f", [*sides, b.get("angle") or 0.0]),))
    return None


def _box(a: Mapping[str, Any], width: float, height: float) -> Box | None:
    b = a.get("bounding_box")
    if b:
        return (b["x"] / width, b["y"] / height, b["w"] / width, b["h"] / height)
    points: Sequence[Mapping[str, float]] = ()
    if a.get("keypoint"):
        points = [a["keypoint"]]
    elif a.get("polyline"):
        points = a["polyline"].get("path") or ()
    elif a.get("polygon"):
        points = [p for path in a["polygon"].get("paths") or () for p in path]
    if not points:
        return None
    xs, ys = [p["x"] / width for p in points], [p["y"] / height for p in points]
    return (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))


def _tags(names: Iterable[str], confidences: Mapping[str, float] | None) -> tuple[Seen, ...]:
    return tuple(Seen(n, (confidences or {}).get(n, 1.0), None) for n in names)


# ------------------------------------------------------------------------------------------------ the engine's messages


def scene_of_message(
    m: Mapping[str, Any],
    places: Places,
    t: float | None = None,
    skeletons: Mapping[str, Mapping[str, Any]] | None = None,
) -> Scene:
    """PRT's ``frame`` message (an ``event``'s frame is one too), at ``t`` (None: the run's own time)."""
    p = m.get("pictograph") or {}
    size = (p.get("image_width") or 1, p.get("image_height") or 1)
    seen = seen_of(p.get("annotations") or (), *size, skeletons=skeletons)
    return Scene(
        t=float(m.get("pts") or 0.0) if t is None else t,
        index=int(m.get("frame") or 0),
        seen=seen + _tags(p.get("image_tags") or (), m.get("tag_confidences")),
        tallies=places.tallies(m.get("measures")),
    )


def happenings_of_message(
    m: Mapping[str, Any],
    places: Places,
    residents: Residents | None = None,
    t: float | None = None,
) -> list[Happening]:
    """PRT's ``event`` message: one happening for each object it is about, at ``t`` (None: the run's own time).
    ``residents`` has seen every frame of the run, this event's too: it says who has just come into or left a zone."""
    t = float(m.get("pts") or 0.0) if t is None else t
    trigger = str(m.get("trigger") or "")
    known = places.names.events.get(trigger) or {}
    kind = known.get("kind") or trigger.partition("-")[0] or "event"
    if kind in _SAMPLERS:
        return []  # a sampler's firing is its capture, not something that happened
    mid = places.names.own_measure.get(trigger)
    place = places.by_id.get(mid) if mid else None
    where = place.name if place else None
    counted = (m.get("measures") or {}).get(mid) or {} if mid else {}
    fired = next((int(v) for v in (m.get("values") or {}).values() if _is_number(v)), 1)
    if kind == "crossing":
        return [
            Happening(
                t, kind, where, way=c.get("direction"), name=c.get("class"), track=c.get("track_id")
            )
            for c in counted.get("crossings") or ()
        ] or [Happening(t, kind, where)]
    if kind == "entry" and place is not None:
        came = residents.came(mid or "", counted.get("entered")) if residents is not None else []
        return [Happening(t, kind, where, name=s.name, track=s.track) for s in came] or [
            Happening(t, kind, where)
        ]
    if kind == "exit" and place is not None:
        went = (
            residents.left(mid or "", fired, counted.get("exited")) if residents is not None else []
        )
        return [
            Happening(t, kind, where, stay=stay, name=s.name, track=s.track) for s, stay in went
        ] or [Happening(t, kind, where)]
    if kind == "dwell" and place is not None:
        stayed = residents.stayed(mid or "", fired) if residents is not None else []
        return [
            Happening(t, kind, where, stay=place.stay_s, name=s.name, track=s.track) for s in stayed
        ] or [Happening(t, kind, where, stay=place.stay_s)]
    if kind == "read":
        return [Happening(t, kind, where, said=text_read(m) or known.get("name") or kind)]
    text = describe_rule_values(m.get("values"), dict(places.names.measures), mid)
    return [Happening(t, kind, where, said=text or known.get("name") or kind)]


# --------------------------------------------------------------------------------------------------- the log's records


def scene_of_record(record: LogRecord, t: float) -> Scene | None:
    """A log's ``frame`` record at the stream's time ``t``; None for one whose frame size nobody said."""
    frame = record.frame
    if frame is None or not frame.width or not frame.height:
        return None
    found = [a.model_dump(mode="json") for a in record.annotations or ()]
    tags = tuple(
        Seen(x.name, x.confidence if x.confidence is not None else 1.0, None)
        for x in record.tags or ()
    )
    return Scene(
        t=t, index=frame.number or 0, seen=seen_of(found, frame.width, frame.height) + tags
    )


def happening_of_record(record: LogRecord, t: float) -> Happening | None:
    """A log's ``event`` record: its name says the kind and the place ("Crossing \u00b7 Gate"), its text what was
    counted. Who it was, and which way, the log does not say."""
    event = record.event
    if event is None or event.kind in _SAMPLERS:
        return None
    what, _, place = (event.name or "").partition(" \u00b7 ")
    kind = event.kind or "event"
    return Happening(t, kind, place or None, said=event.text or what or kind)


__all__ = [
    "Place",
    "Places",
    "Residents",
    "counted_since",
    "happening_of_record",
    "happenings_of_message",
    "scene_of_message",
    "scene_of_record",
    "seen_of",
]
