"""The engine's messages and the log's records as scenes and events: real messages recorded from the engine on a Mac
(``data/*.jsonl``: a street seen from above through a workflow with a line named Gate; a pose model; a classifier)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pictograph.mcp._history import History, Scene, Seen
from pictograph.mcp._scenes import (
    Places,
    Residents,
    happening_of_record,
    happenings_of_message,
    scene_of_message,
    scene_of_record,
    seen_of,
)
from pictograph.models.live_log import LogRecord, LogTag

DATA = Path(__file__).parent / "data"
#: What a pull leaves of the workflow the street was watched with.
SPEC = {
    "measures": [
        {
            "id": "m0",
            "kind": "line",
            "name": "Gate",
            "polyline": {"path": [{"x": 0, "y": 500}, {"x": 1000, "y": 500}]},
            "frame": {"width": 1000, "height": 1000},
        }
    ]
}
EVENTS = [
    {
        "trigger": "crossing-cf12f242",
        "name": "Crossing \u00b7 Gate",
        "kind": "crossing",
        "measure": "m0",
    }
]
#: The same street, with a zone in its middle that says when a car has stayed two seconds.
CROSSING = {
    "measures": [
        SPEC["measures"][0],
        {
            "id": "m1",
            "kind": "zone",
            "name": "crossing",
            "measure": "dwell",
            "min_dwell_s": 2.0,
            "classes": ["car"],
            "polygon": {
                "paths": [
                    [
                        {"x": 250, "y": 250},
                        {"x": 750, "y": 250},
                        {"x": 750, "y": 750},
                        {"x": 250, "y": 750},
                    ]
                ]
            },
            "frame": {"width": 1000, "height": 1000},
        },
    ]
}
CROSSING_EVENTS = [
    {"trigger": "crossing-cf12f242", "name": "Crossing", "kind": "crossing", "measure": "m0"},
    {"trigger": "entry-6dd3f439", "name": "Entry", "kind": "entry", "measure": "m1"},
    {"trigger": "exit-d3a16ecc", "name": "Exit", "kind": "exit", "measure": "m1"},
    {"trigger": "dwell-0cd0fb4d", "name": "Dwell", "kind": "dwell", "measure": "m1"},
]
DOOR = {
    "measures": [
        {
            "id": "m0",
            "kind": "zone",
            "name": "door",
            "polygon": {
                "paths": [
                    [
                        {"x": 50, "y": 0},
                        {"x": 100, "y": 0},
                        {"x": 100, "y": 100},
                        {"x": 50, "y": 100},
                    ]
                ]
            },
            "frame": {"width": 100, "height": 100},
        }
    ]
}
DOOR_EVENTS = [
    {"trigger": "entry-1", "name": "Entry \u00b7 door", "kind": "entry", "measure": "m0"},
    {"trigger": "exit-1", "name": "Exit \u00b7 door", "kind": "exit", "measure": "m0"},
]


def recorded(name: str) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (DATA / f"{name}.jsonl").read_text().splitlines()]


def told(m: dict[str, Any], places: Places, residents: Residents | None = None) -> list[str]:
    """Each thing an event says: its words, as an agent reads them."""
    return [h.words for h in happenings_of_message(m, places, residents)]


# ------------------------------------------------------------------------------------------------------------ the engine


def test_a_real_crossing_says_who_crossed_which_line_and_which_way() -> None:
    places = Places.of(SPEC, EVENTS, [{"id": "m0", "name": "Gate"}])
    events = [m for m in recorded("crossing") if m["type"] == "event"]
    assert told(events[0], places) == ["car #0 crossed Gate, out"]


def test_a_real_zone_names_as_many_as_the_engine_counted_each_time() -> None:
    places = Places.of(CROSSING, CROSSING_EVENTS)
    residents = Residents(places)
    said = []
    for m in recorded("zone"):
        residents.see(scene_of_message(m, places))
        if m["type"] == "event" and not m["trigger"].startswith("crossing"):
            who = told(m, places, residents)
            assert len(who) == next(iter(m["values"].values())), m["trigger"]
            said += who
    assert "car #0 has been in crossing for 2 s" in said
    assert "car #0 left crossing after 2 s" in said  # (it had been said to be in for 2 s)
    assert all(w.startswith("car #") for w in said)


def test_a_real_run_is_told_in_words() -> None:
    places = Places.of(SPEC, EVENTS, [{"id": "m0", "name": "Gate"}])
    history = History()
    for m in recorded("crossing"):
        if m["type"] == "frame":
            history.see(scene_of_message(m, places))
        else:
            for h in happenings_of_message(m, places):
                history.tell(h)
    assert "car #0 crossed Gate, out" in [h.words for h in history.after(0)]
    assert history.tallies == {"Gate": "0 in, 2 out"}


def test_a_box_is_read_as_fractions_of_its_frame_with_the_engines_number() -> None:
    m = next(m for m in recorded("crossing") if m["type"] == "frame" and m["frame"] == 4)
    scene = scene_of_message(m, Places())
    car = next(s for s in scene.seen if s.track == 2)
    assert (car.name, scene.index, scene.t) == ("car", 4, pytest.approx(0.566667))
    assert car.box == pytest.approx((1009.41 / 1280, 213.6 / 720, 82.81 / 1280, 49.75 / 720))


def _points(*xy: float) -> list[dict[str, float]]:
    return [{"x": x, "y": y} for x, y in zip(xy[::2], xy[1::2], strict=True)]


@pytest.mark.parametrize(
    ("annotation", "kind", "paths"),
    [
        (
            {"polygon": {"paths": [_points(0, 0, 100, 0, 0, 50), _points(10, 10, 20, 10, 10, 20)]}},
            "polygon",
            [[0, 0, 0.5, 0, 0, 0.5], [0.05, 0.1, 0.1, 0.1, 0.05, 0.2]],
        ),
        ({"polyline": {"path": _points(0, 0, 200, 100)}}, "polyline", [[0, 0, 1, 1]]),
        (
            {
                "bounding_box": {"x": 60, "y": 20, "w": 80, "h": 60},
                "oriented_box": {"cx": 100, "cy": 50, "w": 80, "h": 20, "angle": 30},
            },
            "turned",
            [
                [0.5, 0.5, 0.4, 0.1, 30]
            ],  # its own sides as fractions of the width: turning keeps them
        ),
    ],
)
def test_an_objects_own_shape_is_kept_as_fractions_of_its_frame(
    annotation: dict[str, Any], kind: str, paths: list[list[float]]
) -> None:
    (one,) = seen_of([{"name": "car", "confidence": 0.8, **annotation}], 200, 100)
    assert one.shape is not None
    assert one.shape.kind == kind
    assert [list(p) for p in one.shape.paths] == [pytest.approx(p) for p in paths]
    assert one.box is not None


def test_a_plain_box_has_no_other_shape() -> None:
    (one,) = seen_of([{"name": "car", "bounding_box": {"x": 0, "y": 0, "w": 9, "h": 9}}], 100, 100)
    assert one.shape is None


def _joints(*names: str, of: int = 1) -> list[dict[str, Any]]:
    at = {"x": 5, "y": 5}
    return [{"type": "keypoint", "name": n, "instance_id": of, "keypoint": at} for n in names]


SKELETONS = {
    "person": {"nodes": [{"name": "nose"}, {"name": "left_eye"}, {"name": "wrist"}]},
    "hand": {"nodes": [{"name": "wrist"}, {"name": "thumb"}]},
}


@pytest.mark.parametrize(
    ("joints", "name"),
    [
        (("nose", "left_eye"), "person"),  # a face alone, no shoulders in view
        (("wrist", "thumb"), "hand"),
        (("wrist",), "person"),  # as many of each: the first
        (("wheel",), "pose"),
    ],
)
def test_a_pose_is_what_its_skeleton_says_it_is(joints: tuple[str, ...], name: str) -> None:
    (one,) = seen_of(_joints(*joints), 10, 10, skeletons=SKELETONS)
    assert one.name == name


def _tracked(*tracks: str | None) -> list[dict[str, Any]]:
    joints = _joints("nose", "left_eye", "wrist")
    for joint, track in zip(joints, tracks, strict=True):
        if track is not None:
            joint["attributes"] = {"track_id": track}
    return joints


@pytest.mark.parametrize(
    ("tracks", "track"),
    [
        (("7", "7", "7"), 7),  # a pose is one object to the engine: its joints share its track
        (
            ("7", "8", "9"),
            None,
        ),  # each joint its own (an older engine): it says nothing of the person
        (("7", None, "7"), None),
        ((None, None, None), None),
    ],
)
def test_a_pose_is_followed_by_the_track_its_joints_share(
    tracks: tuple[str | None, ...], track: int | None
) -> None:
    (one,) = seen_of(_tracked(*tracks), 10, 10, skeletons=SKELETONS)
    assert one.track == track


def _played(*frames: list[dict[str, Any]]) -> History:
    """The history of these frames' annotations, ten a second."""
    history = History()
    for i, frame in enumerate(frames):
        history.see(Scene(i / 10, i, seen_of(frame, 100, 100, skeletons=SKELETONS)))
    return history


def _someone(x: float, *tracks: str, of: int, shown: int = 3) -> list[dict[str, Any]]:
    joints = _joints("nose", "left_eye", "wrist", of=of)[:shown]
    for k, (joint, track) in enumerate(zip(joints, tracks, strict=False)):
        joint["keypoint"] = {"x": x + 2 * k, "y": 40 + 5 * k}
        joint["attributes"] = {"track_id": track}
    return joints


def test_one_joint_in_view_says_nothing_of_whose_track_it_has() -> None:
    # an engine that tracks each joint by itself: a third person shows a nose for a moment, and the first two go on
    def frame(i: int) -> list[dict[str, Any]]:
        both = _someone(20 + i / 5, "1", "2", "3", of=1) + _someone(70, "4", "5", "6", of=2)
        return both + (_someone(95, "9", of=3, shown=1) if 10 <= i < 14 else [])

    history = _played(*map(frame, range(30)))
    assert history.in_view() == "person 2"
    assert not [h for h in history.after(0) if h.kind == "left" and h.track == 1]


def test_one_joint_in_view_is_its_persons_where_joints_share_a_track() -> None:
    whole = [_someone(20 + i / 5, "7", "7", "7", of=1) for i in range(10)]
    leaning_out = [_someone(22 + i / 5, "7", of=1, shown=1) for i in range(30)]
    history = _played(*whole, *leaning_out)
    assert history.in_view() == "person 1"
    assert [h.track for h in history.after(0) if h.kind == "appeared"] == [7]


def test_a_real_poses_joints_are_one_person_each() -> None:
    scene = scene_of_message(recorded("pose")[0], Places())
    assert [s.name for s in scene.seen] == ["person", "person"]
    for s in scene.seen:
        assert s.box is not None
        assert 0 < s.box[2] < 0.2
        assert 0 < s.box[3] < 1
        assert s.shape is not None
        assert s.shape.kind == "joints"
        assert {"left_shoulder", "right_shoulder"} <= set(s.shape.names)
        assert len(s.shape.names) == len(s.shape.paths)


def test_a_real_classifiers_label_is_a_label_of_the_whole_frame() -> None:
    assert scene_of_message(recorded("tags")[0], Places()).seen == (Seen("street", 0.3605, None),)


def test_a_line_and_a_zone_keep_their_shape_name_and_count() -> None:
    line = Places.of(SPEC, EVENTS, None)
    assert line.by_id["m0"].points == ((0.0, 0.5), (1.0, 0.5))
    assert line.tallies({"m0": {"in": 2, "out": 11, "total": 13}}) == {"Gate": "2 in, 11 out"}
    zone = Places.of(DOOR, DOOR_EVENTS, None)
    assert zone.tallies({"m0": {"total": 3}}) == {"door": "3 inside"}
    assert (zone.by_id["m0"].holds(0.75, 0.5), zone.by_id["m0"].holds(0.25, 0.5)) == (True, False)


@pytest.mark.parametrize("sampler", ["passive-1", "active-1"])
def test_a_samplers_firing_is_not_something_that_happened(sampler: str) -> None:
    assert happenings_of_message({"type": "event", "trigger": sampler, "pts": 1}, Places()) == []


# ------------------------------------------------------------------------------------------------- who is in a zone


def _walk(
    residents: Residents, steps: list[tuple[float, float | None]], name: str = "person"
) -> None:
    """One object at an x of the frame, frame by frame (None: not seen)."""
    for t, x in steps:
        seen = () if x is None else (Seen(name, 0.9, (x - 0.05, 0.4, 0.1, 0.2), 7),)
        residents.see(Scene(t, round(t * 30), seen))


def _event(trigger: str, t: float) -> dict[str, Any]:
    return {"type": "event", "trigger": trigger, "pts": t, "frame": round(t * 30), "measures": {}}


def test_an_entry_names_who_came_in_and_an_exit_how_long_they_stayed() -> None:
    places = Places.of(DOOR, DOOR_EVENTS, None)
    residents = Residents(places)
    _walk(residents, [(0.0, 0.3), (1.0, 0.6)])
    assert told(_event("entry-1", 1.0), places, residents) == ["person #7 entered door"]
    # out at 3.0, and said to have left by the engine half a second later
    _walk(residents, [(2.0, 0.7), (3.0, 0.4), (3.2, 0.4), (3.5, 0.4)])
    assert told(_event("exit-1", 3.5), places, residents) == ["person #7 left door after 1 s"]


def test_a_visit_lasted_at_least_as_long_as_the_engine_said_it_had() -> None:
    """The engine's clock and the frames we saw differ by a few frames: nobody "has been in door for 2 s" and then leaves it
    "after 1.9 s"."""
    dwell = {"trigger": "dwell-1", "name": "Dwell", "kind": "dwell", "measure": "m0"}
    zone = {**DOOR["measures"][0], "measure": "dwell", "min_dwell_s": 2.0}
    places = Places.of({"measures": [zone]}, [*DOOR_EVENTS, dwell], None)
    residents = Residents(places)
    _walk(residents, [(0.1, 0.6), (2.0, 0.6)])
    assert told({**_event("dwell-1", 2.0), "measures": {"m0": {"completed": 1}}}, places, residents)
    _walk(residents, [(2.03, 0.4), (2.6, 0.4)])
    assert told(_event("exit-1", 2.6), places, residents) == ["person #7 left door after 2 s"]


def test_an_entry_and_an_exit_are_whoever_the_engine_names() -> None:
    """An engine from 0.1.6 says an entry once it has held, a few frames after somebody is first inside, and names them;
    so it does an exit, whoever has been outside longest."""
    places = Places.of(DOOR, DOOR_EVENTS, None)
    residents = Residents(places)

    def step(n: int, **at: float) -> None:
        box = {track: (x - 0.05, 0.4, 0.1, 0.2) for track, x in at.items()}
        seen = tuple(Seen("person", 0.9, b, int(track[1:])) for track, b in box.items())
        residents.see(Scene(n / 30, n, seen))

    def event(trigger: str, n: int, **counted: list[int]) -> dict[str, Any]:
        return {**_event(trigger, n / 30), "measures": {"m0": {"total": 1, **counted}}}

    step(0, t7=0.6, t8=0.3)
    for n in range(1, 5):
        step(n, t7=0.6, t8=0.6)
    assert told(event("entry-1", 4, entered=[8]), places, residents) == ["person #8 entered door"]
    step(30, t7=0.4, t8=0.6)
    step(45, t7=0.4, t8=0.4)
    assert told(event("exit-1", 45, exited=[8]), places, residents) == [
        "person #8 left door after 1 s"
    ]
    # named, but not where we can see them: said without a name, as ever
    assert told(event("entry-1", 45, entered=[99]), places, residents) == ["something entered door"]


def test_a_step_over_the_edge_and_back_is_neither_an_exit_nor_an_entry() -> None:
    places = Places.of(DOOR, DOOR_EVENTS, None)
    residents = Residents(places)
    _walk(residents, [(0.0, 0.6), (0.3, 0.45), (0.6, 0.6)])
    assert (residents.came("m0"), residents.left("m0", 1)) == ([], [])


def test_an_object_that_vanishes_inside_has_left() -> None:
    places = Places.of(DOOR, DOOR_EVENTS, None)
    residents = Residents(places)
    _walk(residents, [(0.0, 0.6), (2.0, 0.6), (2.1, None), (2.6, None)])
    assert [(s.track, stay) for s, stay in residents.left("m0", 1)] == [(7, 2.0)]


def test_an_exit_nobody_said_is_not_taken_for_the_next_one() -> None:
    # a workflow that fires on entries alone: who left a while ago is not still inside
    residents = Residents(Places.of(DOOR, DOOR_EVENTS, None))
    _walk(residents, [(0.0, 0.6), (1.0, None), (2.5, None)])
    assert residents.stayed("m0", 1) == []
    assert residents.left("m0", 1) == []


def test_a_frame_read_twice_counts_once() -> None:
    places = Places.of(DOOR, DOOR_EVENTS, None)
    residents = Residents(places)
    _walk(residents, [(1.0, 0.6), (1.0, 0.6)])
    assert [s.track for s in residents.came("m0")] == [7]


def test_a_zone_that_counts_people_is_not_entered_by_a_car() -> None:
    spec = json.loads(json.dumps(DOOR))
    spec["measures"][0]["classes"] = ["person"]
    residents = Residents(Places.of(spec, DOOR_EVENTS, None))
    _walk(residents, [(1.0, 0.6)], name="car")
    assert residents.came("m0") == []


def _astride(wrist: float) -> tuple[Seen, ...]:
    """Someone whose middle is outside the door, reaching in with one hand."""
    joints = _tracked("7", "7", "7")
    for joint, x in zip(joints, (10, 12, wrist), strict=True):
        joint["keypoint"] = {"x": x, "y": 50}
    return seen_of(joints, 100, 100, skeletons=SKELETONS)


@pytest.mark.parametrize(
    ("classes", "came"),
    [([], []), (["person"], []), (["wrist"], [7]), (["person", "wrist"], [7]), (["nose"], [])],
)
def test_a_zone_that_names_a_joint_is_entered_by_whoever_reaches_in(
    classes: list[str], came: list[int]
) -> None:
    spec = json.loads(json.dumps(DOOR))
    spec["measures"][0]["classes"] = classes
    residents = Residents(Places.of(spec, DOOR_EVENTS, None))
    residents.see(Scene(0.0, 0, _astride(wrist=45)))
    residents.see(Scene(1.0, 30, _astride(wrist=60)))
    assert [(s.name, s.track) for s in residents.came("m0")] == [("person", n) for n in came]


def test_an_event_nobody_can_be_found_for_is_still_said() -> None:
    places = Places.of(DOOR, DOOR_EVENTS, None)
    assert told(_event("entry-1", 1.0), places) == ["something entered door"]
    assert told(_event("exit-1", 1.0), places) == ["something left door"]


def test_a_zones_average_stay_counts_visits_that_ended_and_those_still_going() -> None:
    residents = Residents(Places.of(DOOR, DOOR_EVENTS, None))
    assert residents.average("m0", 0.0) is None  # nobody was there: no average, never zero
    _walk(residents, [(t / 2, 0.6) for t in range(21)])  # in from 0 to 10 s
    assert residents.average("m0", 10.0) == 10.0
    _walk(residents, [(10.5, None), (12.0, None)])
    assert (residents.inside("m0"), residents.average("m0", 12.0)) == ([], 10.0)
    residents.see(Scene(20.0, 600, (Seen("dog", 0.9, (0.55, 0.4, 0.1, 0.2), 8),)))
    residents.see(Scene(24.0, 720, (Seen("dog", 0.9, (0.55, 0.4, 0.1, 0.2), 8),)))
    assert residents.average("m0", 24.0) == 7.0
    assert residents.average("m0", 24.0, {"dog"}) == 4.0
    residents.see(Scene(311.0, 9330, ()))  # five minutes on, the first visit counts no more
    assert residents.average("m0", 311.0, {"person"}) is None


# ------------------------------------------------------------------------------------------------------------- the log


def test_a_logs_frame_and_event_read_the_same_way() -> None:
    frame = LogRecord.model_validate(
        {
            "id": "1",
            "kind": "frame",
            "session": "s",
            "time": "2026-12-22T21:31:30Z",
            "frame": {"number": 9, "width": 100, "height": 100},
            "annotations": [
                {
                    "id": "a",
                    "name": "car",
                    "type": "bbox",
                    "bounding_box": {"x": 10, "y": 20, "w": 30, "h": 40},
                    "confidence": 0.9,
                    "attributes": {"track_id": "4"},
                }
            ],
        }
    )
    scene = scene_of_record(frame, 12.0)
    assert scene is not None
    assert (scene.t, scene.index, scene.seen) == (
        12.0,
        9,
        (Seen("car", 0.9, (0.1, 0.2, 0.3, 0.4), 4),),
    )
    tagged = frame.model_copy(
        update={"annotations": [], "tags": [LogTag(name="day", confidence=0.7)]}
    )
    scene = scene_of_record(tagged, 13.0)
    assert scene is not None
    assert scene.seen == (Seen("day", 0.7, None),)
    event = LogRecord.model_validate(
        {
            "id": "2",
            "kind": "event",
            "session": "s",
            "time": "2026-12-22T21:31:30Z",
            "event": {"kind": "entry", "name": "Entry \u00b7 Lot", "text": "1 entered"},
        }
    )
    happened = happening_of_record(event, 12.5)
    assert happened is not None
    assert (happened.place, happened.said) == ("Lot", "1 entered")
