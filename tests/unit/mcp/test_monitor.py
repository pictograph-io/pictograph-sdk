"""The Agent monitor (``_monitor`` and the ``monitor`` tool): each event that may be asked for, what is refused because it
could never happen, and what an agent is sent."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from PIL.Image import Image as PILImage
from pydantic import ValidationError

from pictograph.local._names import LogNames
from pictograph.mcp import _live, _monitor
from pictograph.mcp._desk import ToldError
from pictograph.mcp._history import Happening, Scene, Seen
from pictograph.mcp._live import LiveTools
from pictograph.mcp._models import ModelTools
from pictograph.mcp._monitor import Monitor, MonitorEvent, Occurrence, moments_of, usual
from pictograph.mcp._scenes import Place, Places, Residents, happenings_of_message
from pictograph.mcp._watch import LocalWatch, LogWatch
from tests.unit.mcp.live_engine import jpeg, until
from tests.unit.mcp.platform import answer, deployed, deployment
from tests.unit.mcp.test_watch import log_frame, log_record

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pictograph.models.live_log import LogRecord

#: A line, and a zone that is the right half of the picture.
PLACES = Places(
    {
        "m0": Place("Door", "line", ((0.5, 0.0), (0.5, 1.0))),
        "m1": Place("Dock", "zone", ((0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0))),
    }
)


def watched(places: Places = PLACES, classes: tuple[str, ...] = ("person", "truck")) -> Any:
    """A run on this device whose frames and events the test tells it, each with its picture."""
    bundle = SimpleNamespace(
        manifest={},
        spec=dict,
        classes=lambda: [{"name": c, "color": "#ed3e49"} for c in classes],
        skeletons=dict,
    )
    session = SimpleNamespace(
        bundle=bundle, hub=SimpleNamespace(sessions=SimpleNamespace(end_session=lambda _s: None))
    )
    w = LocalWatch("dock", session=session, origin="x", run="workflow", source="camera")
    w.places, w._residents, w.state = places, Residents(places), "running"
    w._wall = 1_790_000_000.0
    return w


def seen(x: float, track: int = 1, name: str = "person", confidence: float = 0.9) -> Seen:
    return Seen(name, confidence, (x - 0.05, 0.4, 0.1, 0.2), track)


def play(w: Any, start: float, seconds: float, *objects: Seen, fps: float = 10.0) -> float:
    """Frames with these objects in them, each with its picture; the time just after the last."""
    n = round(seconds * fps)
    for i in range(n):
        t = round(start + i / fps, 3)
        scene = Scene(t, round(t * fps), objects)
        w._residents.see(scene)
        w._seen(scene)
        w.album.add(scene.index, jpeg(), 320, 180, t)
    return round(start + n / fps, 3)


def happened(w: Any, *what: Happening) -> None:
    for h in what:
        w.history.tell(h)
    w._told_of()


def crossing(t: float, way: str = "in", track: int = 1, name: str = "person") -> Happening:
    return Happening(t, "crossing", "Door", way=way, name=name, track=track)


def came(monitor: Monitor) -> list[tuple[float, str, str]]:
    return [(round(o.t, 1), o.title, o.words) for o in monitor.take()[0]]


def on(w: Any, **asked: Any) -> Monitor:
    return Monitor([MonitorEvent(**asked)], every=0).on(w)


# ------------------------------------------------------------------------------------------------------- each event


def test_a_passive_capture_is_a_picture_every_so_many_seconds() -> None:
    w = watched()
    monitor = on(w, event="passive_capture", seconds=2)
    play(w, 0.0, 5.0, seen(0.2))
    assert came(monitor) == [
        (t, "Passive capture every 2 s", "In view: person 1") for t in (0.0, 2.0, 4.0)
    ]


def test_an_active_capture_waits_until_its_class_is_in_view() -> None:
    w = watched()
    monitor = on(w, event="active_capture", seconds=2, classes=["Truck"])
    t = play(w, 0.0, 3.0, seen(0.2))
    assert came(monitor) == []
    play(w, t, 3.0, seen(0.2), seen(0.7, 2, "truck"))
    assert came(monitor) == [
        (at, "Active capture of Truck", "In view: person 1, truck 1") for at in (3.0, 5.0)
    ]


def test_an_appearance_is_told_once_the_object_is_believed_and_once_a_visit() -> None:
    w = watched()
    monitor = on(w, event="appearance", classes=["truck"])
    play(w, 0.0, 3.0, seen(0.2), seen(0.7, 2, "truck"))
    assert came(monitor) == [(0.0, "Appearance of truck", "truck #2 came into view")]


@pytest.mark.parametrize(
    ("direction", "times", "title"),
    [
        ("both", [1.0, 2.0], "Line crossing at Door"),
        ("in", [1.0], "Line crossing at Door, in"),
        ("out", [2.0], "Line crossing at Door, out"),
    ],
)
def test_a_line_is_watched_one_way_or_both(direction: str, times: list[float], title: str) -> None:
    w = watched()
    monitor = on(w, event="line_crossing", direction=direction)
    play(w, 0.0, 3.0, seen(0.2))
    happened(w, crossing(1.0, "in"), crossing(2.0, "out"))
    assert [(t, name) for t, name, _ in came(monitor)] == [(t, title) for t in times]


def test_a_crossing_of_another_class_is_not_told_and_one_of_a_joint_is_its_persons() -> None:
    w = watched(classes=("person", "truck", "left_ankle"))
    people = on(w, event="line_crossing", classes=["person"])
    feet = on(w, event="line_crossing", classes=["left_ankle"])
    play(w, 0.0, 1.0, seen(0.2, 1))
    happened(w, crossing(0.5, track=9, name="truck"), crossing(0.6, track=1, name="left_ankle"))
    told = [(0.6, "Line crossing at Door of {}", "person #1 crossed Door, in")]
    assert came(people) == [(t, a.format("person"), b) for t, a, b in told]
    assert came(feet) == [(t, a.format("left_ankle"), b) for t, a, b in told]


def test_a_zone_is_watched_for_who_enters_and_who_leaves() -> None:
    w = watched()
    entries, exits = on(w, event="zone_entry", place="dock"), on(w, event="zone_exit")
    play(w, 0.0, 1.0, seen(0.7))
    happened(
        w,
        Happening(0.2, "entry", "Dock", name="person", track=1),
        Happening(0.9, "exit", "Dock", stay=34.0, name="person", track=1),
        Happening(0.9, "entry", "Yard", name="person", track=1),
    )
    assert came(entries) == [(0.2, "Zone entry at Dock", "person #1 entered Dock")]
    assert came(exits) == [(0.9, "Zone exit at Dock", "person #1 left Dock after 34 s")]


def test_a_dwell_is_told_once_a_visit_as_it_passes_the_time_asked_for() -> None:
    """Whatever time the zone was drawn with: here it was drawn with none."""
    w = watched()
    monitor = on(w, event="dwell", seconds=3)
    t = play(w, 0.0, 6.0, seen(0.7), seen(0.2, 2))
    words = "person #1 has been in Dock for 3 s"
    assert came(monitor) == [(3.0, "Dwell in Dock over 3 s", words)]
    t = play(w, t, 2.0, seen(0.2))  # gone for two seconds, then back for a visit of its own
    play(w, t, 3.5, seen(0.7))
    assert [(at, said) for at, _, said in came(monitor)] == [(11.0, words)]


def test_a_dwell_of_one_class_passes_over_the_others() -> None:
    w = watched()
    monitor = on(w, event="dwell", seconds=1, classes=["truck"])
    play(w, 0.0, 2.0, seen(0.7), seen(0.8, 2, "truck"))
    assert [said for *_, said in came(monitor)] == ["truck #2 has been in Dock for 1 s"]


def test_an_average_dwell_is_told_as_it_passes_and_again_only_after_it_has_eased() -> None:
    w = watched()
    monitor = on(w, event="average_dwell", seconds=4)
    t = play(w, 0.0, 6.0, seen(0.7))
    title = "Average dwell in Dock over 4 s"
    words = "The average stay in Dock over the last 5 minutes is 4 s, 1 inside now"
    assert came(monitor) == [(4.0, title, words)]
    # four more people come: the average falls under it, and passes it anew as they stay
    crowd = [seen(0.6 + 0.05 * k, 10 + k) for k in range(4)]
    play(w, t, 5.0, seen(0.7), *crowd)
    told = came(monitor)
    assert len(told) == 1
    assert told[0][0] > t
    assert told[0][2].endswith("5 inside now")


def test_a_count_is_told_once_reached_and_held_and_not_for_a_moment() -> None:
    w = watched()
    monitor = on(w, event="zone_count", count=2)
    two = (seen(0.7), seen(0.8, 2))
    t = play(w, 0.0, 2.0, seen(0.7))
    t = play(w, t, 0.5, *two)  # half a second of a second person: a model's slip
    t = play(w, t, 3.0, seen(0.7))
    assert came(monitor) == []
    t = play(w, t, 3.0, *two)
    assert came(monitor) == [(7.5, "2 or more in Dock", "Dock holds person 2")]
    t = play(w, t, 3.5, seen(0.7))
    play(w, t, 3.0, *two)
    assert len(came(monitor)) == 1, "told again once it has been under and is reached anew"


def test_the_stream_itself_is_always_told_of() -> None:
    w = watched()
    monitor = on(w, event="dwell", seconds=60)
    w._note(1.0, "The source dropped (no route to host) and is being opened again.")
    ((t, title, words),) = came(monitor)
    assert (t, title) == (1.0, "The stream")
    assert "dropped" in words


# ---------------------------------------------------------------------------------------------------- what is refused


@pytest.mark.parametrize(
    ("asked", "why"),
    [
        ({"event": "dwell"}, r"dwell needs seconds: how long is too long\."),
        ({"event": "average_dwell"}, r"average_dwell needs seconds"),
        ({"event": "zone_count"}, r"zone_count needs count"),
        (
            {"event": "line_crossing", "place": "Gate"},
            r"no line named 'Gate'\. The names there: Door\.",
        ),
        (
            {"event": "zone_entry", "place": "Door"},
            r"no zone named 'Door'\. The names there: Dock\.",
        ),
        ({"event": "appearance", "place": "Dock"}, r"whole picture and takes no place"),
        ({"event": "zone_exit", "direction": "in"}, r"zone_exit has no direction"),
        (
            {"event": "appearance", "classes": ["person", "dog"]},
            r"dock never finds dog, only person, truck\.",
        ),
    ],
)
def test_what_could_never_happen_is_refused_in_words(asked: dict[str, Any], why: str) -> None:
    w = watched()
    with pytest.raises(ToldError, match=why):
        on(w, **asked)
    assert w.on_scene == w.on_happening == [], "nothing listens to a monitor that was refused"


def test_a_zone_drawn_for_one_class_is_never_waited_at_for_another() -> None:
    """An agent waited for a person in a zone that counts cars, twice, and was told only that nothing happened."""
    zone = Place("Dock", "zone", PLACES.by_id["m1"].points, classes=frozenset({"truck", "car"}))
    w = watched(Places({"m1": zone}))
    for event in ({"event": "dwell", "seconds": 2}, {"event": "zone_entry", "place": "Dock"}):
        with pytest.raises(
            ToldError, match=r"Dock counts only car, truck\. deploy\(.*for person too"
        ):
            on(w, **event, classes=["person"])
    assert on(w, event="zone_entry", classes=["Truck"]).titles == ["Zone entry at Dock of Truck"]
    assert on(w, event="zone_entry").titles == ["Zone entry at Dock"]


def test_a_stream_without_lines_is_told_how_to_draw_one() -> None:
    with pytest.raises(ToldError, match=r"has no line, so line_crossing never happens\. deploy\("):
        on(watched(Places()), event="line_crossing")


def test_an_event_nobody_knows_is_refused() -> None:
    with pytest.raises(ValidationError):
        MonitorEvent(event="fire")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        MonitorEvent(event="dwell", minutes=2)  # type: ignore[call-arg]


def test_a_stream_nobody_set_is_watched_at_its_lines_and_zones_or_a_picture_a_minute() -> None:
    assert [e.event for e in usual(watched())] == ["line_crossing", "zone_entry", "zone_exit"]
    assert [e.event for e in usual(watched(Places()))] == ["passive_capture"]


# --------------------------------------------------------------------------------------------------- what is sent of it


@pytest.fixture
def tools(desk: Any, monkeypatch: pytest.MonkeyPatch) -> LiveTools:
    monkeypatch.setattr(_live, "GATHER_S", 0.01)
    return LiveTools(desk, ModelTools(desk))


@pytest.fixture
def dock(desk: Any) -> Any:
    w = watched()
    desk.watches[w.name] = w
    return w


def ask(tools: LiveTools, **kw: Any) -> list[Any]:
    async def call() -> list[Any]:
        return await tools.monitor(**kw)

    return anyio.run(call)


def set_to(tools: LiveTools, *events: dict[str, Any], every: float = 0) -> None:
    """The first call, with nothing to tell yet."""
    (words,) = ask(tools, events=[MonitorEvent(**e) for e in events], every=every, wait=0)
    assert str(words).startswith("Nothing has happened. Watching for: ")


def test_an_event_comes_as_its_picture_under_its_caption_with_what_led_up_to_it(
    tools: LiveTools, dock: Any
) -> None:
    set_to(tools, {"event": "line_crossing", "direction": "in"})
    dock.history._tallies = {"Door": "12 in, 9 out", "Dock": "1 inside"}
    play(dock, 0.0, 30.0, seen(0.2), fps=2)
    happened(
        dock,
        Happening(5.0, "exit", "Dock", stay=34.0, name="person", track=3),
        crossing(12.0, "out", 2),
        crossing(20.0, "in", 1),
    )
    caption, picture, context = ask(tools)
    at = dock.when(20.0)
    assert caption == f"Line crossing at Door, in, {at}\nperson #1 crossed Door, in."
    assert isinstance(picture, PILImage)
    assert max(picture.size) <= 768
    assert context == "\n".join(
        [
            "Before that:",
            f"{dock.when(5.0)} person #3 left Dock after 34 s",
            f"{dock.when(12.0)} person #2 crossed Door, out",
            "In view now: person 1. Door: 12 in, 9 out. Dock: 1 inside.",
            "monitor('dock') waits for the next event.",
        ]
    )


def test_what_happens_while_the_agent_works_is_kept_and_only_three_have_their_picture(
    tools: LiveTools, dock: Any
) -> None:
    set_to(tools, {"event": "line_crossing"}, {"event": "zone_entry"})
    play(dock, 0.0, 30.0, seen(0.2), fps=2)
    happened(dock, *(crossing(float(t), track=t) for t in range(1, 14)))
    happened(dock, Happening(2.0, "entry", "Dock", name="truck", track=50))
    said = ask(tools)
    captions = [x.splitlines()[0] for x in said[:-1] if isinstance(x, str)]
    assert sum(isinstance(x, PILImage) for x in said) == 3
    # the newest of each kind, then the newest of all; what else happened in that moment is with it
    assert captions == [f"Line crossing at Door, {dock.when(t)}" for t in (2.0, 12.0, 13.0)]
    assert "person #2 crossed Door, in." in said[0]
    assert "truck #50 entered Dock." in said[0]
    rest = said[-1].splitlines()
    assert rest[:2] == ["Also:", "Earlier: Line crossing at Door 2"]
    assert rest[2] == f"{dock.when(4.0)} Line crossing at Door: person #4 crossed Door, in"
    assert len([x for x in rest if "Line crossing at Door: " in x]) == 8
    assert ask(tools, wait=0)[0].startswith("Nothing has happened."), "each is told once"


def test_a_wait_ends_as_soon_as_something_happens(tools: LiveTools, dock: Any) -> None:
    set_to(tools, {"event": "line_crossing"})
    play(dock, 0.0, 2.0, seen(0.2))

    async def main() -> tuple[list[Any], float]:
        begun = anyio.current_time()
        async with anyio.create_task_group() as group:

            async def later() -> None:
                await anyio.sleep(0.3)
                happened(dock, crossing(1.9))

            group.start_soon(later)
            said = await tools.monitor(wait=30)
        return said, anyio.current_time() - begun

    said, took = anyio.run(main)
    assert "person #1 crossed Door, in." in said[0]
    assert 0.25 < took < 5


def test_what_happens_soon_after_an_answer_waits_for_the_next(
    tools: LiveTools, dock: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(_monitor, "_clock", lambda: clock.now)
    set_to(tools, {"event": "line_crossing"}, every=10)
    play(dock, 0.0, 9.0, seen(0.2), fps=2)
    monitor = tools._monitors["dock"]
    happened(dock, crossing(1.0))
    assert monitor.ready(), "the first is told at once"
    ask(tools)
    happened(dock, crossing(2.0), crossing(3.0))
    clock.now += 9
    assert not monitor.ready()
    clock.now += 1
    assert monitor.ready()
    assert sum(isinstance(x, PILImage) for x in ask(tools)) == 2, "both, in one answer"


def test_nothing_happened_says_what_it_waits_for_and_what_is_there(
    tools: LiveTools, dock: Any
) -> None:
    play(dock, 0.0, 2.0, seen(0.2))
    (words,) = ask(tools, events=[MonitorEvent(event="dwell", seconds=30)], wait=0.05)
    assert words.splitlines() == [
        "Nothing has happened in the last 0.1 s. Watching for: Dwell in Dock over 30 s.",
        f"dock on camera: running, {dock.when(1.9)}.",
        "In view now: person 1.",
        "monitor('dock') goes on waiting.",
    ]


def test_a_stream_that_is_over_says_so_and_waits_no_longer(tools: LiveTools, dock: Any) -> None:
    set_to(tools, {"event": "line_crossing"})
    dock.state = "ended"
    dock._note(4.0, "The video ended after 120 frames.")
    (words,) = ask(tools, wait=60)
    assert "The stream: The video ended after 120 frames" in words
    assert words.endswith("dock is over.")
    (words,) = ask(tools, wait=60)
    assert words.endswith("dock is over, and nothing more happened.")


def test_asking_again_for_the_same_keeps_what_is_waiting_and_for_another_sets_it_anew(
    tools: LiveTools, dock: Any
) -> None:
    set_to(tools, {"event": "line_crossing"})
    play(dock, 0.0, 2.0, seen(0.2))
    happened(dock, crossing(1.0))
    said = ask(tools, events=[MonitorEvent(event="line_crossing")], wait=0)
    assert "person #1 crossed Door, in." in said[0]
    happened(dock, crossing(1.5))
    (words,) = ask(tools, events=[MonitorEvent(event="dwell", seconds=9)], wait=0)
    assert "Watching for: Dwell in Dock over 9 s." in words
    assert len(dock.on_happening) == 1, "one monitor listens to a stream"


def test_a_stream_started_over_keeps_its_events_while_it_has_their_places(
    tools: LiveTools, dock: Any
) -> None:
    set_to(tools, {"event": "line_crossing", "place": "Door"})
    moved = watched()
    tools._monitored(moved)
    happened(moved, crossing(1.0))
    assert [o.words for o in tools._monitors["dock"].take()[0]] == ["person #1 crossed Door, in"]
    tools._monitored(watched(Places()))
    assert "dock" not in tools._monitors, "its line is gone, and nothing is waited for in vain"


def test_stopping_a_stream_ends_its_monitor(tools: LiveTools, dock: Any) -> None:
    set_to(tools, {"event": "line_crossing"})
    tools.stop("dock")
    assert tools._monitors == {}
    assert dock.on_happening == dock.on_scene == []


def test_an_agent_that_never_asks_again_costs_a_bounded_amount_of_memory() -> None:
    w = watched()
    monitor = on(w, event="line_crossing")
    happened(w, *(crossing(k / 10, track=k) for k in range(_monitor.KEPT + 40)))
    kept, lost = monitor.take()
    assert (len(kept), lost) == (_monitor.KEPT, 40)
    assert kept[-1].track == _monitor.KEPT + 39, "the newest are kept"


def test_the_newest_of_each_kind_has_its_picture_and_a_moment_has_one() -> None:
    came = [Occurrence(float(t), "A" if t else "B", str(t)) for t in range(6)]
    came += [Occurrence(5.1, "A", "5 too"), Occurrence(5.2, "C", "5 as well")]
    moments, rest = moments_of(came, 3)
    assert [[o.words for o in m] for m in moments] == [["0"], ["4"], ["5", "5 too", "5 as well"]]
    assert [o.words for o in rest] == ["1", "2", "3"]
    note = Occurrence(1.0, "The stream", "x", pictured=False)
    assert moments_of([note], 3) == ([], [note])


def test_what_happens_at_once_is_one_picture_with_every_object_marked(
    tools: LiveTools, dock: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    marked: list[Any] = []
    drawn = _live._draw.drawn
    monkeypatch.setattr(
        _live._draw, "drawn", lambda *a, **kw: (marked.append(kw["pick"]), drawn(*a, **kw))[1]
    )
    set_to(tools, {"event": "line_crossing"}, {"event": "zone_entry"})
    play(dock, 0.0, 2.0, seen(0.2), seen(0.4, 2), seen(0.7, 3))
    happened(dock, crossing(1.0, track=1), crossing(1.1, "out", track=2))
    happened(dock, Happening(1.1, "entry", "Dock", name="person", track=3))
    caption, picture, _ = ask(tools)
    at = dock.when(1.0)
    assert caption.splitlines() == [
        f"Line crossing at Door, {at}",
        "person #1 crossed Door, in.",
        "person #2 crossed Door, out.",
        f"Zone entry at Dock, {at}",
        "person #3 entered Dock.",
    ]
    assert isinstance(picture, PILImage)
    assert marked == [[1, 2, 3]]


def test_a_file_is_told_only_with_what_happened_in_this_play_of_it(
    tools: LiveTools, dock: Any
) -> None:
    dock.source = "clip.mp4"
    play(dock, 0.0, 5.0, seen(0.2))
    happened(dock, crossing(2.0, track=5))
    dock._begin(None, "Now watching clip.mp4.", kind="began")
    set_to(tools, {"event": "line_crossing"})
    play(dock, 5.0, 5.0, seen(0.2))
    happened(dock, crossing(7.0, track=1), crossing(9.0, track=2))
    said = ask(tools)
    assert [x.splitlines()[0] for x in said[:-1] if isinstance(x, str)] == [
        "Line crossing at Door, 0:02",
        "Line crossing at Door, 0:04",
    ]
    assert "Before that" not in said[-1], "the crossing of the time before is no news of this one"


def test_who_was_in_view_when_a_file_is_played_again_did_not_just_leave(
    tools: LiveTools, dock: Any
) -> None:
    """A play's first frame had the time of the last one's last: whoever was in view then "left the view" in the new one."""
    dock.source, dock.places = "clip.mp4", Places()
    play(dock, 0.0, 3.0, seen(0.2))
    dock._begin(None, "Now watching clip.mp4.", kind="began")
    set_to(tools, {"event": "appearance"})
    play(dock, dock.history.now, 3.0, seen(0.2, 5))
    said = ask(tools)
    assert said[0].splitlines()[-1] == "person #5 came into view."
    assert "left the view" not in said[-1]


def test_a_video_in_which_nothing_of_it_happened_says_so(tools: LiveTools, dock: Any) -> None:
    dock.source = "clip.mp4"
    set_to(tools, {"event": "dwell", "seconds": 30})
    play(dock, 0.0, 5.0, seen(0.7))
    dock.state = "ended"
    dock._note(None, "The video ended after 50 frames.")
    (words,) = ask(tools)
    assert words.splitlines()[:3] == [
        "None of this happened: Dwell in Dock over 30 s.",
        "What happened:",
        "0:04 The stream: The video ended after 50 frames",
    ]
    assert words.endswith("dock is over.")


# ------------------------------------------------------------------------------------------------- on another device


@pytest.fixture
def lobby(there: Any, desk: Any) -> Iterator[Any]:
    """A deployment that runs in a browser: the test says what its log carries."""
    deployed(there, deployment("lobby"))
    records: list[LogRecord] = []
    ends = threading.Event()

    def logs(_name: str, *, live: bool) -> Iterator[LogRecord]:
        n = 0
        while not ends.is_set():
            while n < len(records):
                yield records[n]
                n += 1
            ends.wait(0.005)

    answer(there.deployments.logs, logs)
    yield records
    ends.set()


def test_a_run_on_another_device_is_monitored_by_its_log_with_the_pictures_it_captured(
    tools: LiveTools, lobby: list[Any], desk: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image as PILImages

    monkeypatch.setattr(
        _live, "_downloaded", lambda r: PILImages.new("RGB", (64, 36), r.capture.url)
    )
    lobby += [log_frame(1.0), log_frame(1.5)]
    assert str(tools.stream("lobby")[0]).startswith("Following lobby.")
    set_to(tools, {"event": "line_crossing"}, {"event": "passive_capture"})
    crossed = {"kind": "crossing", "name": "Crossing \u00b7 Gate", "text": "1 crossed"}
    lobby += [
        log_record("event", 2.0, event=crossed),
        log_record("capture", 2.1, capture={"url": "red", "trigger": "crossing-1"}),
        log_record("capture", 9.0, capture={"url": "blue", "trigger": "passive-1"}),
    ]
    watch = desk.watch("lobby")
    until(lambda: len(watch.captures) == 2, "both pictures")
    said = ask(tools, wait=5)
    assert [x.splitlines()[-1] for x in said[:-1] if isinstance(x, str)] == [
        "Gate: 1 crossed.",
        "Taken by the deployment itself.",
    ]
    colors = [x.getpixel((0, 0)) for x in said if isinstance(x, PILImage)]
    assert colors == [(255, 0, 0), (0, 0, 255)]


def test_an_event_without_a_capture_says_how_to_have_its_picture(
    tools: LiveTools, lobby: list[Any], desk: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_live, "CAPTURED_S", 0.05)
    lobby += [log_frame(1.0), log_frame(1.5)]
    tools.stream("lobby")
    set_to(tools, {"event": "zone_entry"})
    entered = {"kind": "entry", "name": "Entry \u00b7 Lot", "text": "1 entered"}
    lobby += [log_record("event", 2.0, event=entered)]
    said = ask(tools, wait=5)
    assert not [x for x in said if isinstance(x, PILImage)]
    assert "Lot: 1 entered." in said[0]
    assert "turn on Event capture, Passive capture or Active capture" in said[-1]


@pytest.mark.parametrize(
    ("asked", "why"),
    [
        ({"event": "dwell", "seconds": 5}, "log does not say who is in a zone"),
        ({"event": "line_crossing", "direction": "in"}, "log does not say which way"),
    ],
)
def test_what_a_log_cannot_say_is_refused(asked: dict[str, Any], why: str) -> None:
    w = LogWatch("lobby", run="log", records=lambda: iter(()))
    with pytest.raises(ToldError, match=why):
        on(w, **asked)


def test_an_image_sent_to_an_endpoint_is_an_appearance_of_what_is_in_it() -> None:
    w = LogWatch("lobby", run="log", records=lambda: iter(()))
    monitor = on(w, event="appearance", classes=["car"])
    for names in (["car", "car"], ["bus"], []):
        w.history.still(Scene(1.0, 0, tuple(Seen(n, 0.9, None) for n in names)))
    w._told_of()
    assert came(monitor) == [(1.0, "Appearance of car", "an image: car 2")]


# ------------------------------------------------------------------------------------- what a workflow's own blocks say


def _reads(**kinds: str) -> Places:
    names = LogNames(events={f"{k}-1": {"name": n, "kind": k} for k, n in kinds.items()})
    return Places({}, names)


def test_a_text_is_told_as_it_is_read_and_only_the_one_asked_for() -> None:
    w = watched(_reads(read="Text read"))
    every, one = on(w, event="text_read"), None
    happened(w, Happening(1.0, "read", said="KA 51 MH 1234"), Happening(2.0, "read", said="TN 9"))
    assert came(every) == [(1.0, "Text read", "KA 51 MH 1234"), (2.0, "Text read", "TN 9")]
    one = on(w, event="text_read", text="ka51mh")
    happened(w, Happening(3.0, "read", said="KA-51 MH 1234"), Happening(4.0, "read", said="TN 9"))
    assert came(one) == [(3.0, "Text read: ka51mh", "KA-51 MH 1234")]


def test_what_a_read_block_read_is_what_its_event_says() -> None:
    message = {
        "pts": 2.0,
        "trigger": "read-1",
        "news": [0],
        "annotations": [{"name": "plate", "attributes": {"text": "KA 51 MH 1234"}}],
    }
    said = [h.words for h in happenings_of_message(message, _reads(read="Text read"))]
    assert said in (["KA 51 MH 1234"], ["Text read"])


def test_a_condition_is_told_and_an_answer_only_where_somebody_asks() -> None:
    w = watched(_reads(condition="Condition true"))
    monitor = on(w, event="condition")
    happened(w, Happening(1.0, "condition", said="6 cars"))
    assert came(monitor) == [(1.0, "Condition", "6 cars")]
    for event, why in (("text_read", "no read block leads to it"), ("answer", "silent on this")):
        with pytest.raises(ToldError, match=why):
            on(w, event=event)


def test_a_place_or_a_text_where_there_is_none_is_refused() -> None:
    w = watched(_reads(read="Text read"))
    with pytest.raises(ToldError, match="text_read is of the whole picture and takes no place"):
        on(w, event="text_read", place="Door")
    with pytest.raises(ToldError, match="appearance has no text"):
        on(w, event="appearance", text="KA")
