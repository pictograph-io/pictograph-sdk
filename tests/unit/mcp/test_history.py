"""What has been seen on a stream (``_history``): when something counts as having happened, whose number it has, and how it
is said."""

from __future__ import annotations

import pytest

from pictograph.mcp._history import AT_PLACES, Happening, History, Scene, Seen, counted


def box(x: float, y: float, w: float = 0.1, h: float = 0.1) -> tuple[float, float, float, float]:
    """A box of the frame's fractions, by its centre."""
    return (x - w / 2, y - h / 2, w, h)


def run(
    history: History, seconds: float, *seen: Seen, start: float = 0.0, fps: float = 10.0
) -> float:
    """The same objects in every frame of ``seconds``; the time just after the last."""
    n = round(seconds * fps)
    for i in range(n):
        history.see(Scene(t=start + i / fps, index=round((start + i / fps) * fps), seen=seen))
    return start + n / fps


def told(history: History) -> list[tuple[float, str]]:
    return [(round(h.t, 1), h.words) for h in history.after(0)]


# ------------------------------------------------------------------------------------------------------- how it is said


@pytest.mark.parametrize(
    ("what", "words"),
    [
        (
            Happening(1, "crossing", "Door", way="in", name="person", track=41),
            "person #41 crossed Door, in",
        ),
        (Happening(1, "crossing", "Door"), "something crossed Door"),
        (Happening(1, "entry", "Dock", name="person", track=4), "person #4 entered Dock"),
        (Happening(1, "exit", "Dock", stay=33.6, name="person"), "person left Dock after 34 s"),
        (
            Happening(1, "dwell", "Dock", stay=30, name="truck", track=2),
            "truck #2 has been in Dock for 30 s",
        ),
        (Happening(1, "appeared", name="car", track=1), "car #1 came into view"),
        (
            Happening(1, "left", stay=125, name="car", track=1),
            "car #1 left the view after 2 min",
        ),
        (Happening(1, "crossing", "Gate", said="1 crossed"), "Gate: 1 crossed"),
        (Happening(1, "condition", said="car: 4 in view"), "car: 4 in view"),
        (Happening(1, "note", said="The video ended."), "The video ended."),
    ],
)
def test_a_happening_is_one_plain_sentence(what: Happening, words: str) -> None:
    assert what.words == words


def test_names_are_counted_the_most_first() -> None:
    assert counted(["car", "person", "car", "bus"]) == "car 2, bus 1, person 1"
    assert counted([]) == "nothing"


# ------------------------------------------------------------------------------------------------- what comes and goes


def test_an_object_appears_once_and_leaves_once() -> None:
    history = History()
    run(history, 1.0)
    t = run(history, 5.0, Seen("person", 0.93, box(0.2, 0.3), track=41), start=1.0)
    run(history, 3.0, start=t)
    assert told(history) == [
        (1.0, "person #41 came into view"),
        (5.9, "person #41 left the view after 4.9 s"),
    ]
    assert history.track_span(41) == pytest.approx((1.0, 5.9))
    assert history.in_view() == "nothing"


def test_what_is_in_view_is_counted_by_class() -> None:
    history = History()
    cars = [Seen("car", 0.9, box(0.3 * k, 0.45), track=k) for k in (1, 2)]
    run(history, 2.0, *cars, Seen("person", 0.7, box(0.2, 0.2), track=3))
    assert history.in_view() == "car 2, person 1"


def test_a_single_frame_is_not_an_appearance() -> None:
    history = History()
    run(history, 1.0)
    history.see(Scene(t=1.0, index=10, seen=(Seen("bird", 0.6, box(0.5, 0.5), track=9),)))
    run(history, 3.0, start=1.1)
    assert told(history) == []


def test_an_object_missed_for_a_moment_has_not_left() -> None:
    history = History()
    seen = Seen("car", 0.8, box(0.5, 0.5), track=7)
    t = run(history, 2.0, seen)
    t = run(history, 0.6, start=t)
    run(history, 2.0, seen, start=t)
    assert told(history) == [(0.0, "car #7 came into view")]


def test_a_faint_object_has_to_stay_longer_to_be_believed() -> None:
    history = History()
    for i in range(5):
        seen = (
            Seen("car", 0.35, box(0.2, 0.2), track=1),
            Seen("car", 0.95, box(0.8, 0.8), track=2),
        )
        history.see(Scene(t=i / 10, index=i, seen=seen))
    run(history, 3.0, start=0.5)
    assert [w for _, w in told(history) if "came" in w] == ["car #2 came into view"]


def test_a_label_of_the_whole_frame_has_no_number() -> None:
    history = History()
    t = run(history, 2.0, Seen("day", 0.9, None))
    run(history, 3.0, Seen("night", 0.7, None), start=t)
    assert sorted(told(history)) == [
        (0.0, "day came into view"),
        (1.9, "day left the view after 1.9 s"),
        (2.0, "night came into view"),
    ]


# ------------------------------------------------------------------------------------- objects the model did not track


def test_objects_with_no_track_are_followed_from_frame_to_frame() -> None:
    history = History()
    ids = set()
    for i in range(60):  # two cars crossing in opposite lanes
        lanes = (
            Seen("car", 0.9, box(0.1 + i * 0.012, 0.40)),
            Seen("car", 0.9, box(0.9 - i * 0.012, 0.62)),
        )
        got = history.see(Scene(t=i / 30, index=i, seen=lanes))
        ids.add(tuple(s.track for s in got.seen))
    assert ids == {(1, 2)}
    assert [w for _, w in told(history)] == ["car #1 came into view", "car #2 came into view"]


def test_an_untracked_object_among_tracked_ones_waits_for_its_track() -> None:
    history = History()
    run(
        history,
        2.0,
        Seen("car", 0.9, box(0.3, 0.3), track=5),
        Seen("car", 0.4, box(0.8, 0.8)),  # the tracker has not taken it up
    )
    assert told(history) == [(0.0, "car #5 came into view")]
    assert history.in_view() == "car 1"


def test_a_single_point_is_followed_though_it_has_no_size() -> None:
    """A landmark, or a pose of which one joint is in view."""
    history = History()
    for i in range(30):  # a hand waved across half the frame in two seconds, and a still one
        waved = Seen("hand", 0.9, (0.2 + i / 60, 0.5 + 0.01 * (i % 2), 0.0, 0.0))
        still = Seen("hand", 0.9, (0.1, 0.5, 0.0, 0.0))
        history.see(Scene(t=i / 15, index=i, seen=(waved, still)))
    assert [w for _, w in told(history)] == ["hand #1 came into view", "hand #2 came into view"]


def test_a_run_that_numbers_its_objects_from_its_second_frame_keeps_only_those_numbers() -> None:
    history = (
        History()
    )  # the engine's tracker: no numbers on the first frame, its own from the next
    a, b = box(0.2, 0.2), box(0.7, 0.7)
    history.see(Scene(t=0.0, index=0, seen=(Seen("car", 0.9, a), Seen("person", 0.9, b))))
    run(history, 2.0, Seen("car", 0.9, a, track=0), Seen("person", 0.9, b, track=1), start=0.1)
    assert told(history) == [(0.1, "car #0 came into view"), (0.1, "person #1 came into view")]


# ------------------------------------------------------------------------------------------ mix-ups, events and context


def test_one_object_taken_for_two_classes_is_a_mix_up_said_once() -> None:
    history = History()
    for i in range(60):
        name = "truck" if 20 <= i < 40 and i % 4 < 2 else "car"
        history.see(Scene(t=i / 10, index=i, seen=(Seen(name, 0.6, box(0.5, 0.5), track=17),)))
    mixed = [h for h in history.after(0) if h.kind == "mixed"]
    assert [h.words for h in mixed] == ["#17 was taken for car or truck by turns"]


def test_an_object_is_the_class_it_mostly_is() -> None:
    history = History()
    for i in range(40):
        name = "bus" if i in (5, 6) else "car"
        history.see(Scene(t=i / 10, index=i, seen=(Seen(name, 0.8, box(0.5, 0.5), track=3),)))
    assert history.in_view() == "car 1"


def test_an_event_is_heard_by_who_asked_for_the_object_or_for_what_the_engine_called_it() -> None:
    history = History()
    run(history, 2.0, Seen("person", 0.9, box(0.5, 0.5), track=7))
    history.tell(Happening(1.0, "crossing", "Gate", way="in", name="left_ankle", track=7))
    crossed = history.after(0)[-1]
    assert crossed.words == "person #7 crossed Gate, in"
    assert crossed.among == {"person", "left_ankle"}


def test_what_led_up_to_a_moment_is_the_last_few_of_the_kinds_asked_for() -> None:
    history = History()
    run(history, 9.0, Seen("person", 0.9, box(0.5, 0.5), track=1))
    for t in (1, 2, 3, 4, 5):
        history.tell(Happening(t, "entry", "Dock", name="person", track=1))
    history.tell(Happening(6, "crossing", "Door", way="in", name="person", track=1))
    entries = history.before(5, 3, AT_PLACES)
    assert [h.t for h in entries] == [3, 4, 5]  # none after the moment, none of who came into view
    assert [h.t for h in history.before(5, 3, AT_PLACES, but=entries[-1:])] == [2, 3, 4]


def test_what_each_line_and_zone_counts_is_the_last_word_of_the_engine() -> None:
    history = History()
    history.see(Scene(t=0.0, index=0, tallies={"Dock": "0 inside", "Gate": "3 in, 9 out"}))
    history.see(Scene(t=0.1, index=1))
    assert history.tallies == {"Dock": "0 inside", "Gate": "3 in, 9 out"}


def test_an_image_on_its_own_follows_nothing_from_the_one_before() -> None:
    history = History()
    history.still(Scene(1.0, 0, (Seen("car", 0.9, box(0.5, 0.5)), Seen("car", 0.8, box(0.2, 0.2)))))
    history.still(Scene(2.0, 0, (Seen("dog", 0.9, box(0.5, 0.5)),)))
    assert told(history) == [(1.0, "an image: car 2"), (2.0, "an image: dog 1")]
    assert history.in_view() == "dog 1"


def test_a_reader_goes_on_from_its_cursor() -> None:
    history = History()
    history.note(1.0, "one")
    cursor = history.cursor
    history.note(2.0, "two")
    assert [h.said for h in history.after(cursor)] == ["two"]
    assert history.after(history.cursor) == []


def test_time_never_runs_backwards_when_a_source_starts_again() -> None:
    history = History()
    run(history, 2.0, Seen("car", 0.9, box(0.5, 0.5), track=1))
    history.restart()
    assert [h.kind for h in history.after(0)] == ["appeared", "left"]
    history.see(Scene(t=0.5, index=0))
    assert history.now == pytest.approx(1.9)
