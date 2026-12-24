"""The compact feed a live run is read by: what each line says, when one is written, and what a digest keeps when the
reader has room for less than there is (ROADMAP Program E, "Event tokens")."""

from __future__ import annotations

import random

from pictograph.mcp._feed import Feed, Happening, Scene, Seen, band, cell, tokens, word


def box(x: float, y: float, w: float = 0.1, h: float = 0.1) -> tuple[float, float, float, float]:
    """A box of the frame's fractions, by its centre."""
    return (x - w / 2, y - h / 2, w, h)


def run(feed: Feed, seconds: float, *seen: Seen, start: float = 0.0, fps: float = 10.0) -> float:
    """The same objects in every frame of ``seconds``; the time just after the last."""
    n = round(seconds * fps)
    for i in range(n):
        feed.see(Scene(t=start + i / fps, index=round((start + i / fps) * fps), seen=seen))
    return start + n / fps


def lines(feed: Feed, **kw: object) -> list[str]:
    return feed.read(0, max_tokens=100_000, **kw).text.splitlines()  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------- how things are written


def test_a_cell_is_a_letter_across_and_a_number_down() -> None:
    assert [cell(0, 0), cell(0.99, 0), cell(0, 0.99), cell(0.5, 0.5)] == ["A1", "H1", "A8", "E5"]
    assert [cell(1.0, 1.0), cell(-0.2, 1.7)] == [
        "H8",
        "A8",
    ]  # a box half out of the frame is still somewhere


def test_a_confidence_is_its_tenth() -> None:
    assert [band(0.97), band(0.9), band(0.899), band(0.3), band(1.0), band(0.04)] == [
        ".9",
        ".9",
        ".8",
        ".3",
        ".9",
        ".0",
    ]


def test_a_name_is_one_word() -> None:
    assert [word("traffic light"), word("  Loading  dock "), word("")] == [
        "traffic_light",
        "Loading_dock",
        "object",
    ]


# ------------------------------------------------------------------------------------------------- what comes and goes


def test_an_object_appears_once_and_leaves_once() -> None:
    feed = Feed()
    run(feed, 1.0)
    t = run(feed, 5.0, Seen("person", 0.93, box(0.2, 0.3), track=41), start=1.0)
    run(feed, 3.0, start=t)
    assert lines(feed) == [
        "@1.0 + person#41 B3 .9",
        "@5.9 - person#41 dwell=4.9s",
        "@8.9 S empty",
    ]


def test_what_is_in_view_now_ends_every_read() -> None:
    feed = Feed()
    run(
        feed,
        2.0,
        Seen("car", 0.9, box(0.3, 0.45), track=1),
        Seen("car", 0.9, box(0.55, 0.55), track=2),
        Seen("person", 0.7, box(0.2, 0.2), track=3),
    )
    assert lines(feed)[-1] == "@1.9 S car:2[C4,E5] person:1[B2]"


def test_a_single_frame_is_not_an_appearance() -> None:
    feed = Feed()
    run(feed, 1.0)
    feed.see(Scene(t=1.0, index=10, seen=(Seen("bird", 0.6, box(0.5, 0.5), track=9),)))
    run(feed, 3.0, start=1.1)
    assert lines(feed) == ["@4.0 S empty"]


def test_an_object_missed_for_a_moment_has_not_left() -> None:
    feed = Feed()
    seen = Seen("car", 0.8, box(0.5, 0.5), track=7)
    t = run(feed, 2.0, seen)
    t = run(feed, 0.6, start=t)
    run(feed, 2.0, seen, start=t)
    assert [x[5:6] for x in lines(feed)] == ["+", "S"]


def test_where_it_left_is_said_when_it_moved() -> None:
    feed = Feed()
    for i in range(40):
        feed.see(
            Scene(t=i / 10, index=i, seen=(Seen("car", 0.8, box(0.1 + i * 0.022, 0.5), track=7),))
        )
    run(feed, 2.0, start=4.0)
    assert "@3.9 - car#7 A5->H5 dwell=3.9s" in lines(feed)


def test_the_best_confidence_so_far_is_the_one_an_appearance_says() -> None:
    feed = Feed()
    for i, c in enumerate((0.41, 0.55, 0.82, 0.6)):
        feed.see(Scene(t=i / 10, index=i, seen=(Seen("dog", c, box(0.5, 0.5), track=1),)))
    assert lines(feed)[0] == "@0.0 + dog#1 E5 .8"


# ------------------------------------------------------------------------------------- objects the model did not track


def test_objects_with_no_track_are_followed_from_frame_to_frame() -> None:
    feed = Feed()
    ids = set()
    for i in range(60):  # two cars crossing in opposite lanes
        got = feed.see(
            Scene(
                t=i / 30,
                index=i,
                seen=(
                    Seen("car", 0.9, box(0.1 + i * 0.012, 0.40)),
                    Seen("car", 0.9, box(0.9 - i * 0.012, 0.62)),
                ),
            )
        )
        ids.add(tuple(s.track for s in got.seen))
    assert ids == {(1, 2)}
    assert [x.split()[1] for x in lines(feed)[:-1]] == ["+", "+"]


def test_an_untracked_object_among_tracked_ones_waits_for_its_track() -> None:
    feed = Feed()
    run(
        feed,
        2.0,
        Seen("car", 0.9, box(0.3, 0.3), track=5),
        Seen("car", 0.4, box(0.8, 0.8)),  # the tracker has not taken it up
    )
    assert lines(feed) == ["@0.0 + car#5 C3 .9", "@1.9 S car:1[C3]"]


def test_a_single_point_is_followed_though_it_has_no_size() -> None:
    """A landmark, or a pose of which one joint is in view."""
    feed = Feed()
    for i in range(
        30
    ):  # a hand waved across half the frame in two seconds, and a still one beside its start
        waved = Seen("hand", 0.9, (0.2 + i / 60, 0.5 + 0.01 * (i % 2), 0.0, 0.0))
        still = Seen("hand", 0.9, (0.1, 0.5, 0.0, 0.0))
        feed.see(Scene(t=i / 15, index=i, seen=(waved, still)))
    assert [x for x in lines(feed) if " + " in x] == ["@0.0 + hand#1 B5 .9", "@0.0 + hand#2 A5 .9"]


def test_a_run_that_numbers_its_objects_from_its_second_frame_keeps_only_those_numbers() -> None:
    feed = Feed()  # the engine's tracker: no numbers on the first frame, its own from the next
    a, b = box(0.2, 0.2), box(0.7, 0.7)
    feed.see(Scene(t=0.0, index=0, seen=(Seen("car", 0.9, a), Seen("person", 0.9, b))))
    run(feed, 2.0, Seen("car", 0.9, a, track=0), Seen("person", 0.9, b, track=1), start=0.1)
    assert lines(feed) == [
        "@0.1 + car#0 B2 .9",
        "@0.1 + person#1 F6 .9",
        "@2.0 S car:1[B2] person:1[F6]",
    ]


def test_a_faint_object_has_to_stay_longer_to_be_believed() -> None:
    feed = Feed()
    for i in range(5):
        seen = (
            Seen("car", 0.35, box(0.2, 0.2), track=1),
            Seen("car", 0.95, box(0.8, 0.8), track=2),
        )
        feed.see(Scene(t=i / 10, index=i, seen=seen))
    run(feed, 3.0, start=0.5)
    assert [x for x in lines(feed) if "+" in x] == ["@0.0 + car#2 G7 .9"]


def test_a_whole_frame_label_has_no_cell() -> None:
    feed = Feed()
    t = run(feed, 2.0, Seen("day", 0.9, None))
    run(feed, 3.0, Seen("night", 0.7, None), start=t)
    assert lines(feed) == [
        "@0.0 + day .9",
        "@1.9 - day dwell=1.9s",
        "@2.0 + night .7",
        "@4.9 S night",
    ]


# ------------------------------------------------------------------------------------------- moves, flicker and events


def test_a_move_is_kept_and_sent_only_when_asked_for() -> None:
    feed = Feed()
    for i in range(30):
        x = 0.30 if i < 15 else 0.42
        feed.see(Scene(t=i / 10, index=i, seen=(Seen("car", 0.8, box(x, 0.45), track=17),)))
    assert not [x for x in lines(feed) if "~" in x]
    assert "@1.5 ~ car#17 C4->D4" in lines(feed, kinds=["moved"])


def test_an_object_on_the_edge_of_two_cells_does_not_move_back_and_forth() -> None:
    feed = Feed()
    rng = random.Random(3)
    for i in range(100):
        at = box(0.25 + rng.uniform(-0.008, 0.008), 0.45)
        feed.see(Scene(t=i / 10, index=i, seen=(Seen("car", 0.8, at, track=17),)))
    assert not [x for x in lines(feed, kinds=["moved"]) if "~" in x]


def test_one_object_with_two_classes_is_a_flicker_said_once() -> None:
    feed = Feed()
    for i in range(60):
        name = "truck" if 20 <= i < 40 and i % 4 < 2 else "car"
        feed.see(Scene(t=i / 10, index=i, seen=(Seen(name, 0.6, box(0.5, 0.5), track=17),)))
    said = [x for x in lines(feed) if "!" in x]
    assert said == ["@2.4 ! flicker car#17 car|truck x3/2s"]


def test_an_object_is_the_class_it_mostly_is() -> None:
    feed = Feed()
    for i in range(40):
        name = "bus" if i in (5, 6) else "car"
        feed.see(Scene(t=i / 10, index=i, seen=(Seen(name, 0.8, box(0.5, 0.5), track=3),)))
    assert lines(feed)[-1] == "@3.9 S car:1[E5]"


def test_a_workflow_event_names_its_place_and_its_object() -> None:
    feed = Feed()
    run(feed, 2.0, Seen("person", 0.9, box(0.5, 0.5), track=41))
    feed.tell(
        Happening(t=1.3, kind="entry", place="zone.door", said="enter", name="person", track=41)
    )
    feed.tell(Happening(t=1.6, kind="condition", place=None, said="car: 4 in view"))
    got = lines(feed)
    assert "@1.3 > person#41 zone.door enter" in got
    assert "@1.6 > condition car: 4 in view" in got


def test_the_places_counts_are_part_of_what_is_in_view() -> None:
    feed = Feed()
    feed.see(Scene(t=0.0, index=0, seen=(), tallies={"zone.door": "0", "line.Gate": "3in/9out"}))
    assert lines(feed) == ["@0.0 S empty zone.door:0 line.Gate:3in/9out"]


def test_a_crowd_is_counted_not_listed() -> None:
    feed = Feed()
    seen = tuple(
        Seen("person", 0.9, box(0.06 + 0.125 * (i % 8), 0.06 + 0.125 * (i // 8)), track=i)
        for i in range(24)
    ) + tuple(Seen("person", 0.9, box(0.06, 0.06), track=100 + i) for i in range(5))
    run(feed, 1.0, *seen)
    assert lines(feed)[-1] == "@0.9 S person:29[A1x6,B1,C1,D1,E1,F1,G1,H1,..]"


# ------------------------------------------------------------------------------------------------------ reading it


def test_a_read_goes_on_from_the_cursor_it_is_given() -> None:
    feed = Feed()
    t = run(feed, 2.0, Seen("car", 0.9, box(0.5, 0.5), track=1))
    first = feed.read(0, max_tokens=1000)
    assert "+ car#1" in first.text
    run(feed, 3.0, start=t)
    second = feed.read(first.cursor, max_tokens=1000)
    assert second.text.splitlines() == ["@1.9 - car#1 dwell=1.9s", "@4.9 S empty"]
    assert feed.read(second.cursor, max_tokens=1000).text.splitlines() == ["@4.9 S empty"]


def test_a_filter_of_lines_and_zones_keeps_what_happens_there_alone() -> None:
    feed = Feed()
    car = Seen("car", 0.9, box(0.5, 0.5), track=7)
    for i in range(20):
        feed.see(Scene(t=i / 10, index=i, seen=(car,)))
    feed.tell(Happening(2.0, "entry", "zone.crossing", "enter", "car", 7))
    feed.tell(Happening(2.1, "crossing", "line.Main Gate", "in", "car", 7))
    feed.note(2.2, "the source dropped")
    at = {"places": ["line.Main_Gate"]}
    got = feed.read(0, max_tokens=1000, **at).text.splitlines()
    assert [x.split(" ", 1)[1] for x in got[:-1]] == [
        "> car#7 line.Main_Gate in",
        "# the source dropped",
    ]
    first = feed.first_after(0, **at)
    assert first is not None and first.t == 2.1
    assert feed.first_after(0, classes=["bus"], **at) == feed.lines_after(0)[-1]  # the note alone


def test_a_filter_keeps_its_classes_and_kinds() -> None:
    feed = Feed()
    run(
        feed,
        2.0,
        Seen("traffic light", 0.9, box(0.5, 0.1), track=1),
        Seen("person", 0.9, box(0.5, 0.5), track=2),
    )
    run(feed, 2.0, start=2.0)
    got = feed.read(0, max_tokens=1000, classes=["Traffic Light"]).text.splitlines()
    assert [x for x in got if " S " not in x] == [
        "@0.0 + traffic_light#1 E1 .9",
        "@1.9 - traffic_light#1 dwell=1.9s",
    ]
    got = feed.read(0, max_tokens=1000, kinds=["left"]).text.splitlines()
    assert [x[5:6] for x in got] == ["-", "-", "S"]


def busy(feed: Feed, seconds: int) -> None:
    """A street: a car every 0.5 s for 3 s each, and one person, once."""
    for i in range(seconds * 10):
        t = i / 10
        seen = [
            Seen("car", 0.9, box(0.1 + (t - k / 2) * 0.25, 0.5), track=k)
            for k in range(1, seconds * 2)
            if 0 <= t - k / 2 < 3.0
        ]
        if 40 <= t < 44:
            seen.append(Seen("person", 0.9, box(0.2, 0.8), track=9001))
        feed.see(Scene(t=t, index=i, seen=tuple(seen)))
        for k in range(1, seconds * 2):
            if abs((t - k / 2) - 1.6) < 0.01:
                feed.tell(
                    Happening(
                        t=t, kind="crossing", place="line.Gate", said="out", name="car", track=k
                    )
                )


def test_a_read_never_costs_more_than_it_was_given() -> None:
    feed = Feed()
    busy(feed, 120)
    whole = feed.read(0, max_tokens=100_000)
    assert not whole.merged
    for room in (150, 300, 600, 1200):
        got = feed.read(0, max_tokens=room)
        assert got.merged
        assert tokens(got.text) <= room, got.text


def test_merging_keeps_every_count_and_the_rare_thing_whole() -> None:
    feed = Feed()
    busy(feed, 120)
    whole = feed.read(0, max_tokens=100_000).text.splitlines()
    came = sum(1 for x in whole if " + car" in x)
    crossed = sum(1 for x in whole if "line.Gate" in x and " > " in x)
    got = feed.read(0, max_tokens=700).text.splitlines()
    assert (
        "@40.0 + person#9001 B7 .9" in got
    )  # one person among hundreds of cars is not lost in a count
    spans = [x for x in got if " = " in x]
    singles = [x for x in got if " + car" in x]
    counted = sum(
        int(p.split("+")[1].split()[0])
        for x in spans
        for p in x.split(" = ")[1].split(" | ")
        if p.startswith("car +")
    )
    assert counted + len(singles) == came
    gates = sum(int(p.rsplit("x", 1)[1]) for x in spans for p in x.split(" | ") if "line.Gate" in p)
    assert gates + sum(1 for x in got if " > car" in x and " = " not in x) == crossed
    assert got[-1].startswith("@119.9 S ")


def test_a_span_says_how_many_were_in_view_at_once() -> None:
    feed = Feed()
    busy(feed, 120)
    spans = [x for x in feed.read(0, max_tokens=300).text.splitlines() if " = " in x]
    assert spans and all("max6" in x or "max5" in x or "max7" in x for x in spans[1:-1])


def test_lines_past_what_is_kept_are_said_to_be_missed() -> None:
    feed = Feed(keep=50)
    busy(feed, 60)
    got = feed.read(0, max_tokens=100_000)
    assert got.missed > 0
    assert feed.read(got.cursor, max_tokens=1000).missed == 0


def test_a_keyframe_is_written_only_after_something_changed() -> None:
    feed = Feed(keyframe_s=10)
    run(feed, 60.0, Seen("car", 0.9, box(0.5, 0.5), track=1))
    got = feed.read(0, max_tokens=1000, kinds=["state"]).text.splitlines()
    assert len(got) == 2  # one after the car came, and what is in view now


def test_a_note_is_a_line_of_its_own() -> None:
    feed = Feed()
    feed.note(3.0, "the camera dropped; opening it again")
    assert "@3.0 # the camera dropped; opening it again" in lines(feed)


def test_time_never_runs_backwards_when_a_source_starts_again() -> None:
    feed = Feed()
    run(feed, 5.0, Seen("car", 0.9, box(0.5, 0.5), track=1))
    feed.restart()
    run(feed, 2.0, Seen("car", 0.9, box(0.5, 0.5), track=1), start=9.0)
    said = [x for x in lines(feed) if "car#1" in x]
    assert said[1].startswith("@4.9 - car#1")  # the run before it ended with it
    assert said[2].startswith("@9.0 + car#1")
