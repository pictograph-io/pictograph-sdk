"""A run on this device, watched: its reader against a live connection scripted by each test."""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any

import pytest

from pictograph.mcp._feed import Feed, Scene, Seen
from pictograph.mcp._watch import LocalWatch, LogWatch
from pictograph.models.live_log import LogRecord
from tests.unit.mcp.live_engine import LiveEngine, frame, jpeg, live_engine, session_of, until

if TYPE_CHECKING:
    from collections.abc import Iterator

DOOR: dict[str, Any] = {
    "measures": [
        {
            "id": "m0",
            "kind": "zone",
            "name": "door",
            "polygon": {
                "paths": [
                    [{"x": 5, "y": 0}, {"x": 10, "y": 0}, {"x": 10, "y": 10}, {"x": 5, "y": 10}]
                ]
            },
            "frame": {"width": 10, "height": 10},
        }
    ]
}
EVENTS = [
    {"trigger": "entry-1", "name": "Entry \u00b7 door", "kind": "entry", "measure": "m0"},
    {"trigger": "exit-1", "name": "Exit \u00b7 door", "kind": "exit", "measure": "m0"},
]


@pytest.fixture
def engine() -> Iterator[LiveEngine]:
    with live_engine() as e:
        yield e


@pytest.fixture
def watch(engine: LiveEngine) -> Iterator[LocalWatch]:
    session = session_of(engine, spec=DOOR, events=EVENTS)
    w = LocalWatch(
        "cam1", session=session, origin="http://127.0.0.1:9", run="street", source="camera"
    )
    w.start()
    until(lambda: engine.connections, "a connection")
    yield w
    w.close()


def _lines(w: LocalWatch) -> list[str]:
    return [x.text for x in w.feed.lines_after(0)]


def _said(w: LocalWatch, words: str) -> str:
    return str(until(lambda: next((x for x in _lines(w) if words in x), None), words))


# ------------------------------------------------------------------------------------------------------- its connection


def test_it_connects_as_the_hubs_own_page_and_starts_the_source(
    engine: LiveEngine, watch: LocalWatch
) -> None:
    until(lambda: engine.told, "a source")
    assert engine.told == [{"type": "source", "source": "camera"}]
    assert engine.origin == "http://127.0.0.1:9"


def test_an_engine_with_stills_is_asked_for_them() -> None:
    with live_engine(stills=True) as engine:
        w = LocalWatch("cam1", session=session_of(engine), origin="x", run="s", source="camera")
        w.start()
        until(lambda: len(engine.told) == 2, "both messages")
        assert engine.told[0] == {"type": "stills", "rate": 4, "max_side": 1920}
        engine.say({"type": "state", "state": {"pictures": "h264"}})
        engine.run("opening", source="camera")
        until(lambda: w.state == "opening", "the run")
        assert len(engine.told) == 2  # the page's video is its own business now
        w.close()


@pytest.mark.parametrize(
    ("can", "source", "whole"),
    [
        (True, "/videos/yard.mp4", True),
        (True, "camera", False),  # a camera's newest frame is the one that matters
        (True, "rtsp://10.0.0.4/live", False),
        (False, "/videos/yard.mp4", False),  # an engine that would not know the word
    ],
)
def test_a_files_every_frame_is_asked_for_where_the_engine_can(
    can: bool, source: str, whole: bool
) -> None:
    with live_engine(**({"every_frame": True} if can else {})) as engine:
        w = LocalWatch("cam1", session=session_of(engine), origin="x", run="s", source=source)
        w.start()
        until(lambda: engine.told, "a source")
        more = {"every_frame": True} if whole else {}
        assert engine.told == [{"type": "source", "source": source, **more}]
        w.close()


def test_a_pose_is_named_by_the_models_own_skeleton(engine: LiveEngine) -> None:
    session = session_of(engine)
    session.bundle.skeletons = lambda: {"hand": {"nodes": [{"name": "thumb"}], "edges": []}}
    w = LocalWatch("cam1", session=session, origin="x", run="s", source="camera")
    w.start()
    until(lambda: engine.told, "a source")
    engine.run("opening", source="camera")
    engine.run("running")
    thumb = {"type": "keypoint", "name": "thumb", "instance_id": 1, "keypoint": {"x": 5, "y": 5}}
    for i in range(5):
        shown = {"image_width": 10, "image_height": 10, "annotations": [{**thumb}]}
        engine.say({"type": "frame", "frame": i, "pts": i / 10, "pictograph": shown})
    until(lambda: any("hand#" in x for x in _lines(w)), "the hand")
    w.close()


def test_an_engine_without_them_is_asked_for_pictures_again_when_a_page_wants_video(
    engine: LiveEngine, watch: LocalWatch
) -> None:
    until(lambda: engine.told, "a source")
    engine.say({"type": "state", "state": {"pictures": "h264"}})
    until(lambda: {"type": "pictures", "as": "jpeg"} in engine.told, "pictures")


def test_a_dropped_connection_is_made_again_and_the_source_is_not_started_twice(
    engine: LiveEngine, watch: LocalWatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pictograph.mcp._watch.RETRY_S", 0.01)
    until(lambda: engine.told, "a source")
    engine.cut()
    until(lambda: engine.connections == 2, "a second connection")
    engine.run("running")
    engine.frame(0, ("car", 1, 0.2, 0.5))
    until(lambda: watch.state == "running", "a frame")
    assert [m["type"] for m in engine.told] == ["source"]


def test_an_engine_that_died_ends_the_watch_with_its_words() -> None:
    with live_engine() as engine:
        session = session_of(engine)
        w = LocalWatch("cam1", session=session, origin="x", run="s", source="camera")
        w.start()
        until(lambda: engine.connections, "a connection")
        session.alive, session.error = False, "the engine stopped (exit 134)"
        engine.cut()
        until(lambda: w.over, "its end")
        assert (w.state, w.error) == ("failed", "the engine stopped (exit 134)")
        assert w.wait_ready(0)


# ------------------------------------------------------------------------------------------------------------ what it says


def test_frames_events_and_pictures_become_lines_with_a_picture_each(
    engine: LiveEngine, watch: LocalWatch
) -> None:
    engine.run("opening", source="camera")
    engine.run("running")
    for i in range(5):
        engine.frame(i, ("person", 3, 0.2, 0.5))
        engine.picture(i)
    for i in range(5, 9):
        engine.frame(i, ("person", 3, 0.7, 0.5))
        if i == 5:
            engine.say({**frame(i, ("person", 3, 0.7, 0.5)), "type": "event", "trigger": "entry-1"})
        engine.picture(i, jpeg("#ffffff"))
    assert _said(watch, "zone.door") == "@0.5 > person#3 zone.door enter"
    assert _said(watch, "+ person") == "@0.0 + person#3 B5 .9"
    until(lambda: len(watch.album) == 9, "nine pictures")
    entered = watch.album.at(0.5)
    assert entered is not None
    assert (entered.index, entered.scene and entered.scene.seen[0].track) == (5, 3)


def test_an_event_whose_frame_was_let_go_still_names_who(
    engine: LiveEngine, watch: LocalWatch
) -> None:
    engine.run("running")
    engine.frame(0, ("person", 3, 0.2, 0.5))
    engine.say({**frame(5, ("person", 3, 0.7, 0.5)), "type": "event", "trigger": "entry-1"})
    assert _said(watch, "zone.door") == "@0.5 > person#3 zone.door enter"


def test_an_exit_says_how_long_they_stayed(engine: LiveEngine, watch: LocalWatch) -> None:
    engine.run("running")
    engine.frame(0, ("person", 3, 0.7, 0.5))
    engine.frame(20, ("person", 3, 0.7, 0.5))
    engine.frame(21, ("person", 3, 0.2, 0.5))
    engine.frame(26, ("person", 3, 0.2, 0.5))
    engine.say({**frame(26, ("person", 3, 0.2, 0.5)), "type": "event", "trigger": "exit-1"})
    assert _said(watch, "zone.door") == "@2.6 > person#3 zone.door exit dwell=2.0s"


def test_video_is_not_taken_for_a_picture(engine: LiveEngine, watch: LocalWatch) -> None:
    engine.picture(0, b"h264", video=3)
    engine.picture(1)
    until(lambda: len(watch.album), "a picture")
    assert [p.index for p in watch.album._pictures] == [1]


CLOSED = "the stream at 127.0.0.1:8654 closed its connection"
NOT_FOUND = "the stream at 127.0.0.1:8654 answered DESCRIBE with 404 Not Found"
#: What an engine says as a camera it opens again drops, and as it is still gone (recorded: 0.1.3, 2026-12-22).
DROP: list[dict[str, Any]] = [
    {"type": "run", "state": "ended", "run": "r1", "summary": {"error": CLOSED, "frames": 65}},
    {"type": "run", "state": "waiting", "attempt": 1, "retry_in_s": 1, "error": CLOSED},
    {"type": "run", "state": "opening", "run": "r2"},
    {"type": "run", "state": "failed", "run": "r2", "error": NOT_FOUND},
    {"type": "run", "state": "waiting", "attempt": 2, "retry_in_s": 2, "error": NOT_FOUND},
]


def test_a_camera_that_drops_is_waited_for_and_goes_on_when_it_is_back(
    engine: LiveEngine, watch: LocalWatch
) -> None:
    """Its next run counts its own time from 0 and its objects from 1: the clock and the feed carry on."""
    base = 1_800_000_000

    def seen(i: int, at: float) -> dict[str, Any]:
        return {**frame(i, ("car", 1, 0.2, 0.5)), "capture_ns": int((base + at) * 1e9)}

    engine.run("opening", source="camera")
    engine.say(*(seen(i, i / 10) for i in range(11)))
    engine.say(*DROP)
    until(lambda: watch.state == "waiting", "waiting")
    assert not watch.over
    assert _lines(watch)[-1] == f"@1.0 # the source dropped ({CLOSED}); opening it again"
    engine.run("opening", run="r3")
    engine.run("running", run="r3")
    engine.say(*(seen(i, 16 + i / 10) for i in range(11)))
    until(lambda: watch.feed.now >= 17, "its frames")
    assert watch.state == "running"
    assert [x for x in _lines(watch) if " S " not in x] == [
        "@0.0 + car#1 B5 .9",
        f"@1.0 # the source dropped ({CLOSED}); opening it again",
        "@1.0 - car#1 dwell=1.0s",
        "@16.0 # the source is back after 15 s",
        "@16.0 + car#1 B5 .9",
    ]


def test_a_line_goes_on_counting_after_a_drop_and_afresh_on_another_source(
    engine: LiveEngine,
) -> None:
    gate = {"id": "m1", "kind": "line", "name": "gate"}
    session = session_of(engine, spec={"measures": [gate, *DOOR["measures"]]})
    w = LocalWatch("cam1", session=session, origin="x", run="s", source="camera")

    def frames(run: str, came: int, went: int, inside: int) -> str:
        engine.run("opening", run=run)
        counts = {"m1": {"in": came, "out": went}, "m0": {"total": inside}}
        engine.say({**frame(0, ("car", 1, 0.2, 0.5)), "measures": counts})
        until(lambda: w.state == "running", "running")
        return w.feed.read(0).text.splitlines()[-1].split(" S empty ")[-1]

    w.start()
    try:
        until(lambda: engine.connections, "a connection")
        assert frames("r1", 2, 11, 3) == "line.gate:2in/11out zone.door:3"
        for run in ("r1", "r3"):  # it drops twice
            engine.say({"type": "run", "state": "ended", "run": run, "summary": {"error": CLOSED}})
            engine.say({"type": "run", "state": "waiting", "error": CLOSED})
            until(lambda: w.state == "waiting", "waiting")
            said = frames("r3" if run == "r1" else "r4", 1, 0, 1)
        assert said == "line.gate:4in/11out zone.door:1"
        w.switch("b.mp4")
        assert frames("r5", 0, 1, 0) == "line.gate:0in/1out zone.door:0"
    finally:
        w.close()


def test_a_camera_that_was_never_there_is_a_failure_and_stays_one(
    engine: LiveEngine, watch: LocalWatch
) -> None:
    engine.run("opening")
    engine.run("failed", error=NOT_FOUND)
    engine.say({"type": "run", "state": "waiting", "attempt": 1, "error": NOT_FOUND})
    engine.run("opening", run="r2")
    engine.run("failed", run="r2", error=NOT_FOUND)
    until(lambda: watch.over, "its end")
    time.sleep(0.05)
    assert (watch.state, watch.error) == ("failed", NOT_FOUND)
    assert len([x for x in _lines(watch) if "failed" in x]) == 1


def test_a_file_that_breaks_midway_failed(engine: LiveEngine, watch: LocalWatch) -> None:
    """Nothing opens a file again: its error is its end."""
    watch.switch("a.mp4")
    engine.run("opening", source="a.mp4")
    engine.frame(0, ("car", 1, 0.2, 0.5))
    engine.run("ended", summary={"frames": 1, "error": "a.mp4 cannot be read"})
    until(lambda: watch.over, "its end")
    assert (watch.state, watch.error) == ("failed", "a.mp4 cannot be read")


def test_a_failed_run_says_why_and_wakes_who_waits(engine: LiveEngine, watch: LocalWatch) -> None:
    engine.run("opening", source="camera")
    engine.run("failed", error="Camera access is off for Terminal")
    assert watch.wait_ready(5)
    assert (watch.state, watch.error) == ("failed", "Camera access is off for Terminal")
    assert _said(watch, "failed") == "@0.0 # failed: Camera access is off for Terminal"


def test_a_file_that_ends_says_so(engine: LiveEngine, watch: LocalWatch) -> None:
    watch.switch("a.mp4")
    engine.run("opening", source="a.mp4")
    engine.frame(0, ("car", 1, 0.2, 0.5))
    engine.run("ended", summary={"frames": 379})
    until(lambda: watch.over, "its end")
    assert _said(watch, "ended") == "@0.0 # the source ended after 379 frames"


def test_a_camera_somebody_stopped_in_the_live_view_says_so(
    engine: LiveEngine, watch: LocalWatch
) -> None:
    """A camera has no end of its own."""
    engine.run("opening", source="camera")
    engine.frame(0, ("car", 1, 0.2, 0.5))
    engine.run("ended", summary={"frames": 112})
    until(lambda: watch.over, "its end")
    assert _said(watch, "stopped") == "@0.0 # stopped in the live view after 112 frames"


def test_a_file_that_played_faster_than_it_was_read_says_so(
    engine: LiveEngine, watch: LocalWatch
) -> None:
    """Whoever counts in it knows what the count is of."""
    watch.switch("a.mp4")
    engine.run("opening", source="a.mp4")
    engine.frame(0, ("car", 1, 0.2, 0.5))
    engine.say({"type": "run_stats", "run": "r1", "frames": 90, "dropped": 113})
    engine.run("ended", summary={"frames": 100})
    until(lambda: watch.over, "its end")
    assert _said(watch, "ended") == (
        "@0.0 # the source ended after 100 frames; 113 more went by while this device was busy"
    )


def test_a_file_watched_whole_misses_only_what_its_rate_skips() -> None:
    """Its engine answers every frame it is asked for: the device being busy is never why one is missing."""
    with live_engine(every_frame=True) as engine:
        w = LocalWatch("cam1", session=session_of(engine), origin="x", run="s", source="a.mp4")
        w.start()
        until(lambda: engine.told, "a source")
        engine.run("opening", source="a.mp4")
        engine.frame(0, ("car", 1, 0.2, 0.5))
        engine.say({"type": "run_stats", "run": "r1", "frames": 100, "dropped": 200})
        engine.run("ended", summary={"frames": 100})
        until(lambda: w.over, "its end")
        assert _said(w, "ended") == (
            "@0.0 # the source ended after 100 frames; 200 more were skipped by its rate"
        )
        w.close()


def test_a_source_opened_again_goes_on_at_the_clocks_time(
    engine: LiveEngine, watch: LocalWatch
) -> None:
    """Its own time begins again at 0; without the clock, every frame after would stand at the old one."""
    base = 1_800_000_000
    car = ("car", 1, 0.2, 0.5)
    engine.run("opening", source="rtsp://x")
    engine.say({**frame(50, car), "capture_ns": (base + 5) * 10**9})
    engine.run("waiting", attempt=1, error="connection refused")
    engine.say({**frame(0, car), "capture_ns": (base + 65) * 10**9})
    engine.say({**frame(10, car), "capture_ns": (base + 66) * 10**9})
    until(lambda: watch.feed.now == 66.0, "the feed's time")
    assert watch.wall(66.0) == base + 66


def test_another_source_goes_on_in_the_same_feed(engine: LiveEngine, watch: LocalWatch) -> None:
    engine.run("opening", source="a.mp4")
    for i in range(10):
        engine.frame(i, ("car", 1, 0.2, 0.5))
    until(lambda: watch.feed.now >= 0.9, "ten frames")
    watch.switch("b.mp4")
    until(lambda: {"type": "source", "source": "b.mp4"} in engine.told, "the switch")
    engine.run("ended", summary={"frames": 10})  # the first run's end, after the switch
    engine.run("opening", run="r2", source="b.mp4")
    for i in range(10):
        engine.frame(i, ("car", 1, 0.8, 0.5))
        engine.picture(i)
    assert watch.wait_ready(5)
    until(lambda: watch.feed.now >= 1.7, "ten more")
    text = watch.feed.read(0, max_tokens=2000).text
    assert "# now watching b.mp4" in text
    assert "- car#1 dwell=0.9s" in text
    assert text.splitlines()[-1].endswith("car:1[G5]")
    assert not watch.over


def test_the_old_sources_last_frames_are_no_answer_from_the_new_one(
    engine: LiveEngine, watch: LocalWatch
) -> None:
    engine.run("opening", source="camera")
    for i in range(5):
        engine.frame(i, ("car", 1, 0.2, 0.5))
    until(lambda: watch.feed.now >= 0.4, "the old source")
    watch.switch("b.mp4")
    engine.frame(5, ("car", 1, 0.2, 0.5))  # already on its way
    assert not watch.wait_ready(0.1)
    engine.run("ended", summary={"frames": 6})
    engine.run("opening", run="r2", source="b.mp4")
    assert not watch.wait_ready(0.1)
    engine.frame(0, ("dog", 1, 0.8, 0.5))
    assert watch.wait_ready(5)
    for i in range(1, 10):
        engine.frame(i, ("dog", 1, 0.8, 0.5))
    since, began = watch.began
    assert began >= 0.4
    until(lambda: watch.feed.now >= began + 0.8, "its frames")
    assert [x.text.split()[1:3] for x in watch.feed.lines_after(since)] == [["+", "dog#1"]]


def test_an_engine_that_does_not_reach_a_source_is_started_again_for_it(
    engine: LiveEngine,
) -> None:
    """Linux + CUDA: a container is given the one folder or camera its source needs."""
    session = session_of(engine)
    session.reaches = lambda source: source == "camera"
    session.relaunch = lambda *, reach: (engine.told.append({"reach": reach}), engine.cut())
    w = LocalWatch("cam1", session=session, origin="x", run="s", source="camera")
    w.start()
    try:
        until(lambda: engine.told, "its first source")
        w.switch("/videos/b.mp4")
        until(lambda: len(engine.told) == 3, "the new engine's source")
        assert engine.told[1:] == [
            {"reach": "/videos/b.mp4"},
            {"type": "source", "source": "/videos/b.mp4"},
        ]
    finally:
        w.close()


def test_a_word_from_a_run_before_this_one_does_not_end_it(
    engine: LiveEngine, watch: LocalWatch
) -> None:
    engine.run("opening", run="r2", source="b.mp4")
    engine.run("ended", run="r1", summary={"frames": 3})
    engine.frame(0, ("car", 1, 0.2, 0.5))
    until(lambda: watch.state == "running", "running")
    assert not watch.over


def test_closing_it_ends_its_session(engine: LiveEngine) -> None:
    session = session_of(engine)
    w = LocalWatch("cam1", session=session, origin="x", run="s", source="camera")
    w.start()
    until(lambda: engine.connections, "a connection")
    w.close()
    assert session.ended == [session]
    assert w.state == "stopped"


# ------------------------------------------------------------------------------------------------------------- a log


def log_record(kind: str, at: float, session: str = "s1", **more: Any) -> LogRecord:
    return LogRecord.model_validate(
        {
            "id": f"{kind}-{at}",
            "kind": kind,
            "session": session,
            "time": f"2026-12-22T21:00:{at:09.6f}Z",
            "source": {"device": "ios"},
            **more,
        }
    )


def log_frame(at: float, session: str = "s1", x: float = 10) -> LogRecord:
    car = {
        "id": "a",
        "name": "car",
        "type": "bbox",
        "bounding_box": {"x": x, "y": 40, "w": 10, "h": 10},
        "confidence": 0.9,
        "attributes": {"track_id": "4"},
    }
    return log_record(
        "frame", at, session, frame={"number": 1, "width": 100, "height": 100}, annotations=[car]
    )


def test_a_log_is_followed_like_a_run_and_named_by_its_device() -> None:
    records = [
        log_frame(1.0),
        log_frame(1.5),
        log_record(
            "event", 1.6, event={"kind": "entry", "name": "Entry \u00b7 Lot", "text": "1 entered"}
        ),
        log_frame(1.7, session="another"),
        log_record("status", 9.0, status={"state": "ended", "reason": "closed"}),
    ]
    w = LogWatch("lot", run="lot", records=lambda: iter(records))
    w.start()
    until(lambda: w.state == "ended", "its end")
    text = w.feed.read(0, max_tokens=2000).text
    assert text.splitlines()[:3] == [
        "@0.0 # a stream on an iPhone",
        "@0.0 + car#4 B4 .9",
        "@0.6 > Lot 1 entered",
    ]
    assert "the stream ended (closed)" in text


def test_a_logs_next_stream_is_followed_once_the_first_has_ended() -> None:
    records = [
        log_frame(1.0),
        log_frame(1.5),
        log_record("status", 2.0, status={"state": "ended"}),
        log_frame(30.0, session="s2", x=80),
        log_frame(30.5, session="s2", x=80),
    ]
    w = LogWatch("lot", run="lot", records=lambda: iter(records))
    w.start()
    until(lambda: w.feed.now == 29.5, "the second stream")
    text = w.feed.read(0, max_tokens=2000).text
    assert "@29.0 # a stream on an iPhone" in text
    assert "@29.0 + car#4 G4 .9" in text
    assert w.wall(29.0) - w.wall(0.0) == 29.0


def test_images_sent_to_an_endpoint_are_told_one_by_one_and_never_as_streams() -> None:
    """Each is a session that ends with it: an agent read "a stream on a cloud GPU" dozens of times (2026-12-22)."""
    one = {"source": {"device": "cloud", "kind": "image", "name": "predict"}}

    def sent(at: float, *names: str) -> list[LogRecord]:
        found = [
            {
                "id": f"{at}-{i}",
                "name": name,
                "type": "bbox",
                "bounding_box": {"x": 10 * i, "y": 40, "w": 10, "h": 10},
                "confidence": 0.9,
                "attributes": [],
            }
            for i, name in enumerate(names)
        ]
        size = {"number": 1, "width": 100, "height": 100}
        session = f"call-{at}"
        return [
            log_record("frame", at, session, frame=size, annotations=found, **one),
            log_record("status", at + 0.1, session, status={"state": "ended"}, **one),
        ]

    records = [*sent(1.0, "car", "car", "traffic light"), *sent(2.0), *sent(3.0, "bus")]
    w = LogWatch("lot", run="lot", records=lambda: iter(records))
    w.start()
    until(lambda: w.feed.cursor == 3, "three images")
    assert w.feed.read(0, max_tokens=2000).text.splitlines() == [
        "@0.0 > image car:2 traffic_light:1",
        "@1.0 > image nothing",
        "@2.0 > image bus:1",
        "@2.0 S bus:1[A4]",
    ]
    only = w.feed.read(0, max_tokens=2000, classes=["traffic light"]).text
    assert only.splitlines() == [
        "@0.0 > image car:2 traffic_light:1",
        "@2.0 S no traffic_light",
    ]
    assert w.state == "running"


def test_many_images_are_counted_by_what_was_in_them() -> None:
    feed = Feed()
    for n in range(60):
        car = Seen("car", 0.9, (0.1, 0.1, 0.1, 0.1))
        feed.still(Scene(n / 10, n, (car,) * (1 + n % 3)))
    said = feed.read(0, max_tokens=100)
    assert said.merged
    assert re.search(r"= > image car x\d\d", said.text)
    # a stream after them is followed as ever
    for n in range(10):
        feed.see(Scene(7 + n / 10, n, (Seen("car", 0.9, (0.1, 0.1, 0.1, 0.1), track=5),)))
    assert feed.read(60).text.splitlines() == ["@7.0 + car#5 B2 .9", "@7.9 S car:1[B2]"]


def test_a_logs_event_moves_its_time_on_when_no_frame_does() -> None:
    entry = {"kind": "entry", "name": "Entry \u00b7 Lot", "text": "1 entered"}
    w = LogWatch(
        "lot",
        run="lot",
        records=lambda: iter([log_frame(1.0), log_record("event", 40.0, event=entry)]),
    )
    w.start()
    until(lambda: w.feed.now == 39.0, "the event")
