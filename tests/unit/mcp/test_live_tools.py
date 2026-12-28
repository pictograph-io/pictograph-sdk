"""The tools for live video (``_live``), against a live connection each test scripts: what an agent reads, what it is
shown, and what is saved."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from PIL.Image import Image as PILImage

from pictograph.exceptions import NotFoundError, ServerError
from pictograph.local._errors import LocalInputError
from pictograph.mcp import _live
from pictograph.mcp._desk import GoingError, ToldError
from pictograph.mcp._live import LiveTools
from pictograph.mcp._models import ModelTools
from pictograph.resources.images import BulkUploadResult
from tests.unit.mcp.live_engine import LiveEngine, live_engine, session_of, until
from tests.unit.mcp.platform import (
    JOB,
    answer,
    dataset,
    deployed,
    deployment,
    image,
    job,
    missing,
    model,
    workflow,
)
from tests.unit.mcp.test_watch import DOOR, DROP, EVENTS, log_frame

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pictograph.models.live_log import LogRecord


@pytest.fixture
def engine() -> Iterator[LiveEngine]:
    with live_engine() as e:
        yield e


@pytest.fixture
def started(engine: LiveEngine, desk: Any) -> list[tuple[Any, ...]]:
    """This device's hub, whose every run is the scripted engine; what was started on it. As the real one: a name has
    one session, the one open or else a new one."""
    runs: list[tuple[Any, ...]] = []
    open_now: dict[str, Any] = {}

    def start(
        kind: str,
        name: str,
        *,
        reach: str,
        confidence: float | None = None,
        once: bool = False,
        reconnect: bool = False,
    ) -> Any:
        assert once, "a file an agent watches plays once"
        assert reconnect, "a camera that drops is opened again"
        if name not in open_now or not open_now[name].alive:
            runs.append((kind, name, reach, confidence))
            open_now[name] = session_of(engine, spec=DOOR, events=EVENTS)
        return open_now[name]

    desk._hub = SimpleNamespace(
        sessions=SimpleNamespace(start=start),
        origins=lambda: ["http://127.0.0.1:9"],
        open_url=lambda kind, name: f"http://127.0.0.1:9/{kind}/{name}?token=secret",
        close=lambda: None,
    )
    return runs


@pytest.fixture
def live(desk: Any, started: Any, monkeypatch: pytest.MonkeyPatch) -> LiveTools:
    tools = LiveTools(desk, ModelTools(desk))
    monkeypatch.setattr(
        tools,
        "_bundle",
        lambda name: SimpleNamespace(kind="deployment", name=name, accelerator="silicon"),
    )
    return tools


def _play(engine: LiveEngine, first: int, last: int, *more: Any) -> None:
    """Frames with one car crossing, ten a second, each with its picture."""
    for i in range(first, last):
        engine.frame(i, ("car", 7, 0.1 + 0.01 * (i % 80), 0.3), *more)
        engine.picture(i)


def _streaming(engine: LiveEngine, live: LiveTools, frames: int = 15, **kw: Any) -> list[Any]:
    """The answer to ``stream``, while the engine plays its first frames."""

    def play() -> None:
        until(lambda: engine.told, "a source")
        engine.run("opening", source="cam")
        _play(engine, 0, frames)

    source = kw.pop("source", "camera")

    def asked() -> list[Any] | None:
        """The same call again while the start goes on, as it says to: a busy machine's outlasts ``slow``'s patience."""
        try:
            return live.stream("gate", source, **kw)
        except GoingError:
            return None

    player = threading.Thread(target=play)
    player.start()
    said = until(asked, "an answer")
    player.join()
    return said


# ---------------------------------------------------------------------------------------------------------- a stream


def test_a_streams_first_answer_says_and_shows_what_it_sees(
    engine: LiveEngine, live: LiveTools, started: list[Any]
) -> None:
    words, shown = _streaming(engine, live, confidence=0.3)
    assert started == [("deployment", "gate", "camera", 0.3)]
    lines = str(words).splitlines()
    assert lines[0] == "Watching camera with gate."
    assert lines[1].startswith("[gate on camera: running; @0 is ")
    assert any("+ car#7" in x for x in lines)
    assert isinstance(shown, PILImage)
    assert max(shown.size) <= 512


@pytest.fixture
def slow(desk: Any, started: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A device that has nothing yet, and a call that may wait no longer than a moment. ``ready``: the model may run
    here; ``listens``: its engine has come up."""
    desk.patience = 0.05
    here: list[Any] = []
    ready, listens = threading.Event(), threading.Event()
    start = desk._hub.sessions.start

    def bundle(kind: str, _name: str) -> Any:
        if kind != "deployment" or not here:
            raise NotFoundError("none", status_code=404)
        return here[-1]

    def pull(*_a: Any, **_kw: Any) -> Any:
        here.append(
            SimpleNamespace(kind="deployment", name="gate", pulled_at="1", accelerator="silicon")
        )
        return here[-1]

    monkeypatch.setattr(desk.home, "bundle", bundle)
    monkeypatch.setattr(desk, "deployment", lambda _name: SimpleNamespace(name="gate"))
    monkeypatch.setattr("pictograph.local._pull.pull", pull)
    monkeypatch.setattr(
        "pictograph.local._prepare.prepare_bundle", lambda *_a, **_kw: ready.wait(5)
    )
    desk._hub.sessions.start = lambda *a, **kw: (listens.wait(5), start(*a, **kw))[1]
    yield SimpleNamespace(
        tools=LiveTools(desk, ModelTools(desk)), here=here, ready=ready, listens=listens
    )
    ready.set()
    listens.set()


def test_a_model_still_made_ready_is_waited_for_and_never_started_before(
    engine: LiveEngine, slow: Any, started: list[Any]
) -> None:
    """Its files are on the device before it can run: the same call again waits for the rest, as it was told to. (On
    Linux + CUDA its first plan and the engine's 10 GB took four minutes, and the second call held an agent all of it.)"""
    slow.listens.set()

    def asked() -> str:
        with pytest.raises(GoingError, match=r"make the same call again") as going:
            slow.tools.stream("Gate", "camera")
        assert started == []
        return str(going.value)

    # the first call begins it on a thread of its own: its files come before it is made ready
    until(lambda: "Making gate ready to run here" in asked(), "its files here, not yet ready")
    assert all("Making gate ready to run here" in asked() for _ in range(3))
    assert len(slow.here) == 1, "brought once"
    slow.ready.set()
    words = str(_streaming(engine, slow.tools)[0])
    assert "Watching camera with gate." in words
    assert started == [("deployment", "gate", "camera", None)]


def test_an_engine_that_is_long_in_coming_up_lets_the_agent_go(
    engine: LiveEngine, slow: Any, started: list[Any], desk: Any
) -> None:
    slow.ready.set()
    for _ in range(2):
        with pytest.raises(GoingError, match=r"Starting gate.*make the same call again"):
            until(lambda: slow.tools.stream("gate", "camera"), "a start that takes long")
    slow.listens.set()
    until(lambda: desk.watches.get("gate"), "its run, though nobody asked again yet")
    words = str(_streaming(engine, slow.tools)[0])
    assert "Watching camera with gate." in words
    assert "+ car#7" in words, "what it saw before it was asked for"
    assert len(started) == 1


def test_a_start_nobody_took_is_not_handed_over_once_it_was_stopped(
    engine: LiveEngine, slow: Any, started: list[Any], desk: Any
) -> None:
    slow.ready.set()
    with pytest.raises(GoingError, match="Starting gate"):
        until(lambda: slow.tools.stream("gate", "camera"), "a start that takes long")
    slow.listens.set()
    until(lambda: desk.watches.get("gate") and engine.told, "its run, told its source")
    slow.tools.stop("gate")
    engine.cut()
    engine.told.clear()
    words = str(_streaming(engine, slow.tools)[0])
    assert "Watching camera with gate." in words
    assert len(started) == 2, "a run of its own"


def test_the_same_name_with_another_source_switches_and_says_only_what_is_new(
    engine: LiveEngine, live: LiveTools, started: list[Any], tmp_path: Any
) -> None:
    _streaming(engine, live)
    clip = tmp_path / "b.mp4"
    clip.write_bytes(b"0")
    engine.told.clear()

    def play() -> None:
        until(lambda: engine.told, "the other source")
        engine.run("opening", run="r2", source="b")
        _play(engine, 0, 15)

    player = threading.Thread(target=play)
    player.start()
    words = str(live.stream("gate", str(clip), confidence=0.6)[0])
    player.join()
    assert len(started) == 1
    until(lambda: len(engine.told) >= 2, "both messages")
    assert engine.told[:2] == [
        {"type": "source", "source": str(clip)},
        {"type": "confidence", "value": 0.6},
    ]
    assert "Watching b.mp4 with gate." in words
    assert "+ car#7" in words
    assert "- car#7" not in words, "the old source's objects are no news of this one"


def test_the_same_camera_asked_for_again_is_the_stream_there_is(
    engine: LiveEngine,
    live: LiveTools,
    started: list[Any],
    desk: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """To open the live picture, say. Its counts, its objects and what is not read yet are kept."""
    opened: list[str] = []
    monkeypatch.setattr(_live.webbrowser, "open", opened.append)
    _streaming(engine, live)
    watch = desk.watch(None)
    engine.told.clear()
    _play(engine, 15, 25, ("person", 9, 0.6, 0.6))
    until(lambda: any("person#9" in x.text for x in watch.feed.lines_after(0)), "a person")
    words = str(live.stream("gate", "camera", confidence=0.6, show=True)[0])
    until(lambda: engine.told, "the confidence")
    assert engine.told == [{"type": "confidence", "value": 0.6}], "its camera is not opened again"
    assert len(opened) == len(started) == 1
    assert "+ person#9" in words
    assert "+ car#7" not in words, "told already"
    # Down for now, it is waited for: asked for again, it neither fails nor ends.
    engine.run("ended", summary={"frames": 17, "error": "the stream closed its connection"})
    engine.run("waiting", attempt=1, retry_in_s=1, error="the stream closed its connection")
    until(lambda: watch.state == "waiting", "the wait")
    words = str(live.stream("gate", "camera")[0])
    assert "[gate on camera: waiting;" in words
    assert "# the source dropped" in words
    assert desk.watches == {"gate": watch}
    assert not any(m["type"] == "source" for m in engine.told)


def test_a_file_asked_for_again_plays_again(
    engine: LiveEngine, live: LiveTools, tmp_path: Any
) -> None:
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"0")
    _streaming(engine, live, source=str(clip))
    engine.told.clear()
    player = threading.Thread(
        target=lambda: (
            until(lambda: engine.told, "the file again"),
            engine.run("opening", run="r2", source="a"),
            _play(engine, 0, 15),
        )
    )
    player.start()
    live.stream("gate", str(clip))
    player.join()
    assert engine.told[0] == {"type": "source", "source": str(clip)}


def test_a_stream_that_cannot_run_says_why_and_is_let_go(
    engine: LiveEngine, live: LiveTools, desk: Any
) -> None:
    def play() -> None:
        until(lambda: engine.told, "a source")
        engine.run("opening", source="camera")
        engine.run("failed", error="the camera is in use")

    player = threading.Thread(target=play)
    player.start()
    with pytest.raises(ToldError, match="gate could not watch camera: the camera is in use"):
        live.stream("gate", "camera")
    player.join()
    assert desk.watches == {}, "its engine would try the camera again for ever"


def test_a_stream_that_is_slow_to_start_says_how_to_wait(
    engine: LiveEngine, live: LiveTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_live, "START_S", 0.05)
    (words,) = live.stream("gate", "camera")
    assert "has not answered yet" in str(words)
    assert "events('gate', wait=30)" in str(words)


def test_a_source_that_is_not_there_starts_nothing(live: LiveTools, started: list[Any]) -> None:
    with pytest.raises(LocalInputError):
        live.stream("gate", "/nowhere/clip.mp4")
    assert started == []


def test_the_live_picture_opens_on_the_persons_screen_and_its_link_is_told_to_nobody(
    engine: LiveEngine, live: LiveTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    monkeypatch.setattr(_live.webbrowser, "open", opened.append)
    said = _streaming(engine, live, show=True)
    assert opened == ["http://127.0.0.1:9/deployment/gate?token=secret"]
    assert "secret" not in str(said[0])


# --------------------------------------------------------------------------------------------------------- its events


def _events(live: LiveTools, **kw: Any) -> str:
    async def ask() -> str:
        return await live.events(**kw)

    return anyio.run(ask)


def test_events_go_on_from_the_last_read_and_a_cursor_reads_again(
    engine: LiveEngine, live: LiveTools, desk: Any
) -> None:
    _streaming(engine, live)
    assert "car#7" not in "\n".join(
        x for x in _events(live).splitlines() if not x.startswith("@") or " S " not in x
    )
    for i in range(15, 30):
        engine.frame(i, ("car", 7, 0.5, 0.3), ("person", 9, 0.6, 0.6))
    until(lambda: any("person#9" in x.text for x in desk.watch(None).feed.lines_after(0)), "them")
    said = _events(live)
    assert "+ person#9" in said
    assert "+ person#9" not in _events(live)
    assert "+ car#7" in _events(live, since=0)
    # reading back does not move where the next read begins
    assert "+ person#9" not in _events(live)


def test_a_wait_ends_on_what_was_asked_for_and_not_before(
    engine: LiveEngine, live: LiveTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_live, "GATHER_S", 0.05)
    _streaming(engine, live)

    async def ask() -> tuple[str, float]:
        begun = anyio.current_time()
        async with anyio.create_task_group() as group:

            async def happen() -> None:
                await anyio.sleep(0.2)
                for i in range(15, 26):  # a dog walks in: not what is waited for
                    engine.frame(i, ("car", 7, 0.3, 0.3), ("dog", 3, 0.2, 0.2))
                await anyio.sleep(0.3)
                engine.say(
                    {
                        "type": "event",
                        "trigger": "entry-1",
                        "frame": 25,
                        "pts": 2.5,
                        "values": {"zone_events:m0:in": 1},
                        "pictograph": None,
                    }
                )

            group.start_soon(happen)
            said = await live.events(wait=20, kinds=["event"])
        return said, anyio.current_time() - begun

    said, took = anyio.run(ask)
    assert "+ dog#3" in _events(live, since=0)
    assert "> " in said
    assert "zone.door enter" in said
    assert "dog" not in "\n".join(x for x in said.splitlines() if " S " not in x)
    assert 0.45 < took < 5


def test_events_of_one_zone_are_its_own_and_a_zone_that_is_not_there_is_said(
    engine: LiveEngine, live: LiveTools
) -> None:
    _streaming(engine, live)
    engine.say(
        {
            "type": "event",
            "trigger": "entry-1",
            "frame": 14,
            "pts": 1.4,
            "values": {"zone_events:m0:in": 1},
            "pictograph": None,
        }
    )
    until(lambda: "zone.door enter" in _events(live, since=0), "it")
    said = _events(live, since=0, places=["door"])
    assert "zone.door enter" in said
    assert " + car#7" not in said
    with pytest.raises(ToldError, match=r"No line or zone is named 'gate'\. There is zone\.door\."):
        _events(live, places=["gate"])


def test_a_wait_does_not_outlast_the_stream(engine: LiveEngine, live: LiveTools, desk: Any) -> None:
    _streaming(engine, live)
    engine.run("ended", summary={"frames": 15})
    until(lambda: desk.watch(None).over, "its end")
    _events(live)
    said = _events(live, wait=30)
    assert "gate on camera: ended" in said


def test_a_wait_for_anything_ends_when_the_camera_drops(
    engine: LiveEngine, live: LiveTools
) -> None:
    """What is waited for cannot happen while nothing is seen: whoever waits is told."""
    _streaming(engine, live)
    engine.say(*DROP)
    said = _events(live, wait=5, kinds=["event"], classes=["person"])
    assert "gate on camera: waiting" in said
    assert "# the source dropped" in said


def test_a_file_that_ended_is_played_again_by_the_same_engine(
    engine: LiveEngine, live: LiveTools, desk: Any, started: list[Any], tmp_path: Any
) -> None:
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"0")
    _streaming(engine, live, source=str(clip))
    engine.run("ended", summary={"frames": 15})
    until(lambda: desk.watch(None).over, "its end")
    _events(live)
    engine.told.clear()

    def play() -> None:
        until(lambda: engine.told, "the file again")
        engine.run("opening", run="r2", source="a")
        _play(engine, 0, 15)

    player = threading.Thread(target=play)
    player.start()
    words, shown = live.stream("gate", str(clip))
    player.join()
    words = str(words)
    assert isinstance(shown, PILImage)
    assert "- car#7" not in words
    assert len(started) == 1, "its models are loaded: nothing is started again"
    assert "gate on a.mp4: running" in words
    assert "+ car#7" in words
    assert engine.connections == 1


def test_nothing_watched_is_told_with_how_to_start(live: LiveTools) -> None:
    with pytest.raises(ToldError, match="Nothing is being watched"):
        live.look()


# -------------------------------------------------------------------------------------------------------- its pictures


def test_a_look_shows_now_a_moment_or_one_object(engine: LiveEngine, live: LiveTools) -> None:
    _streaming(engine, live, frames=30)
    words, shown = live.look()
    assert "car:1 #7" in str(words)
    assert isinstance(shown, PILImage)
    words, _ = live.look(at=0.5)
    assert str(words).startswith("@0.5 (")
    words, strip = live.look(track=7)
    assert str(words).startswith("car#7, in view @")
    assert isinstance(strip, PILImage)
    with pytest.raises(ToldError, match="has seen nothing numbered 99"):
        live.look(track=99)
    with pytest.raises(ToldError, match=r"No picture is kept near @500\.0"):
        live.look(at=500)


# ---------------------------------------------------------------------------------------------------------- captures


@pytest.fixture
def saved(there: Any) -> list[tuple[Any, ...]]:
    """What reached the dataset: its name, the file's, the drafts."""
    rows: list[tuple[Any, ...]] = []

    def upload(
        name: str, *, file_paths: list[Any], directory: str, annotations: list[Any], **_kw: Any
    ) -> BulkUploadResult:
        assert file_paths[0].read_bytes()[:2] == b"\xff\xd8"
        rows.append((name, file_paths[0].name, directory, annotations[0]))
        return BulkUploadResult(succeeded=[image(f"captures/{file_paths[0].name}")], failed=[])

    answer(there.datasets.get, dataset("yard", "person"))
    answer(there.datasets.update, dataset("yard"))
    answer(there.images.bulk_upload, upload)
    return rows


def test_a_moment_is_saved_with_what_the_model_saw_as_drafts(
    engine: LiveEngine, live: LiveTools, there: Any, saved: list[Any]
) -> None:
    _streaming(engine, live)
    said = live.capture("yard", at=1.0)
    assert "with 1 draft label." in said
    ((name, file, directory, (draft,)),) = saved
    assert (name, directory) == ("yard", "/captures")
    assert file.startswith("gate-")
    assert (draft.name, draft.confidence) == ("car", 0.9)
    b = draft.bounding_box
    # frame 10's box, in the picture's own pixels (320 x 180 of a 1000 x 500 answer)
    assert [round(v, 1) for v in (b.x, b.y, b.w, b.h)] == [48.0, 36.0, 32.0, 36.0]
    classes = there.datasets.update.call_args.kwargs["classes"]
    assert [c["name"] if isinstance(c, dict) else c.name for c in classes] == ["person", "car"]


def test_a_rule_goes_on_saving_until_it_is_off_and_events_say_how_it_goes(
    engine: LiveEngine, live: LiveTools, saved: list[Any]
) -> None:
    _streaming(engine, live)
    said = live.capture("yard", when="always", every=1, most=5)
    assert "at most one image every 1 s, up to 5" in said
    _play(engine, 15, 40)
    until(lambda: "saved 3 of 5 to yard" in _events(live), "three images, a second apart")
    assert live.capture("yard", when="off") == "gate saves no more. It saved 3 images to yard."
    assert "pictograph-mcp-capture" not in {t.name for t in threading.enumerate()}
    assert "saved" not in _events(live)
    assert live.capture("yard", when="off") == "gate saved nothing."


@pytest.mark.parametrize(("when", "kept"), [("unsure", True), ("events", False)])
def test_a_rule_saves_only_what_it_names(
    engine: LiveEngine, live: LiveTools, saved: list[Any], when: Any, kept: bool
) -> None:
    _streaming(engine, live)
    live.capture("yard", when=when, every=0.5)
    _play(engine, 15, 25)
    unsure = {
        "type": "frame",
        "frame": 25,
        "pts": 2.5,
        "pictograph": {
            "image_width": 1000,
            "image_height": 500,
            "annotations": [
                {
                    "name": "car",
                    "type": "bbox",
                    "confidence": 0.31,
                    "bounding_box": {"x": 100, "y": 100, "w": 100, "h": 100},
                    "attributes": {"track_id": "7"},
                }
            ],
        },
    }
    engine.say(unsure)
    engine.picture(25)
    if kept:
        until(lambda: saved, "the unsure one")
        assert saved[0][3][0].confidence == 0.31
    live.capture("yard", when="off")
    assert len(saved) == int(kept)


def test_a_capture_that_fails_is_said_and_the_stream_goes_on(
    engine: LiveEngine, live: LiveTools, there: Any, saved: list[Any]
) -> None:
    answer(there.images.bulk_upload, ServerError("storage is busy", status_code=503))
    _streaming(engine, live)
    live.capture("yard", when="always", every=0.5)
    _play(engine, 15, 25)
    until(lambda: "the last failed: storage is busy" in _events(live), "why")
    assert "running" in _events(live)


# --------------------------------------------------------------------------------------------------- stopping, names


def test_stop_ends_a_stream_and_says_what_it_did(
    engine: LiveEngine, live: LiveTools, desk: Any, saved: list[Any]
) -> None:
    _streaming(engine, live)
    live.capture("yard", when="always", every=1)
    said = live.stop()
    assert said.startswith("Stopped gate after 1 s. It saved ")
    assert said.endswith("to yard.")
    assert desk.watches == {}


def test_what_is_on_this_device_and_not_running_has_nothing_to_stop(
    there: Any, desk: Any, live: LiveTools
) -> None:
    def bundle(kind: str, name: str) -> Any:
        if (kind, name) != ("deployment", "gate"):
            raise NotFoundError(f"no {kind} {name}", status_code=404)
        return SimpleNamespace(kind=kind, name=name)

    desk._home = SimpleNamespace(bundle=bundle)
    deployed(there)
    answer(there.workflows.get, missing)
    assert live.stop("gate") == (
        "Nothing is running gate. It stays on this device; `pictograph local deployments delete gate` removes it."
    )
    with pytest.raises(ToldError, match="Nothing is named 'door'"):
        live.stop("door")


def test_stop_knows_a_job_from_a_deployment(there: Any, live: LiveTools) -> None:
    answer(there.jobs.list, [job()])
    answer(there.jobs.get, job())
    answer(there.jobs.cancel, job(status="cancelled"))
    assert live.stop("train-1a2b3c4d") == "Stopping train-1a2b3c4d."
    there.jobs.cancel.assert_called_once_with(JOB)
    deployed(there, deployment("gate-2024cafe5"))
    answer(there.deployments.pause, deployment("gate-2024cafe5", "paused"))
    assert live.stop("gate-2024cafe5").startswith("Paused gate-2024cafe5")


# ------------------------------------------------------------------------------------------ what a name means here


def test_the_kept_bundle_brought_here_last_is_meant(desk: Any) -> None:
    rows = {
        "deployment": SimpleNamespace(kind="deployment", name="gate", pulled_at="2026-12-01"),
        "workflow": SimpleNamespace(kind="workflow", name="gate", pulled_at="2026-12-20"),
    }
    desk._home = SimpleNamespace(bundle=lambda kind, _name: rows[kind])
    assert LiveTools(desk, ModelTools(desk))._bundle("gate").kind == "workflow"


def test_what_is_not_here_is_brought_here_by_what_it_is(
    there: Any, desk: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = ModelTools(desk)
    fetched: list[tuple[str, str]] = []
    monkeypatch.setattr(models, "fetch", lambda kind, ref, **_kw: fetched.append((kind, ref)))
    tools = LiveTools(desk, models)
    deployed(there)
    answer(there.workflows.get, workflow("Counter", {}))
    tools._bundle("counter")
    assert fetched == [("workflow", "Counter")]
    answer(there.workflows.get, missing)
    answer(there.models.get, missing)
    answer(there.models.iter, [])
    with pytest.raises(ToldError, match="Nothing is named 'nope'"):
        tools._bundle("nope")
    # a public model, as explore names it, joins the organization and is run under its own name
    answer(there.models.fork, model("Street"))
    tools._bundle("pictograph-research/street")
    assert fetched[-1] == ("model", "Street")


# ------------------------------------------------------------------------------------------------- on another device


def test_a_run_somewhere_else_is_followed_by_its_log(there: Any, live: LiveTools) -> None:
    deployed(there, deployment("lobby"))
    ends = threading.Event()

    def logs(_name: str, *, live: bool) -> Iterator[LogRecord]:
        assert live
        yield from (log_frame(1 + i / 10) for i in range(12))
        ends.wait(5)

    answer(there.deployments.logs, logs)
    (words, *_) = live.stream("lobby")
    assert str(words).startswith("Following lobby.")
    with pytest.raises(ToldError, match="runs on another device, which keeps its pictures"):
        live.look("lobby")
    with pytest.raises(ToldError, match="set its capture in Pictograph"):
        live.capture("yard", "lobby")
    assert live.stop("lobby") == "Stopped following lobby. Whatever runs it goes on."
    ends.set()


def test_a_log_nothing_runs_yet_says_so_and_following_it_ends_alone(
    there: Any, live: LiveTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ "S empty" would be a view with nothing in it; and what runs it is not this device's to stop."""
    monkeypatch.setattr(_live, "_until", lambda *_a: False)
    deployed(there, deployment("lobby"))
    ends = threading.Event()

    def logs(_name: str, *, live: bool) -> Iterator[LogRecord]:
        ends.wait(5)
        yield from ()

    answer(there.deployments.logs, logs)
    [words] = live.stream("lobby")
    assert "nothing is running it right now" in str(words)
    assert anyio.run(live.events, "lobby").endswith("\nNothing is running lobby yet.")
    [_, words] = str(live.stream("lobby")[0]).split("\n", 1)
    assert words.endswith("Nothing is running lobby yet.")
    said = live.stop("lobby")
    ends.set()
    assert said == "Stopped following lobby."
    there.deployments.pause.assert_not_called()


def test_a_name_that_runs_nowhere_is_told_how_to_watch_here(there: Any, live: LiveTools) -> None:
    deployed(there)
    answer(there.workflows.get, missing)
    with pytest.raises(ToldError, match=r"stream\('nope', source='camera'\)"):
        live.stream("nope")
