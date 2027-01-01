"""Live video: a stream watched on this device or followed on another, the events an agent is told of, its pictures now
or at any moment, and the frames worth keeping. The tools are methods (``_server`` makes them MCP's)."""

from __future__ import annotations

import contextlib
import datetime as dt
import queue
import tempfile
import threading
import time
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import anyio
from PIL.Image import Image as PILImage
from pydantic import Field

from pictograph.exceptions import NotFoundError, PictographError
from pictograph.local import LocalInputError
from pictograph.mcp import _draw
from pictograph.mcp._desk import Desk, ToldError
from pictograph.mcp._device import engine_to_come
from pictograph.mcp._history import AT_PLACES, Happening
from pictograph.mcp._monitor import (
    Monitor,
    MonitorEvent,
    Occurrence,
    context_of,
    in_kinds,
    moments_of,
    usual,
)
from pictograph.mcp._patience import longest, say
from pictograph.mcp._say import count, lasting, listed, source_words
from pictograph.mcp._watch import LocalWatch, LogWatch, Watch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from pictograph.local import Bundle
    from pictograph.mcp._album import Picture
    from pictograph.mcp._history import Scene
    from pictograph.mcp._models import ModelTools
    from pictograph.models.live_log import LogRecord

Stream = Annotated[
    str | None,
    Field(description="A stream, by its deployment's name. Default: the only one open."),
]
Dataset = Annotated[str, Field(description="A dataset, by name.")]

#: How long a stream's start waits for its first answer: a model loads in seconds once its files are here.
START_S = 40.0
#: How long it is watched before the first answer says what is in view.
SETTLED_S = 1.0
#: An event waits this long for the picture of its moment, which comes a little after its answer.
GATHER_S = 0.5
#: The capture of an event on another device comes this much after it, at the latest.
CAPTURED_S = 3.0
#: How many moments of one message have their picture, and how many of a moment's events are said one by one; how many of
#: the others are.
PICTURED, AT_ONCE, WORDED = 3, 6, 8
#: How many pictures a look at one object's visit shows.
STRIP = 6
#: A model is unsure of an object it gives less than this.
UNSURE = 0.5
#: What is waited between two answers about a camera when nobody says.
PAUSE_S = 10.0


def _starting(name: str) -> str:
    """What a run's start goes by among the desk's long steps."""
    return f"start:{name.lower()}"


class LiveTools:
    def __init__(self, desk: Desk, models: ModelTools) -> None:
        self._desk = desk
        self._models = models
        self._keepers: dict[str, _Keeper] = {}
        self._monitors: dict[str, Monitor] = {}

    # ------------------------------------------------------------------------------------------------------- a stream

    def stream(
        self,
        name: Annotated[
            str, Field(description="A deployment, workflow or model, by name; see overview.")
        ],
        source: Annotated[
            str | None,
            Field(
                description="What to watch on this device: camera, camera:1, rtsp://..., or a video file's path "
                "(played once). Leave source out to follow a deployment that already runs somewhere else."
            ),
        ] = None,
        confidence: Annotated[
            float | None, Field(gt=0, lt=1, description="How sure the model must be of an object.")
        ] = None,
        show: Annotated[
            bool, Field(description="Also open the live picture in the person's browser.")
        ] = False,
    ) -> list[str | PILImage]:
        """Watch live video with a model, on this device: free, and the video stays here; you get the pictures you look
        at. Answers with what the model sees first. Then monitor tells you when something happens, and look shows any
        moment. A camera that drops is opened again. The same name with another source switches to that source."""
        if source is None:
            return self._follow(name)
        from pictograph.local._bundle import check_source

        source = check_source(source) or source
        watch = self._desk.watches.get(name)
        if (
            isinstance(watch, LocalWatch)
            and watch.loaded
            and not self._desk.is_doing(_starting(name))
        ):
            # Asked for twice, a camera is the stream there is, down for now or not: its counts and its objects go on.
            if not watch.goes_on(source):
                watch.switch(source)
            if confidence is not None:
                watch.confidence(confidence)
        else:
            watch = self._started(name, source, confidence)
        if show:
            self._show(watch)
        words = source_words(source)
        if not watch.wait_ready(START_S):
            return [
                f"{watch.name} has started on {words}, and has not answered yet. "
                f"look({watch.name!r}) shows the picture once there is one."
            ]
        if watch.state == "failed":
            self._desk.drop(watch.name)  # its engine would try a camera again for ever
            raise ToldError(f"{watch.name} could not watch {words}: {watch.error}")
        # A first frame says little: its tracks begin on the second, and what flickers is not believed yet.
        _until(lambda: watch.history.now >= watch.began[1] + SETTLED_S or watch.over, 2 * SETTLED_S)
        return self._now(watch, f"Watching {words} with {watch.name}.")

    def _started(self, name: str, source: str, confidence: float | None) -> Watch:
        """A run of it whose engine is up: at once as a rule, and minutes where Docker brings the engine first. As every
        long step, it goes on past the call that asked for it, and the same call again waits for it."""
        bundle = self._bundle(name)
        while True:
            watch = self._desk.within(
                _starting(name),
                f"Starting {bundle.name}{engine_to_come(bundle.accelerator)}",
                lambda _say: self._run(bundle, source, confidence),
            )
            if self._desk.watches.get(watch.name) is watch:
                break  # (else it was started for a call nobody repeated, and stopped since)
        if isinstance(watch, LocalWatch) and watch.source != source:  # asked for with another since
            watch.switch(source)
        return watch

    def _bundle(self, name: str) -> Bundle:
        """What runs here by that name; brought to this device when it is not here yet."""
        bring = self._models.bringing(name)
        if bring is not None:  # its files are here before it is ready to run
            return bring()
        home = self._desk.home
        kept = []
        for kind in ("deployment", "workflow"):
            with contextlib.suppress(NotFoundError, LocalInputError):  # owner/name is no local name
                kept.append(home.bundle(kind, name))
        if kept:  # a deployment and a workflow may share a name: the one brought here last is meant
            return max(kept, key=lambda b: b.pulled_at or "")
        client = self._desk.client
        asks: list[tuple[str, Callable[[], Any]]] = [
            ("deployment", lambda: self._desk.deployment(name)),
            ("workflow", lambda: client.workflows.get(name)),
            ("model", lambda: self._models._model(name)),
        ]
        for kind, ask in asks:
            with contextlib.suppress(NotFoundError):
                found = ask()
                return self._models.fetch(kind, found.name)
        raise ToldError(
            f"Nothing is named {name!r}. overview() lists what there is; deploy a model first if there is none."
        )

    def _run(self, bundle: Bundle, source: str, confidence: float | None) -> Watch:
        hub = self._desk.hub
        session = hub.sessions.start(
            bundle.kind,
            bundle.name,
            reach=source,
            confidence=confidence,
            once=True,
            reconnect=True,
        )
        watch = LocalWatch(
            bundle.name, session=session, origin=hub.origins()[0], run=bundle.kind, source=source
        )
        self._desk.keep(watch)
        self._monitored(watch)
        return watch.start()

    def again(self, name: str) -> str | None:
        """A stream started over with its deployment's new version (its lines moved), on the source it had."""
        watch = self._desk.watches.get(name)
        if not isinstance(watch, LocalWatch) or watch.over:
            return None
        source = watch.source
        self._desk.drop(name)
        self._run(self._bundle(name), source, None).wait_ready(START_S)
        monitor = self._monitors.get(watch.name)
        goes_on = f" monitor goes on with {listed(monitor.titles, 6)}." if monitor else ""
        return f"The stream goes on with the new lines and zones, on {source_words(source)}: look({name!r}) shows them.{goes_on}"

    def _monitored(self, watch: Watch) -> None:
        """A stream started over keeps the events that were asked for on it, as far as its lines and zones still have
        them."""
        monitor = self._monitors.get(watch.name)
        if monitor is None:
            return
        try:
            monitor.on(watch)
        except ToldError:
            monitor.off()
            del self._monitors[watch.name]

    def _show(self, watch: Watch) -> None:
        hub = self._desk.hub
        webbrowser.open(hub.open_url(watch.run, watch.name))

    def _follow(self, name: str) -> list[str | PILImage]:
        """A run somewhere else, by its Live log."""
        watch = self._desk.watches.get(name)
        if watch is None or watch.over:
            client = self._desk.client
            records: Callable[[], Iterator[LogRecord]]
            try:
                title = self._desk.deployment(name).name

                def records() -> Iterator[LogRecord]:
                    return client.deployments.logs(title, live=True)
            except NotFoundError:
                try:
                    title = client.workflows.get(name).name
                except NotFoundError:
                    raise ToldError(
                        f"Nothing named {name!r} runs anywhere. To watch something on this device, give a source: "
                        f"stream({name!r}, source='camera')."
                    ) from None

                def records() -> Iterator[LogRecord]:
                    return client.workflows.logs(title, live=True)

            watch = LogWatch(title, run="log", records=records)
            self._desk.keep(watch)
            self._monitored(watch)
            watch.start()
            if not _until(lambda: watch.history.cursor > 0 or watch.over, 5.0):
                return [
                    f"Following {title}: nothing is running it right now. monitor({title!r}) tells you when something does."
                ]
        return self._now(watch, f"Following {watch.name}.")

    def _now(self, watch: Watch, said: str) -> list[str | PILImage]:
        """A stream as it is: how it runs, who is in view, what it has lines and zones for, and its picture."""
        places = [
            f"{p.name}, a {p.kind}" + (f" for {listed(sorted(p.classes))}" if p.classes else "")
            for p in watch.places.by_id.values()
        ]
        has = f"\nLines and zones: {'; '.join(places)}." if places else ""
        out: list[str | PILImage] = [
            f"{said}\n{self._status(watch)}\n{_in_view(watch)}{has}\n"
            f"monitor({watch.name!r}, events=[...]) tells you when something happens."
        ]
        picture = _answered(watch)
        if picture is not None:
            out.append(self._draw(watch, picture, size=512))
        return out

    # ------------------------------------------------------------------------------------------------------- its events

    async def monitor(
        self,
        stream: Stream = None,
        events: Annotated[
            list[MonitorEvent] | None,
            Field(
                description="What to be told of. Default: what this stream is set to already; at first, whatever happens "
                "at its lines and zones, or a picture a minute where it has none."
            ),
        ] = None,
        every: Annotated[
            float | None,
            Field(
                ge=0,
                le=3600,
                description="At most one answer in this many seconds; what happens meanwhile is in the next one. Default: "
                "10 for a camera, 0 for a video file.",
            ),
        ] = None,
        wait: Annotated[
            float,
            Field(
                ge=0,
                description="Up to this many seconds for something to happen. 0: only what is waiting already.",
            ),
        ] = 86_400,
    ) -> list[str | PILImage]:
        """Wait until something you chose happens on a stream, and see it: each event comes as the picture of its moment
        under its type and what it was, then what led up to it and who is in view now. Choose from a line crossed (one way
        or both), a zone entered or left, somebody in a zone too long, the average stay there, how many are in it, an
        object coming into view, or a picture every so often. Call monitor again for the next one: what happens while
        you work is kept. A video file is played from its beginning for the events you choose."""
        watch = self._desk.watch(stream)
        monitor = self._monitors.get(watch.name)
        if monitor is None or monitor.watch is not watch or events is not None or every is not None:
            asked = events or (monitor.asked if monitor is not None else usual(watch))
            usually = PAUSE_S if watch.live else 0.0
            pause = every if every is not None else monitor.every if monitor else usually
            if monitor is None or asked != monitor.asked or monitor.watch is not watch:
                new = Monitor(asked, pause).on(watch)
                if monitor is not None:
                    monitor.off()
                monitor = self._monitors[watch.name] = new
                if isinstance(watch, LocalWatch) and not watch.live and watch.loaded:
                    watch.switch(watch.source)  # a file is watched for them from its first frame
            monitor.every = pause
        await self._something(watch, monitor, min(wait, longest()))
        came, lost = monitor.take()
        if not came:
            return [self._quiet(watch, monitor, wait)]
        if isinstance(watch, LogWatch):
            await self._captures_of(watch, came)
        none = watch.over and all(o.about is not None and o.about.kind == "note" for o in came)
        unmet = f"None of this happened: {listed(monitor.titles)}.\n" if none else ""
        said = await anyio.to_thread.run_sync(lambda: self._message(watch, came, lost))
        return [f"{unmet}{said[0]}", *said[1:]] if unmet else said

    async def _something(self, watch: Watch, monitor: Monitor, wait: float) -> None:
        until = anyio.current_time() + wait
        while not monitor.ready():
            if watch.over or anyio.current_time() >= until:
                return
            say(f"{self._status(watch)} watching for {listed(monitor.titles, 6)}")
            await anyio.sleep(0.1)
        await anyio.sleep(GATHER_S)

    async def _captures_of(self, watch: LogWatch, came: Sequence[Occurrence]) -> None:
        """Another device's pictures come after their events, by the same log."""
        newest = max(o.t for o in came)
        until = anyio.current_time() + CAPTURED_S
        while anyio.current_time() < until and not any(t >= newest for t, _ in watch.captures):
            if watch.wall(newest) < time.time() - 2 * CAPTURED_S:
                return
            await anyio.sleep(0.2)

    def _message(self, watch: Watch, came: Sequence[Occurrence], lost: int) -> list[str | PILImage]:
        """Events as an agent gets them: each picture under its caption, the rest in words, then the context."""
        moments, rest = moments_of(came, PICTURED)
        out: list[str | PILImage] = []
        for moment in moments:
            out.append(_caption(watch, moment))
            picture = self._picture_of(watch, moment)
            if picture is not None:
                out.append(picture)
        last = [f"{watch.when(o.t)} {o.title}: {o.words}".rstrip(".") for o in rest[-WORDED:]]
        if len(rest) > WORDED:
            last.insert(0, f"Earlier: {in_kinds(rest[:-WORDED])}")
        if lost:
            last.insert(0, f"{lost:,} older ones were let go")
        context = [f"{watch.when(h.t)} {h.words}" for h in context_of(watch, came)]
        text = []
        if last:
            text.append("\n".join(["Also:" if moments else "What happened:", *last]))
        if context:
            text.append("\n".join(["Before that:", *context]))
        text.append(_in_view(watch))
        if moments and not any(isinstance(x, PILImage) for x in out):
            text.append(_no_pictures(watch))
        text.append(
            f"{watch.name} is over."
            if watch.over
            else f"monitor({watch.name!r}) waits for the next event."
        )
        return [*out, "\n".join(text)]

    def _picture_of(self, watch: Watch, moment: Sequence[Occurrence]) -> PILImage | None:
        """A moment with what the model saw drawn on it, the objects its events are about marked."""
        at = moment[-1].t
        if isinstance(watch, LogWatch):
            near = [(t, r) for t, r in list(watch.captures) if abs(t - at) <= CAPTURED_S]
            if not near:
                return None
            _, record = min(near, key=lambda x: abs(x[0] - at))
            with contextlib.suppress(PictographError, OSError, ValueError):
                return _downloaded(record)
            return None
        about = [o.track for o in moment if o.track is not None]
        picture = watch.album.at(at, near=2.0, about=about)
        return self._draw(watch, picture, size=_draw.SIZE, pick=about) if picture else None

    def _quiet(self, watch: Watch, monitor: Monitor, wait: float) -> str:
        """Nothing has happened: what it is watching for, and who is in view all the same."""
        if watch.over:
            return f"{self._status(watch)}\n{watch.name} is over, and nothing more happened."
        waited = f" in the last {lasting(min(wait, longest()))}" if wait else ""
        return (
            f"Nothing has happened{waited}. Watching for: {listed(monitor.titles)}.\n{self._status(watch)}\n"
            f"{_in_view(watch)}\nmonitor({watch.name!r}) goes on waiting."
        )

    # ----------------------------------------------------------------------------------------------------- its pictures

    def look(
        self,
        stream: Stream = None,
        at: Annotated[
            str | None,
            Field(
                description="A moment, as monitor writes it: 14:03:22, or 1:04 into a video file. Default: now."
            ),
        ] = None,
        track: Annotated[
            int | None, Field(description="One object by its number, close up: person #41 is 41.")
        ] = None,
        grid: Annotated[
            bool,
            Field(
                description="Draw a ruler: 0 to 1 across and down, to place a line or a zone by."
            ),
        ] = False,
        size: Annotated[int, Field(description="The longer side, in pixels, at most 1568.")] = 768,
    ) -> list[str | PILImage]:
        """See a stream: now, at a moment monitor told you of, or one object up close over its whole visit. What the
        model saw is drawn on the picture. A model is wrong sometimes: look before you act on it."""
        watch = self._desk.watch(stream)
        t = None
        if at is not None:
            t = watch.moment(at)
            if t is None:
                raise ToldError(
                    f"{at!r} is no time. Write a time as monitor does: {watch.when(watch.history.now)}."
                )
        if isinstance(watch, LogWatch):
            return self._captured(watch, t)
        if track is not None:
            return self._object(watch, track, t, size)
        if t is None:
            picture = _answered(watch)
            if picture is None:
                raise ToldError(f"{watch.name} has no picture yet ({watch.state}).")
        else:
            picture = watch.album.at(t, near=0.6) or watch.album.at(t, near=6.0)
            if picture is None:
                raise ToldError(_no_picture(watch, t))
        shown = self._draw(watch, picture, size=size, grid=grid)
        return [_seen_words(watch, picture, t), shown]

    def _object(
        self, watch: Watch, track: int, at: float | None, size: int
    ) -> list[str | PILImage]:
        """One object, close up: at a moment, or a strip of its visit."""
        span = watch.history.track_span(track)
        if span is None:
            raise ToldError(f"{watch.name} has seen nothing numbered {track}.")
        first, last = (at - 0.6, at + 0.6) if at is not None else span
        found = [
            (p, s)
            for p in watch.album.over(first, last, 400)
            for s in (p.scene.seen if p.scene is not None else ())
            if s.track == track and s.box is not None
        ]
        seen = f"in view from {watch.when(span[0])} to {watch.when(span[1])}"
        if not found:
            raise ToldError(
                f"#{track} was {seen}, and no picture of it is kept. {_no_picture(watch, last)}"
            )
        if at is not None or len(found) == 1:
            found = [min(found, key=lambda x: abs(x[0].t - (at if at is not None else last)))]
        else:
            most = min(STRIP, len(found))
            found = [found[round(i * (len(found) - 1) / (most - 1))] for i in range(most)]
        tiles = []
        for p, s in found:
            image = _draw.drawn(
                p.jpeg,
                p.scene.seen if p.scene is not None else (),
                size=size if len(found) == 1 else 384,
                places=watch.places.by_id.values(),
                colors=watch.colors,
                skeletons=watch.skeletons,
                crop=_draw.around(s.box or (0, 0, 1, 1)),
                pick=[track],
            )
            tiles.append((image, f"{watch.when(p.t)}, {s.confidence:.0%} sure"))
        words = f"{found[-1][1].name} #{track}, {seen} ({lasting(span[1] - span[0])})."
        if len(tiles) == 1:
            return [f"{words} This is {tiles[0][1]}.", tiles[0][0]]
        return [words, _draw.sheet(tiles, columns=3, size=1152)]

    def _draw(
        self,
        watch: Watch,
        picture: Picture,
        *,
        size: int,
        grid: bool = False,
        pick: Sequence[int] = (),
    ) -> PILImage:
        return _draw.drawn(
            picture.jpeg,
            picture.scene.seen if picture.scene is not None else (),
            size=size,
            places=watch.places.by_id.values(),
            colors=watch.colors,
            skeletons=watch.skeletons,
            grid=grid,
            pick=pick,
        )

    def _captured(self, watch: LogWatch, at: float | None) -> list[str | PILImage]:
        """A stream on another device sends no pictures but the ones it captures."""
        kept = [(t, r) for t, r in list(watch.captures) if r.capture is not None and r.capture.url]
        if not kept:
            raise ToldError(_no_pictures(watch))
        t, record = min(kept, key=lambda x: abs(x[0] - at)) if at is not None else kept[-1]
        taken = record.capture.trigger if record.capture is not None else None
        return [f"Captured {watch.when(t)} ({taken or 'by the stream'}).", _downloaded(record)]

    # --------------------------------------------------------------------------------------------------------- keeping

    def capture(
        self,
        dataset: Dataset,
        stream: Stream = None,
        when: Annotated[
            Literal["now", "passive", "active", "events", "unsure", "off"],
            Field(
                description="now: this moment, or the one named by at. The others go on by themselves until off: passive, "
                "a frame every so many seconds; active, the same while one of classes is in view; events, each line "
                "crossed and zone entered or left; unsure, what the model is under .5 sure of or takes for two classes."
            ),
        ] = "now",
        at: Annotated[
            str | None,
            Field(description="With now: a moment as monitor writes it: 14:03:22, or 1:04."),
        ] = None,
        classes: Annotated[
            list[str] | None, Field(description="With active: what to look for. Default: anything.")
        ] = None,
        every: Annotated[
            float, Field(ge=0.5, le=3600, description="At most one image in this many seconds.")
        ] = 5.0,
        most: Annotated[int, Field(ge=1, le=2000, description="Stop after this many images.")] = 50,
    ) -> str:
        """Save a stream's frames to a dataset with what the model saw as draft labels, to correct and train on. unsure
        collects what the model gets wrong. The frames are uploaded to the organization."""
        watch = self._desk.watch(stream)
        if isinstance(watch, LogWatch):
            raise ToldError(
                f"{watch.name} runs on another device, which keeps the pictures: turn on captures there in Pictograph."
            )
        if when == "off":
            ended = self._end_saving(watch.name)
            return (
                f"{watch.name} saves no more.{ended}" if ended else f"{watch.name} saved nothing."
            )
        row = self._desk.client.datasets.get(dataset)
        if when == "now":
            t = watch.moment(at) if at is not None else None
            if at is not None and t is None:
                raise ToldError(
                    f"{at!r} is no time. Write a time as monitor does: {watch.when(watch.history.now)}."
                )
            picture = _answered(watch) if t is None else watch.album.at(t, near=1.0)
            if picture is None:
                raise ToldError(_no_picture(watch, t if t is not None else watch.history.now))
            path = _Keeper(self._desk, watch, row, "now", 0, 1).save(picture)
            drafts = len(picture.scene.seen) if picture.scene is not None else 0
            return f"Saved {watch.when(picture.t)} to {row.name} as {path}, with {count(drafts, 'draft label')}."
        self._end_saving(watch.name)
        keeper = self._keepers[watch.name] = _Keeper(
            self._desk, watch, row, when, every, most, classes or ()
        )
        keeper.start()
        said = {
            "passive": "frames",
            "active": f"frames with {listed(classes) if classes else 'anything'} in view",
            "events": "what happens at the lines and zones",
            "unsure": "frames the model is unsure of",
        }[when]
        return (
            f"{watch.name} saves {said} to {row.name}: at most one image every {every:g} s, up to {most:,}. "
            f"when='off' ends it. dataset_look({row.name!r}) shows what was saved."
        )

    # -------------------------------------------------------------------------------------------------------- stopping

    def stop(
        self,
        name: Annotated[
            str | None,
            Field(
                description="A stream, a cloud deployment, or a job such as train-1a2b3c4d. Default: the stream open."
            ),
        ] = None,
        delete: Annotated[
            bool, Field(description="Delete the deployment instead of pausing it.")
        ] = False,
    ) -> str:
        """End a stream, pause a cloud deployment, or cancel a job."""
        streams = {n.lower(): n for n in self._desk.watches}
        if name is None or name.lower() in streams:
            watch = self._desk.watch(name)
            saved = self._end_saving(watch.name)
            runs = watch.state == "running"
            self._desk.drop(watch.name)
            monitor = self._monitors.pop(watch.name, None)
            if monitor is not None:
                monitor.off()
            if isinstance(watch, LogWatch):
                on = " Whatever runs the model goes on." if runs else ""
                return f"Stopped following {watch.name}.{on}"
            return f"Stopped {watch.name} after {lasting(watch.history.now)}.{saved}"
        self._desk.may_write(f"stopping {name}")
        kind, _, short = name.rpartition("-")
        if kind and len(short) == 8 and all(c in "0123456789abcdef" for c in short):
            return self._models.cancel(name)
        said = self._models.pause(name, delete=delete)
        if said is not None:
            return said
        for run in ("deployment", "workflow"):
            with contextlib.suppress(NotFoundError, LocalInputError):
                here = self._desk.home.bundle(run, name).name
                return (
                    f"Nothing is running {here}. The copy on this device stays until "
                    f"`pictograph local {run}s delete {here}` removes it."
                )
        raise ToldError(
            f"Nothing is named {name!r}. overview() lists what there is, jobs() what is running."
        )

    def _end_saving(self, name: str) -> str:
        """A stream's capture ended, and what it had saved, as a sentence; nothing when it had none."""
        keeper = self._keepers.pop(name, None)
        if keeper is None:
            return ""
        keeper.close()
        return f" Saved {count(keeper.saved, 'image')} to {keeper.dataset}."

    def _status(self, watch: Watch) -> str:
        """How a stream runs, in one line: its state, its rate, what it saves, and the time there."""
        parts = [watch.state]
        rate = watch.stats.get("results_per_second") or watch.stats.get("fps")
        if isinstance(rate, int | float) and watch.state == "running":
            parts.append(f"{rate:.0f} results a second")
        if watch.stats.get("slowed"):
            parts.append("slowed by heat")
        if watch.error:
            parts.append(watch.error)
        keeper = self._keepers.get(watch.name)
        if keeper is not None:
            parts.append(keeper.words)
        now = watch.when(watch.history.now)
        time_there = now if watch.live else f"{now} into it"
        return f"{watch.name} on {source_words(watch.source)}: {', '.join(parts)}, {time_there}."


class _Keeper:
    """Saves a stream's frames to a dataset by a rule, one after another on its own thread: the stream never waits."""

    def __init__(
        self,
        desk: Desk,
        watch: Watch,
        dataset: Any,
        when: str,
        every: float,
        most: int,
        classes: Sequence[str] = (),
    ) -> None:
        self._desk, self._watch, self._row = desk, watch, dataset
        self._when, self._every, self._most = when, every, most
        self._only = frozenset(c.lower() for c in classes)
        self.dataset = dataset.name
        self.saved = 0
        self.error: str | None = None
        self._last = float("-inf")
        self._queue: queue.Queue[float | None] = queue.Queue()
        self._closed = threading.Event()
        self._thread: threading.Thread | None = None
        self._known = {c.name for c in dataset.classes}

    @property
    def words(self) -> str:
        failed = f", the last failed: {self.error}" if self.error else ""
        return f"saved {self.saved:,} of {self._most:,} to {self.dataset}{failed}"

    def start(self) -> None:
        self._watch.on_happening.append(self._heard)
        self._watch.on_scene.append(self._scene)
        self._thread = threading.Thread(
            target=self._work, name="pictograph-mcp-capture", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        """No more after the one being saved."""
        self._closed.set()
        self._queue.put(None)
        with contextlib.suppress(ValueError):
            self._watch.on_happening.remove(self._heard)
        with contextlib.suppress(ValueError):
            self._watch.on_scene.remove(self._scene)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=10)

    def _heard(self, what: Happening) -> None:
        if (self._when == "events" and what.kind in AT_PLACES) or (
            self._when == "unsure" and what.kind == "mixed"
        ):
            self._want(what.t)

    def _scene(self, scene: Scene) -> None:
        names = {s.name.lower() for s in scene.seen}
        if (
            self._when == "passive"
            or (self._when == "active" and (names & self._only if self._only else names))
            or (self._when == "unsure" and any(s.confidence < UNSURE for s in scene.seen))
        ):
            self._want(scene.t)

    def _want(self, t: float) -> None:
        if t - self._last >= self._every:
            self._last = t
            self._queue.put(t)

    def _work(self) -> None:
        while not self._closed.is_set() and self.saved < self._most:
            t = self._queue.get()
            if t is None or self._closed.is_set():
                break
            time.sleep(0.3)  # its picture comes after its answer
            picture = self._watch.album.at(t, near=1.0)
            if picture is None:
                continue
            try:
                self.save(picture)
                self.error = None
            except (PictographError, ToldError, OSError) as e:
                self.error = str(e)
        self.close()

    def save(self, picture: Picture) -> str:
        """One frame into the dataset, what was seen on it as drafts; its path there."""
        from pictograph.models.annotation import BBoxAnnotation
        from pictograph.models.common import BoundingBox

        client = self._desk.client
        at = dt.datetime.fromtimestamp(self._watch.wall(picture.t), dt.timezone.utc)
        name = f"{'_'.join(self._watch.name.split())}-{at:%Y%m%dT%H%M%S}{at.microsecond // 1000:03d}Z.jpg"
        seen = [
            s
            for s in (picture.scene.seen if picture.scene is not None else ())
            if s.box is not None
        ]
        new = sorted({s.name for s in seen} - self._known)
        if new:
            self._desk.with_classes(self.dataset, [(n, "bbox") for n in new])
            self._known.update(new)
        w, h = picture.width, picture.height
        drafts = [
            BBoxAnnotation(
                name=s.name,
                confidence=min(0.999, s.confidence),
                bounding_box=BoundingBox(x=b[0] * w, y=b[1] * h, w=b[2] * w, h=b[3] * h),
            )
            for s in seen
            if (b := s.box) is not None and b[2] > 0 and b[3] > 0
        ]
        with tempfile.TemporaryDirectory(prefix="pictograph-mcp-") as folder:
            file = Path(folder) / name
            file.write_bytes(picture.jpeg)
            done = client.images.bulk_upload(
                self.dataset, file_paths=[file], directory="/captures", annotations=[drafts]
            )
        if not done.succeeded:
            raise ToldError(f"{name} was not saved: {done.failed[0].error}")
        self.saved += 1
        self._desk.changed(self.dataset)
        return done.succeeded[0].path


# --------------------------------------------------------------------------------------------------------- in words


def _caption(watch: Watch, moment: Sequence[Occurrence]) -> str:
    """A moment's events, by their type: each one's title and time, then what it was."""
    lines = []
    for title in dict.fromkeys(o.title for o in moment):
        these = [o for o in moment if o.title == title]
        lines.append(f"{title}, {watch.when(these[-1].t)}")
        lines += [f"{o.words}." for o in these[:AT_ONCE]]
        if len(these) > AT_ONCE:
            lines.append(f"And {len(these) - AT_ONCE} more.")
    return "\n".join(lines)


def _in_view(watch: Watch) -> str:
    """Who is in view now, and what each line and zone counts. A followed log nothing has run yet has seen nothing: that is
    not an empty view."""
    if isinstance(watch, LogWatch) and watch.state == "listening":
        return f"Nothing is running {watch.name} yet."
    counts = [f"{name}: {n}" for name, n in watch.history.tallies.items()]
    return ". ".join([f"In view now: {watch.history.in_view()}", *counts]) + "."


def _answered(watch: Watch) -> Picture | None:
    """The newest picture whose answer is known; the newest of all when none is."""
    newest = watch.album.newest()
    if newest is None or newest.scene is not None:
        return newest
    return next(
        (p for p in reversed(watch.album.over(newest.t - 2, newest.t, 60)) if p.scene is not None),
        newest,
    )


def _seen_words(watch: Watch, picture: Picture, at: float | None) -> str:
    """What a picture shows, in one line: when it is, and who is on it by their numbers."""
    when = watch.when(picture.t)
    if at is not None and when != watch.when(at):
        when += f", the nearest kept to {watch.when(at)}"
    seen = picture.scene.seen if picture.scene is not None else ()
    who = [s.name if s.track is None else f"{s.name} #{s.track}" for s in seen]
    return f"{when}. {listed(who, 20) or 'Nothing seen'}."


def _no_picture(watch: Watch, at: float) -> str:
    span = watch.album.span
    if span is None:
        return f"{watch.name} has no pictures yet."
    return (
        f"No picture is kept near {watch.when(at)}: they go from {watch.when(span[0])} to {watch.when(span[1])}, "
        "sparser the older."
    )


def _no_pictures(watch: Watch) -> str:
    """Why an event on another device came without one."""
    if not isinstance(watch, LogWatch):
        return "No picture was kept."
    return (
        f"{watch.name} runs on another device, which sends only the pictures it captures: turn on Event capture, Passive "
        "capture or Active capture in Pictograph."
    )


def _downloaded(record: LogRecord) -> PILImage:
    """A captured picture, made small enough to look at."""
    from PIL import Image as PILImages

    assert record.capture is not None  # noqa: S101 - the record is a capture's
    with tempfile.TemporaryDirectory(prefix="pictograph-mcp-") as folder:
        path = record.capture.download(Path(folder) / "capture.jpg")
        with PILImages.open(path) as opened:
            image: PILImage = opened.convert("RGB")
    image.thumbnail((_draw.SIZE, _draw.SIZE))
    return image


def _until(ready: Callable[[], bool], seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if ready():
            return True
        time.sleep(0.05)
    return ready()


__all__ = ["LiveTools"]
