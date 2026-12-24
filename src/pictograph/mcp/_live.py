"""The tools for live video: start a stream, read what happens, look at any moment of it, keep what is worth labeling."""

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
from pictograph.local._errors import LocalInputError
from pictograph.mcp import _draw
from pictograph.mcp._data import Dataset
from pictograph.mcp._desk import Desk, ToldError
from pictograph.mcp._device import engine_to_come
from pictograph.mcp._feed import Asked, Digest, Line, Scene, band, cell, word
from pictograph.mcp._patience import LONGEST_S, WAIT_S, patient, say
from pictograph.mcp._say import clock, count, lasting, source_words
from pictograph.mcp._watch import LocalWatch, LogWatch, Watch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pictograph.local._bundle import Bundle
    from pictograph.mcp._album import Picture
    from pictograph.mcp._models import ModelTools
    from pictograph.models.live_log import LogRecord

Stream = Annotated[
    str | None, Field(description="A stream, by its deployment's name. Default: the only one open.")
]
#: How long a stream's first answer is waited for, and how much of the stream it tells.
START_S = 30.0
SETTLED_S = 1.0
#: After something an agent waited for, how long the rest of it is let come in.
GATHER_S = 1.5
#: Pictures of one object over its visit.
STRIP = 6
#: A model is unsure of an object it gives less than this.
UNSURE = 0.5
Kind = Literal["appeared", "left", "moved", "event", "flicker", "state", "note"]


def _starting(name: str) -> str:
    """What a run's start goes by among the desk's long steps."""
    return f"start:{name.lower()}"


class LiveTools:
    def __init__(self, desk: Desk, models: ModelTools) -> None:
        self._desk = desk
        self._models = models
        self._keepers: dict[str, _Keeper] = {}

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
                "(played once). Leave it out to follow a deployment that already runs somewhere else."
            ),
        ] = None,
        confidence: Annotated[
            float | None, Field(gt=0, lt=1, description="How sure it must be of an object.")
        ] = None,
        show: Annotated[
            bool, Field(description="Also open the live picture in the person's browser.")
        ] = False,
    ) -> list[str | PILImage]:
        """Watch live video with a model, on this device: free, and the video stays here; you get the pictures you look
        at. Answers with what it sees first. Then events says what happens and look shows any moment. A camera that
        drops is opened again. The same name with another source switches to it."""
        if source is None:
            return self._follow(name)
        from pictograph.local._bundle import check_source

        source = check_source(source) or source
        watch, same = self._desk.watches.get(name), False
        if (
            isinstance(watch, LocalWatch)
            and watch.loaded
            and not self._desk.is_doing(_starting(name))
        ):
            # Asked for twice, a camera is the stream there is, down for now or not: its counts and its objects go on.
            same = watch.goes_on(source)
            if not same:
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
                f"events({watch.name!r}, wait=30) waits for it."
            ]
        if watch.state == "failed":
            self._desk.drop(watch.name)  # its engine would try a camera again for ever
            raise ToldError(f"{watch.name} could not watch {words}: {watch.error}")
        # A first frame says little: its tracks begin on the second, and what flickers is not believed yet.
        _until(lambda: watch.feed.now >= watch.began[1] + SETTLED_S or watch.over, 2 * SETTLED_S)
        since = watch.read_to if same else watch.began[0]
        return self._now(watch, f"Watching {words} with {watch.name}.", since)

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
        return watch.start()

    def again(self, name: str) -> str | None:
        """A stream started over with its deployment's new version (its lines moved), on the source it had."""
        watch = self._desk.watches.get(name)
        if not isinstance(watch, LocalWatch) or watch.over:
            return None
        source = watch.source
        self._desk.drop(name)
        self._run(self._bundle(name), source, None).wait_ready(START_S)
        return (
            f"Its stream goes on with them, on {source_words(source)}: look({name!r}) shows them."
        )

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

            watch = LogWatch(title, run="log", records=records).start()
            self._desk.keep(watch)
            if not _until(lambda: watch.feed.cursor > 0 or watch.over, 5.0):
                return [
                    f"Following {title}: nothing is running it right now. events({title!r}, wait=50) waits for it to start."
                ]
        return self._now(watch, f"Following {watch.name}.", watch.read_to)

    def _now(self, watch: Watch, said: str, since: int) -> list[str | PILImage]:
        """A stream as it is: how it runs, what it has seen since, and its picture."""
        digest = watch.feed.read(since, max_tokens=250)
        watch.read_to = digest.cursor
        out: list[str | PILImage] = [f"{said}\n{self._status(watch)}\n{_told(watch, digest)}"]
        picture = _answered(watch)
        if picture is not None:
            out.append(self._draw(watch, picture, size=512))
        return out

    # ------------------------------------------------------------------------------------------------------- its events

    async def events(
        self,
        stream: Stream = None,
        since: Annotated[
            int | None,
            Field(
                ge=0,
                description="A cursor from an earlier answer. Default: where your last read ended.",
            ),
        ] = None,
        wait: Annotated[
            float,
            Field(
                ge=0,
                le=LONGEST_S,
                description="Up to this many seconds for something new to happen.",
            ),
        ] = 0,
        classes: Annotated[list[str] | None, Field(description="Only these classes.")] = None,
        kinds: Annotated[
            list[Kind] | None,
            Field(
                description="['event']: only lines crossed, zones entered or left. Default: all but moved."
            ),
        ] = None,
        places: Annotated[
            list[str] | None,
            Field(description="Only at these lines and zones: ['line.gate']."),
        ] = None,
        max_tokens: Annotated[int, Field(ge=100, le=8000)] = 800,
    ) -> str:
        """What happened on a stream since you last asked, one short line each, then what is in view now. What does not
        fit max_tokens is merged into counts. With wait it answers when something happens."""
        watch = self._desk.watch(stream)
        start = watch.read_to if since is None else since
        asked = Asked(classes=classes, kinds=kinds, places=self._desk.places(watch, places or ()))
        if wait:
            most = LONGEST_S if patient.get() else WAIT_S
            await self._something(watch, start, min(wait, most), asked)
        digest = watch.feed.read(start, max_tokens=max_tokens, **asked)
        if since is None:
            watch.read_to = digest.cursor
        head = f"{self._status(watch)} next since={digest.cursor}"
        if digest.missed:
            head += f"\n({digest.missed:,} older lines are gone)"
        return f"{head}\n{_told(watch, digest)}"

    async def _something(
        self,
        watch: Watch,
        since: int,
        wait: float,
        asked: Asked,
    ) -> None:
        until = anyio.current_time() + wait
        while anyio.current_time() < until:
            if watch.feed.first_after(since, **asked) is not None:
                await anyio.sleep(min(GATHER_S, max(0.0, until - anyio.current_time())))
                return
            if watch.over:
                return
            say(f"{self._status(watch)} nothing new yet")
            await anyio.sleep(0.1)

    # ----------------------------------------------------------------------------------------------------- its pictures

    def look(
        self,
        stream: Stream = None,
        at: Annotated[
            float | None,
            Field(description="A moment, as events writes it (12.4 for @12.4). Default: now."),
        ] = None,
        track: Annotated[
            int | None, Field(description="One object by its number, close up: person#41 is 41.")
        ] = None,
        grid: Annotated[
            bool,
            Field(
                description="Draw the cells events names (A1 top left to H8), and where 0.25, 0.5 are."
            ),
        ] = False,
        size: Annotated[int, Field(description="The longer side, in pixels, at most 1568.")] = 768,
    ) -> list[str | PILImage]:
        """See a stream: now, at a moment events named, or one object up close over its whole visit. What the model saw
        is drawn on it. Use it to check what events says before acting on it."""
        watch = self._desk.watch(stream)
        if isinstance(watch, LogWatch):
            return self._captured(watch, at)
        if track is not None:
            return self._object(watch, track, at, size)
        if at is None:
            picture = _answered(watch)
            if picture is None:
                raise ToldError(f"{watch.name} has no picture yet ({watch.state}).")
        else:
            picture = watch.album.at(at)
            if picture is None:
                picture = watch.album.at(at, near=6.0)
                if picture is None:
                    raise ToldError(_no_picture(watch, at))
        shown = self._draw(watch, picture, size=size, grid=grid)
        words = _seen_words(watch, picture, at)
        return [words, shown]

    def _object(
        self, watch: Watch, track: int, at: float | None, size: int
    ) -> list[str | PILImage]:
        """One object, close up: at a moment, or a strip of its visit."""
        span = watch.feed.track_span(track)
        if span is None:
            raise ToldError(f"{watch.name} has seen nothing numbered {track}.")
        first, last = (at, at) if at is not None else span
        found = [
            (p, s)
            for p in watch.album.over(
                first - 0.4 * (at is not None), last + 0.4 * (at is not None), 400
            )
            for s in (p.scene.seen if p.scene is not None else ())
            if s.track == track and s.box is not None
        ]
        if not found:
            raise ToldError(
                f"#{track} was in view @{span[0]:.1f}-{span[1]:.1f}, and no picture of it is kept. {_no_picture(watch, last)}"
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
                pick=track,
            )
            where = cell(
                (s.box or (0, 0, 0, 0))[0] + (s.box or (0, 0, 0, 0))[2] / 2,
                (s.box or (0, 0, 0, 0))[1] + (s.box or (0, 0, 0, 0))[3] / 2,
            )
            tiles.append((image, f"@{p.t:.1f} {where} {band(s.confidence)}"))
        name = word(found[-1][1].name)
        words = (
            f"{name}#{track}, in view @{span[0]:.1f}-{span[1]:.1f} ({lasting(span[1] - span[0])})."
        )
        if len(tiles) == 1:
            return [f"{words} This is {tiles[0][1]}.", tiles[0][0]]
        return [words, _draw.sheet(tiles, columns=3, size=1152)]

    def _draw(self, watch: Watch, picture: Picture, *, size: int, grid: bool = False) -> PILImage:
        return _draw.drawn(
            picture.jpeg,
            picture.scene.seen if picture.scene is not None else (),
            size=size,
            places=watch.places.by_id.values(),
            colors=watch.colors,
            skeletons=watch.skeletons,
            grid=grid,
        )

    def _captured(self, watch: LogWatch, at: float | None) -> list[str | PILImage]:
        """A stream on another device sends no pictures but the ones it captures."""
        from PIL import Image as PILImages

        kept = [(t, r) for t, r in list(watch.captures) if r.capture is not None and r.capture.url]
        if not kept:
            raise ToldError(
                f"{watch.name} runs on another device, which keeps its pictures. It has captured none yet: a capture on "
                "one of its events, set in Pictograph, brings one here."
            )
        t, record = min(kept, key=lambda x: abs(x[0] - at)) if at is not None else kept[-1]
        assert record.capture is not None  # noqa: S101 - kept above
        with tempfile.TemporaryDirectory(prefix="pictograph-mcp-") as folder:
            path = record.capture.download(Path(folder) / "capture.jpg")
            with PILImages.open(path) as opened:
                image = opened.convert("RGB")
        image.thumbnail((_draw.SIZE, _draw.SIZE))
        return [f"Captured @{t:.1f} ({record.capture.trigger or 'by its stream'}).", image]

    # --------------------------------------------------------------------------------------------------------- keeping

    def capture(
        self,
        dataset: Dataset,
        stream: Stream = None,
        when: Annotated[
            Literal["now", "events", "unsure", "flicker", "always", "off"],
            Field(
                description="now: this moment, or the one named by at. The others go on by themselves until off: events, "
                "each line crossed or zone entered; unsure, objects the model is under .5 sure of; flicker, one object "
                "taken for two; always, one every so often."
            ),
        ] = "now",
        at: Annotated[float | None, Field(description="With now: a moment events named.")] = None,
        every: Annotated[
            float, Field(ge=0.5, le=3600, description="At most one image in this many seconds.")
        ] = 5.0,
        most: Annotated[int, Field(ge=1, le=2000, description="Stop after this many images.")] = 50,
    ) -> str:
        """Save a stream's frames to a dataset with what the model saw as draft labels, to correct and train on. Use
        unsure and flicker to collect what the model gets wrong. The frames are uploaded to the organization."""
        watch = self._desk.watch(stream)
        if isinstance(watch, LogWatch):
            raise ToldError(
                f"{watch.name} runs on another device, which keeps its pictures: set its capture in Pictograph."
            )
        if when == "off":
            ended = self._end_saving(watch.name)
            return (
                f"{watch.name} saves no more.{ended}" if ended else f"{watch.name} saved nothing."
            )
        row = self._desk.client.datasets.get(dataset)
        if when == "now":
            picture = _answered(watch) if at is None else watch.album.at(at, near=1.0)
            if picture is None:
                raise ToldError(_no_picture(watch, at if at is not None else watch.feed.now))
            path = _Keeper(self._desk, watch, row, "now", 0, 1).save(picture)
            drafts = len(picture.scene.seen) if picture.scene is not None else 0
            return f"Saved @{picture.t:.1f} to {row.name} as {path}, with {count(drafts, 'draft label')}."
        self._end_saving(watch.name)
        keeper = self._keepers[watch.name] = _Keeper(self._desk, watch, row, when, every, most)
        keeper.start()
        said = {
            "events": "its events",
            "unsure": "frames with something it is under .5 sure of",
            "flicker": "frames where it takes one object for two",
            "always": "frames",
        }[when]
        return (
            f"{watch.name} saves {said} to {row.name}: at most one image every {every:g} s, up to {most:,}. "
            f"when='off' ends it. dataset_look({row.name!r}) shows what it saved."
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
            if isinstance(watch, LogWatch):
                on = " Whatever runs it goes on." if runs else ""
                return f"Stopped following {watch.name}.{on}"
            return f"Stopped {watch.name} after {lasting(watch.feed.now)}.{saved}"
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
                    f"Nothing is running {here}. It stays on this device; "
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
        return f" It saved {count(keeper.saved, 'image')} to {keeper.dataset}."

    def _status(self, watch: Watch) -> str:
        """How a stream runs, in one line: its state, its rate, what it saves, and the clock's time at @0."""
        parts = [watch.state]
        rate = watch.stats.get("results_per_second") or watch.stats.get("fps")
        if isinstance(rate, int | float) and watch.state == "running":
            parts.append(f"{rate:.0f} results/s")
        if watch.stats.get("slowed"):
            parts.append("slowed by heat")
        if watch.error:
            parts.append(watch.error)
        keeper = self._keepers.get(watch.name)
        if keeper is not None:
            parts.append(keeper.words)
        where = f"{word(watch.name)} on {source_words(watch.source)}"
        return f"[{where}: {', '.join(parts)}; @0 is {clock(watch.wall(0))}]"


class _Keeper:
    """Saves a stream's frames to a dataset by a rule, one after another on its own thread: the stream never waits."""

    def __init__(
        self, desk: Desk, watch: Watch, dataset: Any, when: str, every: float, most: int
    ) -> None:
        self._desk, self._watch, self._row = desk, watch, dataset
        self._when, self._every, self._most = when, every, most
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
        self._watch.on_line.append(self._line)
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
            self._watch.on_line.remove(self._line)
        with contextlib.suppress(ValueError):
            self._watch.on_scene.remove(self._scene)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=10)

    def _line(self, line: Line) -> None:
        if (self._when == "events" and line.kind == "event") or (
            self._when == "flicker" and line.kind == "flicker"
        ):
            self._want(line.t)

    def _scene(self, scene: Scene) -> None:
        if self._when == "always" or (
            self._when == "unsure" and any(s.confidence < UNSURE for s in scene.seen)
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
        name = f"{word(self._watch.name)}-{at:%Y%m%dT%H%M%S}{at.microsecond // 1000:03d}Z.jpg"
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


def _told(watch: Watch, digest: Digest) -> str:
    """What a read says. A followed log nothing has run yet has seen nothing: not an empty view."""
    if isinstance(watch, LogWatch) and watch.state == "listening":
        return f"Nothing is running {watch.name} yet."
    return digest.text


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
    """What a picture shows, in one line: when it is, and who is on it."""
    out = [f"@{picture.t:.1f} ({clock(watch.wall(picture.t))})"]
    if at is not None and abs(picture.t - at) > 0.35:
        out[0] += f", the nearest kept to @{at:.1f}"
    who: dict[str, list[str]] = {}
    for seen in picture.scene.seen if picture.scene is not None else ():
        who.setdefault(word(seen.name), []).append("" if seen.track is None else f" #{seen.track}")
    said = [f"{name}:{len(tracks)}{''.join(tracks)}" for name, tracks in who.items()]
    return ": ".join([*out, "; ".join(said) or "nothing seen"])


def _no_picture(watch: Watch, at: float) -> str:
    span = watch.album.span
    if span is None:
        return f"{watch.name} has no pictures yet."
    return f"No picture is kept near @{at:.1f}: they go from @{span[0]:.1f} to @{span[1]:.1f}, sparser the older."


def _until(ready: Callable[[], bool], seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if ready():
            return True
        time.sleep(0.05)
    return ready()


__all__ = ["LiveTools"]
