"""The tools for models: training one, finding out how good it is, putting it to work, and following what takes time."""

from __future__ import annotations

import contextlib
import json
import math
import shlex
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import anyio
from PIL.Image import Image as PILImage
from pydantic import BaseModel, ConfigDict, Field

from pictograph.exceptions import NotFoundError, PictographError
from pictograph.mcp import _draw
from pictograph.mcp._data import MOST_CLASSES, Dataset, _model_row
from pictograph.mcp._desk import DOWN, Desk, GoingError, ToldError, attempt
from pictograph.mcp._device import engine_to_come
from pictograph.mcp._history import Seen
from pictograph.mcp._money import Plan, Started
from pictograph.mcp._patience import longest, patient, say
from pictograph.mcp._say import count, lasting, listed, score, usd
from pictograph.mcp._scenes import seen_of

if TYPE_CHECKING:
    from collections.abc import Callable

    from pictograph.local._bundle import Bundle
    from pictograph.models.job import Job
    from pictograph.models.training import TrainingQuote

Model = Annotated[str, Field(description="A model, by name; a public one as explore names it.")]

#: What each kind of task trains: the recommended family, then the one that stands in where a platform does not offer it.
_PIPELINES = {
    "detect": ("kestrl_detection", "rfdetr_detection"),
    "segment": ("kestrl_segmentation", "rfdetr_segmentation"),
    "classify": ("classification",),
    "pose": ("rfdetr_keypoint",),
    "read": ("parseq",),
}
#: The tasks a dataset's labels can teach, the most drawn first.
_TAUGHT = {"bbox": "detect", "polygon": "segment", "keypoint": "pose", "tag": "classify"}
#: What a workflow's drawing is measured in: fractions of the picture, by a thousand.
FRAME = 1000
#: How long after asking about a job it is asked about again, at first.
PAUSE_S = 2.0
#: What is drawn on an evaluation's worst images.
MISSED, WRONG, RIGHT = "#ef4444", "#f59e0b", "#22c55e"

Point = tuple[float, float]


class NewLine(BaseModel):
    """A line to count crossings of. Points are 0 to 1 of the picture, from its top left."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="The line's name in events, such as 'gate'.")
    start: Point
    end: Point
    classes: list[str] = Field(default_factory=list, description="Only these; empty: everything.")


class NewZone(BaseModel):
    """An area to know who is in. Points are 0 to 1 of the picture, from its top left."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="The zone's name in events, such as 'door'.")
    points: list[Point] = Field(description="The zone's corners in order; two make a box.")
    classes: list[str] = Field(default_factory=list, description="Only these; empty: everything.")
    stay: float | None = Field(
        default=None, description="Also say when something has stayed this many seconds."
    )


class ModelTools:
    def __init__(self, desk: Desk) -> None:
        self._desk = desk
        #: What brings each name to this device, from its first call until it may run here.
        self._bringing: dict[str, Callable[[], Bundle]] = {}
        #: Starts an open stream over once its deployment has changed (the live tools').
        self.watch_again: Callable[[str], str | None] = lambda _name: None

    # ------------------------------------------------------------------------------------------------------ training

    def train(
        self,
        dataset: Dataset,
        classes: Annotated[
            list[str] | None,
            Field(
                description="Only these classes. Default: every labeled one. Where outlines overlap, the later class "
                "is on top: a part after the thing it lies on."
            ),
        ] = None,
        task: Annotated[
            Literal["detect", "segment", "classify", "pose", "read"] | None,
            Field(
                description="Default: from how the dataset is labeled. read learns the text in the images, their captions."
            ),
        ] = None,
        size: Annotated[
            Literal["nano", "small", "medium", "large"] | None,
            Field(description="nano is the fastest to train and to run. Default: medium."),
        ] = None,
        epochs: Annotated[
            int | None,
            Field(ge=1, le=300, description="Leave out: the default is tuned for the model."),
        ] = None,
        name: Annotated[str | None, Field(description="What to call the model.")] = None,
        reviewed: Annotated[bool, Field(description="Only on images a review accepted.")] = False,
        normal_tag: Annotated[
            str | None,
            Field(
                description="Instead, train an anomaly detector on the images with this tag: it learns what normal looks "
                "like and flags the rest."
            ),
        ] = None,
    ) -> Plan:
        """Train a model on a dataset's labels, on a cloud GPU. Paid by the minute, only if it succeeds. Look at the
        labels first: a model learns their mistakes."""
        client = self._desk.client
        about = client.datasets.insights(dataset)
        labeled = [n for n, k in about.class_annotation_counts.items() if k]
        if normal_tag is not None:
            pipeline = "patchcore"
        else:
            pipeline = self._offered(
                _PIPELINES[
                    task or _task_of(dataset, about.type_counts, labeled, about.captions.images)
                ]
            )
            if pipeline == "parseq" and classes:
                raise ToldError("A model that reads text has no classes: leave classes out.")
            if pipeline != "parseq" and classes is None and len(labeled) > MOST_CLASSES:
                raise ToldError(
                    f"{dataset} has {len(labeled)} labeled classes; a model learns up to {MOST_CLASSES} well. Name the "
                    f"ones this task needs with classes=[...]. The most labeled: "
                    f"{listed(sorted(labeled, key=lambda n: -about.class_annotation_counts[n]), 18)}."
                )
        config: dict[str, Any] = {}
        if size is not None and pipeline in (*_PIPELINES["detect"], *_PIPELINES["segment"]):
            config["model_size"] = size
        if epochs is not None:
            config["epochs"] = epochs
        if classes:
            config["classes"] = list(dict.fromkeys(classes))
        if normal_tag is not None:
            config["normal_tag"] = normal_tag
        export = self._desk.snapshot(dataset, reviewed=reviewed)
        quote = client.training.quote(dataset, export, pipeline_type=pipeline, config=config)  # type: ignore[arg-type]
        title = name or f"{dataset}{f' {size}' if size else ''}"
        what = f"Train {title}: {_run_words(quote)}"
        guess = quote.estimate
        most = (guess.high_minutes or guess.minutes) * guess.micro_usd_per_minute

        def start() -> Started:
            run = client.training.create(
                dataset,
                export,
                pipeline_type=pipeline,  # type: ignore[arg-type]
                name=title,
                config=config,
                wait=False,
            )
            self._desk.made_from(dataset, export)
            handle = self._desk.handle("training", run.id)
            return Started(
                run.id,
                f"Training {title}: {handle}, about {lasting(guess.minutes * 60)}. wait({handle!r}) tells you when training "
                f"is done and how good the model is.",
            )

        return Plan(
            what,
            guess.total_micro_usd,
            max(most, guess.total_micro_usd),
            start,
            blocked=None if quote.can_start else " ".join(b.message for b in quote.blocking),
        )

    def _offered(self, pipelines: tuple[str, ...]) -> str:
        """The first of ``pipelines`` this platform trains: its augmentation profiles name each one it offers (an
        instance of one's own may have KESTRL closed)."""
        if len(pipelines) == 1:
            return pipelines[0]
        offered = self._desk.client.training.augmentation_profiles().profiles
        return next((p for p in pipelines if p in offered), pipelines[-1])

    # ---------------------------------------------------------------------------------------------------- evaluating

    def evaluate(
        self,
        model: Model,
        dataset: Annotated[
            str | None,
            Field(
                description="Labeled images to test the model on. Default: say what is already known, free."
            ),
        ] = None,
        confidence: Annotated[
            float, Field(gt=0, lt=1, description="Count only finds at least this sure.")
        ] = 0.5,
        reviewed: Annotated[bool, Field(description="Only on images a review accepted.")] = False,
    ) -> Plan | str | list[str | PILImage]:
        """How good a model is: its scores class by class, and the images it gets most wrong. Test a model on images
        it was not trained on. Paid by the GPU second, a few cents."""
        client = self._desk.client
        if dataset is None:
            return self._known(model)
        row = client.models.get(model)
        export = self._desk.snapshot(dataset, reviewed=reviewed)
        images = client.exports.get(dataset, export).image_count or 0
        rate = next(
            (
                g.cost_per_hour_micro_usd
                for g in client.model_evaluations.compute_options().gpus
                if g.gpu == "t4"
            ),
            1_080_000,
        )
        # Half a minute of the GPU's own wind-down, and some 20 images a second (measured: 310 in 13 s).
        likely = round(rate / 3600 * (30 + images * 0.05))

        def start() -> Started:
            made = client.model_evaluations.create(
                row.name, dataset=dataset, export=export, confidence_threshold=confidence
            )
            self._desk.made_from(dataset, export)
            handle = self._desk.handle("evaluation", made.id)
            return Started(
                made.id,
                f"Testing {row.name} on {count(images, 'image')} of {dataset}: {handle}. wait({handle!r}) gives the "
                "scores and the worst images.",
            )

        what = f"Test {row.name} on {count(images, 'image')} of {dataset}"
        if any(m.name == row.name for m in client.models.list(dataset=dataset, limit=100)):
            what += ", which the model was trained on (the score there flatters)"
        return Plan(what, likely, likely * 4, start)

    def _known(self, model: str) -> str | list[str | PILImage]:
        client = self._desk.client
        row = client.models.get(model)
        said = [f"{row.name}: {_model_row(row)}.", f"Finds: {listed(_taught(row), 20)}."]
        done = [
            e
            for e in client.model_evaluations.list(model=row.name, limit=10)
            if e.status == "completed"
        ]
        if not done:
            said.append(
                "The score is on images held out of the training data. evaluate(model, dataset) tests the model on others, "
                "class by class."
            )
            return "\n".join(said)
        words, *pictures = self._scores(client.model_evaluations.get(done[0].id))
        return ["\n".join([*said, "The last test:", str(words)]), *pictures]

    def _scores(self, e: Any) -> list[str | PILImage]:
        """An evaluation as an agent reads it: the scores, the classes from the worst, the worst images drawn."""
        out = []
        overall = e.overall_metrics
        dataset = self._desk.dataset_name(e.dataset_id) or e.dataset_id
        out.append(f"On {count(e.evaluated_images, 'image')} of {dataset}:")
        if overall is not None:
            named = {
                "mAP50": overall.map if e.iou_threshold == 0.5 else None,
                "accuracy": overall.accuracy,
                "mIoU": overall.miou,
                "AUROC": overall.auroc,
                "precision": overall.precision,
                "recall": overall.recall,
                "F1": overall.f1,
            }
            out.append(", ".join(f"{k} {score(v)}" for k, v in named.items() if v is not None))
        rows = [c for c in e.per_class_metrics or () if c.support or c.fp]
        taught: set[str] = set()
        with contextlib.suppress(PictographError):  # a model deleted since keeps its scores
            taught = {_same(n) for n in _taught(self._desk.client.models.get(e.model_id))}
        new = [c for c in rows if taught and _same(c.class_name) not in taught]
        rows = [c for c in rows if c not in new]
        if new:
            labels = listed([f"{c.class_name} ({count(c.support, 'label')})" for c in new], 8)
            out.append(
                f"The model was never taught {labels} and finds none, which lowers the score."
            )
        if rows:
            out.append("By class, the worst first (precision, recall, how many there were):")
            rows.sort(key=lambda c: c.f1)
            out += [
                f"  {c.class_name}: {score(c.precision)} {score(c.recall)} of {c.support:,}"
                for c in rows[:18]
            ]
        mixed = _mixed(e.confusion_matrix)
        if mixed:
            out.append("Mixes up: " + "; ".join(mixed) + ".")
        worst = [w for w in e.worst_images or () if w.path and (w.fp or w.fn)][:6]
        numbers = self._desk.number((dataset,), [str(w.path) for w in worst])
        sheet = self._worst(dataset, numbers, worst)
        if sheet is None:
            return ["\n".join(out)]
        out.append("The worst images: red is missed, amber is wrong, green is right.")
        out += [
            f"  {n} {w.path}: {w.fn} missed, {w.fp} wrong"
            for n, w in zip(numbers, worst, strict=True)
        ]
        return ["\n".join(out), sheet]

    def _worst(self, dataset: str, numbers: list[int], worst: list[Any]) -> PILImage | None:
        from concurrent.futures import ThreadPoolExecutor

        from pictograph.mcp._data import DataTools

        data = DataTools(self._desk)

        def tile(n: int, w: Any) -> tuple[PILImage, str] | None:
            if w.predictions is None and w.ground_truth is None:
                return None
            try:
                jpeg = data._picture(dataset, w.path)
            except (PictographError, OSError):
                return None
            row = self._desk.client.images.get(dataset, w.path)
            size = (row.width or 1, row.height or 1)
            seen = _judged(
                seen_of(w.ground_truth or (), *size), seen_of(w.predictions or (), *size)
            )
            colors = {
                s.name: MISSED
                if s.name.startswith("missed")
                else WRONG
                if s.name.startswith("not")
                else RIGHT
                for s in seen
            }
            return _draw.drawn(jpeg, seen, size=512, colors=colors), f"{n} {w.path}"

        with ThreadPoolExecutor(6) as pool:
            tiles = [t for t in pool.map(tile, numbers, worst) if t is not None]
        return _draw.sheet(tiles) if tiles else None

    # -------------------------------------------------------------------------------------------------- taking it home

    def model_export(
        self,
        model: Model,
        format: Annotated[
            Literal["onnx", "pytorch", "safetensors", "pte"],
            Field(description="onnx runs nearly anywhere. pte is ExecuTorch, for phones."),
        ] = "onnx",
        precision: Annotated[
            Literal["fp16", "fp32"] | None,
            Field(description="Default: the precision the model is published in."),
        ] = None,
        folder: Annotated[
            str, Field(description="Where the file goes on this device. Default: here.")
        ] = ".",
    ) -> str:
        """Bring a model's file to this device, for the person's own program. Free. The answer also has the few lines of
        Python that run the model with no file to look after. To run a model here and now, use predict or stream."""
        client = self._desk.client
        row = self._model(model)
        suffix = {"onnx": "onnx", "pytorch": "pt", "safetensors": "safetensors", "pte": "pte"}[
            format
        ]
        to = Path(folder).expanduser() / f"{'_'.join(row.name.split())}.{suffix}"

        def work(say: Callable[[str], None]) -> Path:
            say(f"Bringing {row.name} here")
            return client.models.download(
                row.name,
                output_path=to,
                format=format,
                precision=precision,
                progress=lambda done, total: say(
                    f"Bringing {row.name} here" + (f", {done / total:.0%}" if total else "")
                ),
            )

        key = f"model:{row.id}:{format}:{precision}:{folder}"
        path = self._desk.within(key, f"Bringing {row.name} here", work)
        return "\n".join(
            [
                f"{row.name} as {format}: {path.resolve()} ({path.stat().st_size / 1e6:,.1f} MB).",
                "In Python, with no file to look after (pip install 'pictograph[inference]'):",
                "  from pictograph import get_model",
                f"  model = get_model({row.name!r}, task={str(row.model_type)!r})",
                '  print(model.predict("photo.jpg"))',
            ]
        )

    # ----------------------------------------------------------------------------------------------------- deploying

    def deploy(
        self,
        model: Model,
        name: Annotated[
            str | None,
            Field(
                description="The deployment's name, which stream takes. Default: the model's name."
            ),
        ] = None,
        where: Annotated[
            Literal["here", "edge", "cloud"],
            Field(
                description="here: this device, free, and pictures stay on it. edge: a browser or an iPhone, free. "
                "cloud: a hosted endpoint, paid while it runs."
            ),
        ] = "here",
        lines: Annotated[
            list[NewLine] | None, Field(description="Count what crosses these lines.")
        ] = None,
        zones: Annotated[
            list[NewZone] | None,
            Field(description="Say who comes into, stays in and leaves these."),
        ] = None,
        confidence: Annotated[
            float | None, Field(gt=0, lt=1, description="How sure the model must be of an object.")
        ] = None,
    ) -> Plan | str:
        """Put a model to work: on this device by default. With lines or zones it also tracks objects and says what
        crosses and who comes and goes; place them by looking at the stream with look(grid=true). Then
        stream(name, source). The same name again replaces its lines and zones."""
        client = self._desk.client
        row = self._model(model)
        called = name or row.name
        graph = _graph(row, lines or [], zones or [], confidence) if lines or zones else None
        if where == "cloud":
            return self._cloud(row, called, graph, confidence)
        said: list[str] = []
        if graph is not None:
            self._workflow(called, graph, "edge", confidence)
            said += _sides(lines or [])
            if where == "edge":
                return "\n".join(
                    [
                        f"{called} is deployed for a browser or an iPhone: open Workflows in Pictograph and run it. stream({called!r}) then follows what is seen.",
                        *said,
                    ]
                )
            self.fetch("workflow", called, stamp=json.dumps(graph, sort_keys=True))
        elif where == "edge":
            if self._deployed(called, row, "edge") is None:
                config = {"confidence": confidence} if confidence is not None else None
                client.deployments.create(
                    row.name, name=called, environment="edge", inference_config=config
                )
            return f"{called} is deployed for a browser or an iPhone: open Deployments in Pictograph and run it. stream({called!r}) then follows what is seen."
        else:
            self.fetch("model", row.name, name=called, confidence=confidence)
        again = self.watch_again(called)
        ready = f"{called} is ready on this device."
        return "\n".join(
            [
                ready,
                *said,
                again
                or f"To run {called}: stream({called!r}, source='camera'), or a video file, or rtsp://...",
            ]
        )

    def _model(self, model: str) -> Any:
        """A model of this organization; a public one (owner/name) is added to it first, free."""
        client = self._desk.client
        try:
            return client.models.get(model)
        except NotFoundError:
            owner, slash, public = model.partition("/")
            if not slash:
                raise
        mine = next(
            (m for m in client.models.iter(max_total=500) if m.name == public or m.slug == public),
            None,
        )
        if mine is not None:
            return mine
        self._desk.may_write(f"adding {model} to it")
        return client.models.fork(owner, public)

    def _workflow(
        self,
        name: str,
        graph: dict[str, Any],
        environment: Literal["edge", "cloud"],
        confidence: float | None,
    ) -> None:
        """The workflow of that name, made or changed to this. One somebody built is left alone; what was changed in
        one made here (its look, say) stays."""
        client = self._desk.client
        try:
            there = client.workflows.get(name)
        except NotFoundError:
            if environment == "cloud":
                self._free(name, self._desk.deployment)
            client.workflows.create(
                name, graph=graph, environment=environment
            )  # served from here on
            return
        if not _made_here(there):
            raise ToldError(f"{name} is a workflow somebody built. Give this one another name.")
        if there.endpoint is not None and there.endpoint.environment != environment:
            raise ToldError(
                f"{name} was made for {'a browser or a device' if environment == 'cloud' else 'the cloud'}, and "
                "that stays. Give this one another name."
            )
        old = {n["id"]: n for n in there.graph["nodes"]}
        for node in graph["nodes"]:
            was = old[node["id"]]
            config = {**(was.get("config") or {}), **node["config"]}
            if confidence is None and node["id"] == "m":
                config["confidence_threshold"] = was["config"]["confidence_threshold"]
            node.update({**was, "config": config})
        if graph["nodes"] != there.graph["nodes"]:
            client.workflows.update(name, graph=graph)
        if environment == "cloud":  # one that is up follows what was saved
            status = there.endpoint.status if there.endpoint is not None else "draft"
            if status == "paused":
                client.workflows.resume(name)
            elif status in DOWN:
                client.workflows.deploy(name)

    def fetch(
        self,
        kind: str,
        ref: str,
        *,
        name: str | None = None,
        confidence: float | None = None,
        stamp: str = "",
    ) -> Bundle:
        """A deployment, a workflow or a model kept on this device, made ready to start at once. ``stamp``: which
        version of it, when it has just been changed."""
        from pictograph.local._doctor import device_accelerator
        from pictograph.local._prepare import prepare_bundle
        from pictograph.local._pull import pull

        home = self._desk.home

        def work(say: Callable[[str], None]) -> Bundle:
            bundle = pull(
                self._desk.client,
                home,
                "deployment" if kind == "model" else kind,
                ref,
                name=name,
                model=kind == "model",
                inference_config={"confidence": confidence} if confidence is not None else None,
                accelerator=device_accelerator() or "silicon",
                on_wait=lambda _delay, _waited, message: say(
                    f"Pictograph is building {ref} for this device ({message})"
                ),
                progress=lambda _what, done, total: say(
                    f"Bringing {ref} to this device, {done / total:.0%}"
                    if total
                    else f"Bringing {ref} to this device"
                ),
            )
            say(f"Making {ref} ready to run here{engine_to_come(bundle.accelerator)}")
            prepare_bundle(bundle, home)
            return bundle

        kept, going = (name or ref).lower(), False
        self._bringing[kept] = lambda: self.fetch(
            kind, ref, name=name, confidence=confidence, stamp=stamp
        )
        try:
            return self._desk.within(
                f"fetch:{kind}:{ref}:{name}:{confidence}:{stamp}",
                f"Bringing {ref} to this device",
                work,
            )
        except GoingError:
            going = True
            raise
        finally:
            if not going:
                self._bringing.pop(kept, None)

    def bringing(self, name: str) -> Callable[[], Bundle] | None:
        """What waits for that name to be brought here, when an earlier call began it."""
        return self._bringing.get(name.lower())

    def _cloud(
        self, row: Any, name: str, graph: dict[str, Any] | None, confidence: float | None
    ) -> Plan | str:
        client = self._desk.client
        there: Any = None
        if graph is None:
            there = self._deployed(name, row, "cloud")
            if there is not None and there.status not in DOWN:
                return f"{name} is in the cloud already. {self._stands(_of_deployment(there))}"
        price = client.deployments.quote()
        hour = price.cost_per_hour_micro_usd

        def start() -> Started:
            if graph is not None:
                self._workflow(name, graph, "cloud", confidence)
                made = client.workflows.get(name).endpoint
                key = made.id if made is not None else name
            elif there is not None and there.status == "paused":
                key = client.deployments.resume(name).id
            else:
                if there is not None:  # one that failed is never resumed: it is made again
                    client.deployments.delete(name)
                config = {"confidence": confidence} if confidence is not None else None
                key = client.deployments.create(
                    row.name, name=name, inference_config=config
                ).deployment.id
            return Started(
                key,
                f"{name} is starting on a cloud GPU: wait({name!r}) says when it answers, or why it does not. The "
                f"deployment is charged only while up, and sleeps a minute after the last request. stop({name!r}) pauses it.",
                kind="deployment",
            )

        return Plan(
            f"Deploy {name} to a cloud GPU, charged only while running",
            hour,
            hour,
            start,
            unit=" an hour",
        )

    def _deployed(self, name: str, row: Any, environment: str) -> Any:
        """The deployment of that name, when it is of this model and runs there; None when there is none."""
        client = self._desk.client
        try:
            there = self._desk.deployment(name)
        except NotFoundError:
            if environment == "cloud":
                self._free(name, client.workflows.get)
            return None
        if there.model_id != row.id:
            other = "another model"
        elif there.environment != environment:
            other = (
                "this model for a browser or an iPhone"
                if environment == "cloud"
                else "this model to the cloud"
            )
        else:
            return there
        raise ToldError(
            f"{name} deploys {other} already. Give this one another name, or stop({name!r}, delete=true) first."
        )

    def _free(self, name: str, other: Callable[[str], Any]) -> None:
        """Whether the cloud has no other kind of thing by that name: wait and stop take a name alone."""
        with contextlib.suppress(NotFoundError):
            other(name)
            raise ToldError(
                f"Something else is deployed as {name} already. Give this one another name."
            )

    def _endpoint(self, name: str) -> Endpoint | None:
        """What is deployed on the platform by that name, a model or a workflow."""
        client = self._desk.client
        with contextlib.suppress(NotFoundError):
            return _of_deployment(self._desk.deployment(name))
        with contextlib.suppress(NotFoundError):
            flow = client.workflows.get(name)
            if flow.endpoint is not None:
                e = flow.endpoint
                return Endpoint(
                    flow.name, True, e.environment, e.status, e.error_message, _made_here(flow)
                )
        return None

    def _stands(self, e: Endpoint) -> str:
        """How an endpoint stands, and what to do about it."""
        if e.environment == "edge":
            return f"{e.name} runs only where someone opens it, and costs nothing."
        if e.status in ("failed", "draft"):
            why = f": {e.error.rstrip('.')}" if e.error else ""
            return f"{e.name} did not start{why}. stop({e.name!r}, delete=true) removes the deployment."
        if e.status == "paused":
            return f"{e.name} is paused and costs nothing. deploy(model, {e.name!r}, where='cloud') wakes it."
        if e.status == "provisioning":
            return f"{e.name} is still starting: wait({e.name!r})."
        if e.status != "active":
            return f"{e.name} is {e.status}."
        called = shlex.quote(e.name)
        call, place = (
            (f"pictograph workflows stream {called} rtsp://...", "Workflows")
            if e.workflow
            else (f"pictograph deployments predict {called} image.jpg", "Deployments")
        )
        return (
            f"{e.name} answers. Call the endpoint with `{call}` and the deployment's token in PICTOGRAPH_DEPLOY_TOKEN. The person finds the "
            f"token in Pictograph: {place}, {e.name}, Analytics."
        )

    # ---------------------------------------------------------------------------------------------- what takes time

    def _job(self, name: str) -> Job | Endpoint:
        """A job by its handle; else what is being deployed by that name."""
        try:
            return self._desk.job(name)
        except ToldError:
            endpoint = self._endpoint(name)
            if endpoint is None:
                raise
            return endpoint

    async def wait(
        self,
        job: Annotated[
            str,
            Field(
                description="A job as it was named to you, train-1a2b3c4d, or a cloud deployment that is starting."
            ),
        ],
        seconds: Annotated[
            float | None,
            Field(
                ge=1,
                le=86400,
                description="At most this long. Default: as long as this client lets a call last.",
            ),
        ] = None,
    ) -> list[str | PILImage]:
        """Wait for a job to end: then what it made, how good it is and what it cost; until then, how far the job is.
        Call wait again to go on waiting, instead of asking jobs over and over."""
        long = patient.get()
        until = anyio.current_time() + min(
            seconds or math.inf, longest() if long else longest() - 5
        )
        pause = PAUSE_S
        while True:
            now = await anyio.to_thread.run_sync(self._job, job)
            if isinstance(now, Endpoint):
                if now.status != "provisioning":
                    return [self._stands(now)]
                words = f"{now.name} is starting on a cloud GPU"
            elif not now.active:
                report: list[str | PILImage] = await anyio.to_thread.run_sync(self.report, now)
                return report
            else:
                words = await anyio.to_thread.run_sync(self.progress, now)
            say(words)
            left = until - anyio.current_time()
            if left <= 0:
                return [f"{words}. Not done yet: wait({job!r}) goes on waiting."]
            await anyio.sleep(min(pause, left))
            pause = min(pause * 1.3, 10.0)

    def jobs(self) -> str:
        """What is running, and what finished lately: each with the name wait and stop take."""
        rows = [
            j
            for j in self._desk.client.jobs.list(status="all", max_total=60)
            if j.type in _REPORTED
        ]
        going, done = [j for j in rows if j.active], [j for j in rows if not j.active][:8]
        out = [f"{self._desk.handle(j.type, j.id)}: {self._how_far(j)}" for j in (*going, *done)]
        return "\n".join(out) or "Nothing has run lately."

    def progress(self, job: Job) -> str:
        """How far a job is, as one line."""
        if job.type != "training":
            return self._how_far(job)
        run = self._desk.client.training.get(job.id)
        parts = [run.status, f"{run.progress}%"]
        if run.total_epochs:
            parts.append(f"epoch {run.current_epoch} of {run.total_epochs}")
        if run.eta_seconds:
            parts.append(f"about {lasting(run.eta_seconds)} left")
        return f"{run.name}: {', '.join(parts)}"

    def report(self, job: Job) -> list[str | PILImage]:
        """What a finished job made, what it cost, and what comes next."""
        self._desk.settle()
        client = self._desk.client
        if job.status != "completed":
            why = f": {job.error}" if job.error else ""
            return [
                f"{self._about(job).capitalize()} {job.status}{why}. {self._cost(job)}".rstrip()
            ]
        said: list[str | PILImage]
        if job.type == "training":
            said = [self._trained(job.id)]
        elif job.type == "evaluation":
            said = self._scores(client.model_evaluations.get(job.id))
        elif job.type == "auto_annotate":
            said = [self._labeled(job)]
        elif job.type == "video_extract":
            dataset = self._desk.dataset_name(job.dataset_id)
            said = [
                f"{_items(job, 'frame')} of the video are in {dataset}. Next: label({dataset!r}, classes)."
            ]
        elif job.type.endswith("_import"):
            said = [
                f"{job.name} is here: {_items(job, 'image')}. dataset_overview({job.name!r}) says what is in it."
            ]
        else:
            said = [f"{self._about(job).capitalize()} is done."]
        cost = self._cost(job)
        if cost:
            said[0] = f"{said[0]}\n{cost}"
        return said

    def _about(self, j: Job) -> str:
        """A job in words: what is done, to what."""
        named = j.name if j.type == "training" or j.type.endswith("_import") else None
        what = _DOING.get(j.type, j.type.replace("_", " "))
        return " ".join(p for p in (what, named or self._desk.dataset_name(j.dataset_id)) if p)

    def _how_far(self, j: Job) -> str:
        d = j.detail
        done = d.get("processed_images", d.get("processed_items", d.get("frames_done")))
        total = d.get("total_images", d.get("total_items", d.get("frames_total")))
        far = f"{done:,} of {total:,}" if j.active and done is not None and total else None
        return ", ".join(p for p in (self._about(j), j.status, far) if p)

    def _cost(self, job: Job) -> str:
        row = self._desk.purse.ledger.rows(self._desk.org.id).get(job.id)
        if row is None:
            return ""
        return f"Cost: {usd(row['micro_usd'])}." if row["state"] == "settled" else ""

    def _trained(self, run_id: str) -> str:
        client = self._desk.client
        run = client.training.get(run_id)
        row, _ = attempt(lambda: client.models.get(run.model_id or ""), "The model")
        name = row.name if row is not None else run.name
        out = [f"{name} is trained: {_model_row(row) if row is not None else ''}."]
        out += [w.message for w in run.warnings or ()]
        out.append(
            f"Next: deploy({name!r}) to run it here, or evaluate({name!r}, dataset) on images the model has not seen."
        )
        return "\n".join(out)

    def _labeled(self, job: Job) -> str:
        done = self._desk.client.auto_annotate.get_batch(job.id)
        dataset = self._desk.dataset_name(job.dataset_id)
        out = [
            f"Labeled {count(done.processed_images, 'image')} of {dataset or 'the dataset'}: "
            f"{count(done.total_annotations_added, 'draft')}."
        ]
        if done.error_message:
            out.append(done.error_message)
        if done.total_annotations_added:
            out.append(
                f"Look before you train: dataset_look({dataset!r}); the least sure first with below=0.5."
            )
        else:
            out.append("Nothing was found. Try plainer words in prompts, or a lower confidence.")
        return "\n".join(out)

    # ------------------------------------------------------------------------------------------------------- the money

    def budget(self) -> str:
        """What agents on this device have spent this month, step by step, and what is left of their budget."""
        self._desk.settle()
        purse, org = self._desk.purse, self._desk.org
        rows = sorted(purse.ledger.rows(org.id).values(), key=lambda r: r["at"])
        spent, left = purse.ledger.spent(org.id), purse.left(org.id)
        if left is None or purse.budget is None:
            out = [
                f"No budget is set, so the person is asked before anything paid. Spent this month: {usd(spent)}."
            ]
        else:
            out = [f"{usd(max(0, left))} of {usd(purse.budget)} left this month."]
        for r in rows[-12:]:
            cost = usd(r["micro_usd"])
            if r["state"] == "held":
                cost = f"{cost} set aside, running"
            elif r["state"] == "ending":
                cost = f"up to {cost}, stopped (the last minutes are not charged yet)"
            out.append(f"  {r.get('what', 'A step')}: {cost}")
        return "\n".join(out)

    def cancel(self, handle: str) -> str:
        """End a job."""
        job = self._desk.job(handle)
        if not job.active and not job.cancellable:
            return f"{handle} had already {job.status}."
        if not job.cancellable:
            return f"{handle} cannot be stopped: it ends on its own. wait({handle!r}) says when."
        self._desk.client.jobs.cancel(job.id)
        return f"Stopping {handle}."

    def pause(self, name: str, *, delete: bool) -> str | None:
        """Pause or delete what is deployed by that name; None when nothing is."""
        e = self._endpoint(name)
        if e is None:
            return None
        client = self._desk.client
        at = client.workflows if e.workflow else client.deployments
        if delete:
            if e.workflow and not e.made_here:
                raise ToldError(
                    f"{e.name} is a workflow somebody built, with its runs: only they delete it, in Pictograph."
                )
            at.delete(e.name)
            return f"Deleted {e.name}. The model is kept."
        if e.status in DOWN or e.environment == "edge":
            return self._stands(e)
        at.pause(e.name)
        return f"Paused {e.name}: it costs nothing until deploy(model, {e.name!r}, where='cloud') wakes it."


@dataclass(frozen=True)
class Endpoint:
    """What the platform has deployed by a name: a model, or a workflow (a model with lines and zones)."""

    name: str
    workflow: bool
    environment: str
    status: str
    error: str | None = None
    #: A workflow these tools made: one somebody built is never changed or deleted.
    made_here: bool = True


def _of_deployment(d: Any) -> Endpoint:
    return Endpoint(d.name, False, d.environment, d.status, d.error_message)


def _made_here(flow: Any) -> bool:
    return {n["id"]: n.get("type") for n in flow.graph.get("nodes") or ()} == dict(_BLOCKS)


#: The jobs an agent starts; the platform's own housekeeping is left out.
_REPORTED = frozenset(
    {
        "training",
        "auto_annotate",
        "evaluation",
        "workflow_run",
        "public_dataset_import",
        "connector_import",
        "video_extract",
    }
)


#: Each, as something being done.
_DOING = {
    "auto_annotate": "labeling",
    "connector_import": "importing",
    "evaluation": "testing on",
    "public_dataset_import": "importing",
    "training": "training",
    "video_extract": "taking a video's frames into",
    "workflow_run": "a workflow's run",
}


def _task_of(dataset: str, drawn: dict[str, int], labeled: list[str], captioned: int = 0) -> str:
    """What a dataset's labels teach: how most of it is drawn, or its text where that is all it has."""
    taught = sorted(((n, _TAUGHT[k]) for k, n in drawn.items() if n and k in _TAUGHT), reverse=True)
    if captioned and not (taught and labeled):
        return "read"
    if not taught or not labeled:
        raise ToldError(
            f"{dataset} has no labels to learn from: call label first, or upload labeled images."
        )
    return taught[0][1]


def _run_words(q: TrainingQuote) -> str:
    size = q.config.get("model_size")
    task = {
        "rfdetr_detection": "RF-DETR",
        "rfdetr_segmentation": "RF-DETR Seg",
        "rfdetr_keypoint": "RF-DETR Keypoint",
        "kestrl_detection": "KESTRL",
        "kestrl_segmentation": "KESTRL Seg",
        "classification": "a classifier",
        "patchcore": "PatchCore",
        "parseq": "PARSeq, which reads text,",
    }
    parts = [
        f"{task.get(q.pipeline_type, q.pipeline_type)}{f' {size}' if size else ''} on {count(q.image_count or 0, 'image')}"
    ]
    if q.classes:
        parts.append(f"{count(len(q.classes), 'class', 'classes')} ({listed(q.classes, 6)})")
    if q.epochs > 1:
        parts.append(count(q.epochs, "epoch"))
    parts.append(f"about {lasting(q.estimate.minutes * 60)}")
    left_out = q.class_support.untrainable if q.class_support is not None else []
    if left_out:
        parts.append(f"without {listed(left_out, 6)}, which the training images do not show")
    return ", ".join(parts)


def _items(j: Job, thing: str) -> str:
    return count(int(j.detail.get("processed_items") or j.detail.get("total_items") or 0), thing)


def _taught(model: Any) -> list[str]:
    """The classes a model knows, by name."""
    known = (model.class_mapping or {}).get("classes") or ()
    return [str(c.get("name") if isinstance(c, dict) else c) for c in known]


def _mixed(matrix: Any) -> list[str]:
    """The three commonest confusions: what is taken for what."""
    from pictograph.models.evaluation import BACKGROUND

    if matrix is None:
        return []
    pairs = [
        (n, truth, guess)
        for truth, row in zip(matrix.labels, matrix.grid, strict=False)
        for guess, n in zip(matrix.labels, row, strict=False)
        if n and truth != guess and BACKGROUND not in (truth, guess)
    ]
    return [
        f"{truth} taken for {guess} x{n}" for n, truth, guess in sorted(pairs, reverse=True)[:3]
    ]


def _judged(truth: tuple[Seen, ...], guesses: tuple[Seen, ...]) -> list[Seen]:
    """A model's answers beside the truth: what it got right, what it saw that is not there, what it missed."""
    from pictograph.mcp._tracks import iou

    left = [t for t in truth if t.box is not None]
    out: list[Seen] = []
    for g in sorted(guesses, key=lambda g: -g.confidence):
        if g.box is None:
            continue
        box = g.box
        hit = next(
            (t for t in left if t.name == g.name and t.box is not None and iou(t.box, box) >= 0.5),
            None,
        )
        if hit is None:
            out.append(Seen(f"not {g.name}", g.confidence, box))
        else:
            left.remove(hit)
            out.append(g)
    return [*out, *(Seen(f"missed {t.name}", 1.0, t.box) for t in left)]


# ------------------------------------------------------------------------------------------------ lines and zones


#: A workflow made here, block by block.
_BLOCKS = (
    ("src", "source"),
    ("m", "model"),
    ("t", "track"),
    ("ms", "measure"),
    ("v", "visualize"),
    ("s", "sink"),
)


def _graph(
    row: Any, lines: list[NewLine], zones: list[NewZone], confidence: float | None
) -> dict[str, Any]:
    """A workflow: the model, a tracker, and what is counted on its picture."""
    shapes: list[dict[str, Any]] = []
    for n, line in enumerate(lines, 1):
        path = [_at(line.start, line.name), _at(line.end, line.name)]
        if path[0] == path[1]:
            raise ToldError(f"The line {line.name!r} starts where it ends.")
        shapes.append(
            {
                "id": f"l{n}",
                "kind": "line",
                "name": line.name,
                "classes": line.classes,
                "polyline": {"path": path},
            }
        )
    for n, zone in enumerate(zones, 1):
        points = list(zone.points)
        if len(points) == 2:
            (ax, ay), (bx, by) = points
            points = [(ax, ay), (bx, ay), (bx, by), (ax, by)]
        if len(points) < 3:
            raise ToldError(
                f"The zone {zone.name!r} needs its corners: two for a box, three or more for any other shape."
            )
        shape: dict[str, Any] = {
            "id": f"z{n}",
            "kind": "zone",
            "name": zone.name,
            "classes": zone.classes,
            "measure": "dwell" if zone.stay else "occupancy",
            "polygon": {"paths": [[_at(p, zone.name) for p in points]]},
        }
        if zone.stay:
            shape["min_dwell_s"] = zone.stay
        shapes.append(shape)
    names = [s["name"] for s in shapes]
    if len(set(names)) < len(names):
        raise ToldError("Every line and zone needs a name of its own.")
    configs: dict[str, dict[str, Any]] = {
        "m": {"model_id": row.id, "precision": "fp16", "confidence_threshold": confidence or 0.4},
        "t": {"tracker": "botsort"},
        "ms": {"frame": {"width": FRAME, "height": FRAME}, "geometries": shapes},
    }
    ids = [i for i, _ in _BLOCKS]
    return {
        "version": 1,
        "nodes": [
            {
                "id": i,
                "type": kind,
                "config": configs.get(i, {}),
                "position": {"x": 280, "y": 40 + 125 * n},
            }
            for n, (i, kind) in enumerate(_BLOCKS)
        ],
        "edges": [{"id": f"{a}-o-{b}", "source": a, "target": b} for a, b in pairwise(ids)],
    }


def _at(p: Point, name: str) -> dict[str, float]:
    if not (0 <= p[0] <= 1 and 0 <= p[1] <= 1):
        raise ToldError(f"{name!r}: a point is x, y, each 0 to 1 of the picture from its top left.")
    return {"x": round(p[0] * FRAME, 1), "y": round(p[1] * FRAME, 1)}


def _same(name: str) -> str:
    """A class's name as two sources write it: ``Hard hat``, ``hard_hat``."""
    return "_".join(name.split()).lower()


def _sides(lines: list[NewLine]) -> list[str]:
    """Which way each line counts as in: to the left of the way it was drawn."""
    return [
        f"{line.name}: moving {_way(line.end[1] - line.start[1], line.start[0] - line.end[0])} across it is in, the other "
        "way is out. Swap start and end to turn the line round."
        for line in lines
    ]


def _way(x: float, y: float) -> str:
    """A direction on the picture, in words."""
    long = math.hypot(x, y) or 1.0
    across = "right" if x > 0 else "left"
    along = "down" if y > 0 else "up"
    if abs(x) / long < 0.38:
        return along
    if abs(y) / long < 0.38:
        return across
    return f"{along} and {across}"


__all__ = ["ModelTools", "NewLine", "NewZone"]
