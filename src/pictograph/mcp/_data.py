"""The tools for data: what there is, looking at it, bringing it in, labeling it, reviewing and correcting it."""

from __future__ import annotations

import datetime as dt
import io
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from PIL import Image as PILImages
from PIL.Image import Image as PILImage
from pydantic import BaseModel, ConfigDict, Field

from pictograph.exceptions import PictographError
from pictograph.mcp import _draw
from pictograph.mcp._desk import GONE, Desk, ToldError, attempt
from pictograph.mcp._history import counted
from pictograph.mcp._money import Plan, Started
from pictograph.mcp._say import count, listed, score, usd
from pictograph.mcp._scenes import seen_of
from pictograph.models.export import ExportFormat

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pictograph.models.annotation import Annotation
    from pictograph.models.image import Image

IMAGES = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif", ".avif"}
)
VIDEOS = frozenset({".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"})
#: Rows of a list in an answer; the rest are counted.
ROWS = 12
#: The most a sheet shows at once.
SHEET = 16
#: How many requests of one answer go at once.
AT_ONCE = 8
#: A Pictograph model learns up to this many classes well (docs: choose classes for the task).
MOST_CLASSES = 18
#: A deployment that is over for good: nothing can run it again.

Dataset = Annotated[str, Field(description="A dataset, by name.")]
Images = Annotated[
    list[str],
    Field(description="Images by path, or by the number they were shown with."),
]


class NewBox(BaseModel):
    """A box to add."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="The annotation's class.")
    box: tuple[float, float, float, float] = Field(
        description="Left, top, width, height, each 0 to 1 of the picture."
    )


class DataTools:
    def __init__(self, desk: Desk) -> None:
        self._desk = desk

    # ------------------------------------------------------------------------------------------------ what there is

    def overview(
        self,
        find: Annotated[str | None, Field(description="Only names that contain this.")] = None,
    ) -> str:
        """What there is to work with: this organization's datasets, models, deployments and workflows, the cameras and
        models on this device, the streams being watched. Start here: every other tool takes the names it lists."""
        desk = self._desk
        try:
            client = desk.client
        except PictographError as e:
            return "\n".join(
                [f"The organization is out of reach: {e.message}", *self._device(find)]
            )
        asks: dict[str, Callable[[], Any]] = {
            "The organization": lambda: (desk.org, client.credits.balance()),
            "Datasets": lambda: list(client.datasets.iter(max_total=500)),
            "Models": lambda: list(client.models.iter(max_total=500)),
            "Deployments": lambda: [
                d for d in client.deployments.iter(max_total=500) if d.status not in GONE
            ],
            "Workflows": lambda: list(client.workflows.list()),
            "Jobs": lambda: list(client.jobs.list(max_total=20)),
        }
        with ThreadPoolExecutor(len(asks)) as pool:
            got = dict(
                zip(asks, pool.map(lambda kv: attempt(kv[1], kv[0]), asks.items()), strict=True)
            )
        out = []
        for what, (value, failed) in got.items():
            if failed is not None:
                out.append(failed)
            elif what == "The organization":
                org, wallet = value
                left = wallet.included_remaining_micro_usd
                out.append(
                    f"{org.name} ({org.subscription_tier} plan), {usd(left)} of credit left."
                )
                out.append(self._budget())
            elif what == "Jobs":
                rows = [
                    f"  {desk.handle(j.type, j.id)}: {j.status}"
                    + (f" {j.progress:.0f}%" if j.progress else "")
                    + (f", {j.name}" if j.name else "")
                    for j in value
                ]
                out += ["Running now:", *rows] if rows else []
            else:
                say = {
                    "Datasets": _dataset_row,
                    "Models": _model_row,
                    "Deployments": _deployment_row,
                    "Workflows": _workflow_row,
                }[what]
                out += _rows(what, [(x.name, say(x)) for x in value], find)
        return "\n".join([*out, *self._device(find)])

    def _budget(self) -> str:
        purse = self._desk.purse
        if purse.budget is None:
            return "No agents' budget is set: the person is asked before anything paid starts."
        left = purse.left(self._desk.org.id) or 0
        return f"Agents' budget: {usd(max(0, left))} of {usd(purse.budget)} left this month."

    def _device(self, find: str | None) -> list[str]:
        from pictograph.mcp._device import device_rows

        rows = device_rows()
        streams = [(w.name, f"{w.state}, {w.source}") for w in self._desk.watches.values()]
        return [
            *rows,
            *_rows("Kept on this device", self._kept(), find),
            *(_rows("Watching", streams, None) if streams else []),
        ]

    def _kept(self) -> list[tuple[str, str]]:
        found, _ = attempt(self._desk.home.bundles, "What is kept here")
        return [
            (b.name, f"{b.kind}, {listed((c['name'] for c in b.classes()), 6)}")
            for b in found or ()
        ]

    def explore(
        self,
        find: Annotated[str, Field(description="Words to look for, such as 'street' or 'solder'.")],
        kind: Literal["datasets", "models"] = "datasets",
    ) -> str:
        """Find public datasets and models on Pictograph's Explore. dataset_import copies a dataset into this
        organization; deploy and stream take a public model by the name shown here."""
        if kind == "datasets":
            sets = self._desk.client.explore.datasets(search=find, limit=ROWS)
            rows = [
                (
                    d.ref,
                    f"{count(d.image_count, 'image')}, {listed((c.name for c in d.classes), 8)}",
                )
                for d in sets
            ]
        else:
            models = self._desk.client.explore.models(search=find, limit=ROWS)
            rows = [(m.ref, f"{_model_row(m)}, {listed(m.classes, 8)}") for m in models]
        return (
            "\n".join(_rows(f"Public {kind}", rows, None))
            if rows
            else f"No public {kind} match {find!r}."
        )

    def dataset_overview(self, dataset: Dataset) -> str:
        """One dataset: its classes with their counts, its labeling stages, what is unlabeled or unsure, the models
        trained on it. Read this before labeling or training."""
        client = self._desk.client
        with ThreadPoolExecutor(3) as pool:
            row = pool.submit(client.datasets.get, dataset)
            about = pool.submit(client.datasets.insights, dataset)
            models = pool.submit(lambda: client.models.list(dataset=dataset, limit=ROWS))
        d, i = row.result(), about.result()
        out = [
            f"{d.name}: {count(i.total_images, 'image')}, {count(i.total_annotations, 'annotation')}."
        ]
        stages = i.status_counts.model_dump()
        out.append("Stages: " + ", ".join(f"{n:,} {stage}" for stage, n in stages.items() if n))
        if i.unannotated_images:
            out.append(f"Unlabeled: {count(i.unannotated_images, 'image')}.")
        seen = i.class_annotation_counts
        names = sorted({*seen, *(c.name for c in d.classes)}, key=lambda n: (-seen.get(n, 0), n))
        if names:
            out.append("Classes (annotations in images):")
            out += [
                f"  {n}: {seen.get(n, 0):,} in {i.class_image_counts.get(n, 0):,}"
                for n in names[:40]
            ]
            if len(names) > 40:
                out.append(f"  and {len(names) - 40} more")
        kinds = {k: n for k, n in i.type_counts.items() if n}
        if kinds:
            out.append("Drawn as: " + ", ".join(f"{n:,} {k}" for k, n in kinds.items()))
        unsure = i.model_confidence
        if unsure is not None and unsure.buckets.lt50:
            out.append(
                f"Unsure: {count(unsure.buckets.lt50, 'image')} with a drafted label under .50. "
                f"See them: dataset_look({d.name!r}, below=0.5)."
            )
        trained = [m.name for m in models.result()]
        if trained:
            out.append(f"Models trained on this dataset: {listed(trained)}.")
        return "\n".join(out)

    # ---------------------------------------------------------------------------------------------------- looking

    def dataset_look(
        self,
        dataset: Dataset,
        image: Annotated[
            str | None, Field(description="One image, large, its annotations numbered for fix.")
        ] = None,
        stage: Literal["new", "annotate", "review", "complete"] | None = None,
        below: Annotated[
            float | None, Field(description="Only images with a label less sure than this, 0 to 1.")
        ] = None,
        like: Annotated[
            str | None, Field(description="Images that look like this one (a path or a number).")
        ] = None,
        tagged: Annotated[
            list[str] | None, Field(description="Images with these things in them, by auto-tag.")
        ] = None,
        number: Annotated[int, Field(ge=1, le=SHEET, description="How many images.")] = 9,
        skip: Annotated[int, Field(ge=0, description="Skip this many: the next page.")] = 0,
    ) -> list[str | PILImage]:
        """See a dataset's images with their labels drawn on them: a numbered sheet of several, or one of them large.
        For checking labels before training, and choosing what to review or fix."""
        if image is not None:
            return self._one(dataset, self._desk.images(dataset, [image])[0])
        with ThreadPoolExecutor(AT_ONCE) as pool:
            look = pool.submit(self._look, dataset)
            paths = self._find(dataset, stage, below, like, tagged, number, skip)
            if not paths:
                return [f"No image of {dataset} matches."]
            tiles = list(pool.map(lambda p: self._tile(dataset, p, look), paths))
        numbers = self._desk.number((dataset,), paths)
        rows = list(zip(numbers, paths, tiles, strict=True))
        lines = [f"{n} {path} {words}" for n, path, (_, words) in rows]
        return ["\n".join(lines), _draw.sheet([(picture, str(n)) for n, _, (picture, _) in rows])]

    def _find(
        self,
        dataset: str,
        stage: Any,
        below: float | None,
        like: str | None,
        tagged: list[str] | None,
        number: int,
        skip: int,
    ) -> list[str]:
        client = self._desk.client
        if like is not None:
            one = self._desk.images(dataset, [like])[0]
            found = client.search.by_similarity(dataset, one, limit=number + skip)
            return [x.path for x in found[skip:]]
        if tagged:
            hits = client.search.by_tag(objects=tagged, dataset=dataset, limit=number, offset=skip)
            return [x.path for x in hits]
        images = client.images.list(
            dataset, status=stage, min_confidence_lt=below, limit=number, offset=skip
        )
        return [x.path for x in images]

    def _picture(self, dataset: str, path: str) -> bytes:
        """An image's bytes, as a JPEG no larger than an agent looks at."""
        with tempfile.TemporaryDirectory(prefix="pictograph-mcp-") as folder:
            file = self._desk.client.images.download(
                dataset, path, output_path=Path(folder) / "image"
            )
            with PILImages.open(file) as opened:
                opened.draft("RGB", (_draw.LARGEST, _draw.LARGEST))
                from PIL import ImageOps

                upright = ImageOps.exif_transpose(opened).convert("RGB")
            upright.thumbnail((_draw.LARGEST, _draw.LARGEST))
            return _draw.as_jpeg(upright, 90)

    def _read(self, dataset: str, path: str) -> tuple[bytes, Image, list[Annotation]]:
        client = self._desk.client
        with ThreadPoolExecutor(3) as pool:
            picture = pool.submit(self._picture, dataset, path)
            row = pool.submit(client.images.get, dataset, path)
            annotations = pool.submit(client.annotations.get, dataset, path)
            return picture.result(), row.result(), annotations.result()

    def _look(self, dataset: str) -> dict[str, Any]:
        """How a dataset's labels are drawn: its classes' own colours, and their skeletons."""
        classes = self._desk.client.datasets.get(dataset).classes
        return {
            "colors": {c.name: c.color for c in classes if c.color},
            "skeletons": {c.name: c.skeleton.model_dump() for c in classes if c.skeleton},
        }

    def _tile(self, dataset: str, path: str, look: Future[dict[str, Any]]) -> tuple[PILImage, str]:
        try:
            jpeg, row, annotations = self._read(dataset, path)
        except (PictographError, OSError) as e:
            return PILImages.new("RGB", (320, 180), "#2a2c33"), f"could not be read: {e}"
        seen = _seen(annotations, row, jpeg, skeletons=look.result()["skeletons"])
        drawn = _draw.drawn(jpeg, seen, size=_draw.SIZE // 2, bare=True, **look.result())
        words = [
            row.status,
            *([counted(s.name for s in seen)] if seen else []),
        ]
        least = min((s.confidence for s in seen), default=1.0)
        if least < 1:
            words.append(f"least sure {score(least)}")
        said = [f'reads "{row.caption}"'] if row.caption else []
        return drawn, ", ".join([*words, *said, *(f"#{t}" for t in row.tags)])

    def _one(self, dataset: str, path: str) -> list[str | PILImage]:
        with ThreadPoolExecutor(1) as pool:
            look = pool.submit(self._look, dataset)
            jpeg, row, annotations = self._read(dataset, path)
        numbers = self._desk.number((dataset, path), [str(a.id) for a in annotations])
        seen = _seen(annotations, row, jpeg, numbers=numbers)
        lines = [f"{path} ({row.width}x{row.height}), {row.status}"]
        if row.caption:
            read = row.caption_confidence
            said = "" if read is None else f", {score(read)} sure"
            lines.append(f'Caption: "{row.caption}"{said}')
        for s in seen:
            if s.box is not None:
                at = ", ".join(f"{v:.2f}" for v in s.box)
                sure = "" if s.confidence >= 1 else f", {score(s.confidence)} sure"
                lines.append(f"#{s.track} {s.name} at {at}{sure}")
        if not seen:
            lines.append("No annotations.")
        return ["\n".join(lines), _draw.drawn(jpeg, seen, size=1024, **look.result())]

    # ------------------------------------------------------------------------------------------------- bringing in

    def dataset_create(
        self,
        name: str,
        classes: Annotated[
            list[str],
            Field(description="The classes to label the images with; more can come later."),
        ],
        shape: Annotated[
            Literal["bbox", "polygon", "keypoint", "tag"],
            Field(description="How they are drawn: bbox is enough to find and count things."),
        ] = "bbox",
    ) -> str:
        """Make an empty dataset with its classes. upload fills the dataset, or capture does from a live
        stream."""
        made = self._desk.client.datasets.create(
            name,
            annotation_types=[shape],
            classes=[{"name": c, "type": shape} for c in dict.fromkeys(classes)],
        )
        return f"Made {made.name} with {count(len(made.classes) or len(classes), 'class', 'classes')}. Next: upload images, or capture them from a stream."

    def dataset_import(
        self,
        dataset: Annotated[
            str, Field(description="A public dataset as explore names it: owner/name.")
        ],
        name: Annotated[
            str | None,
            Field(description="The copy's name here. Default: the public dataset's own name."),
        ] = None,
    ) -> str:
        """Copy a public dataset from Explore into this organization, images and labels. Free; big ones take minutes."""
        started = self._desk.client.datasets.import_public(dataset, name=name, wait=False)
        if started.status == "completed":
            return f"Imported as {started.dataset_name}: {count(started.image_count, 'image')}."
        handle = self._desk.handle("public_dataset_import", started.import_id)
        return f"Importing {count(started.total_images, 'image')} as {started.dataset_name or name or dataset}: {handle}. wait({handle!r}) tells you when the import is done."

    def dataset_export(
        self,
        dataset: Dataset,
        format: Annotated[
            ExportFormat, Field(description="pictograph is Pictograph's own JSON.")
        ] = "coco",
        folder: Annotated[
            str, Field(description="Where the ZIP goes on this device. Default: here.")
        ] = ".",
        images: Annotated[bool, Field(description="Put the images in too.")] = False,
        reviewed: Annotated[bool, Field(description="Only images a review accepted.")] = False,
        classes: Annotated[
            list[str] | None, Field(description="Only these classes. Default: all.")
        ] = None,
    ) -> str:
        """Bring a dataset's labels to this device as a ZIP, in the format another tool reads. Free. Training needs none
        of this: train takes the dataset."""
        client = self._desk.client
        name = f"{format} {dt.datetime.now():%Y-%m-%d %H.%M.%S}"

        def work(say: Callable[[str], None]) -> Path:
            say(f"Writing {dataset} as {format}")
            client.exports.create(
                dataset,
                name=name,
                format=format,
                include_images=images,
                class_filter=classes,
                status_filter="complete" if reviewed else None,
                organize_by_split=format.startswith("yolo"),
            )
            say(f"Bringing {dataset} here")
            to = Path(folder).expanduser() / f"{'_'.join(dataset.split())}-{format}.zip"
            return client.exports.download(dataset, name, output_path=to)

        key = f"export:{dataset}:{format}:{folder}:{images}:{reviewed}:{classes}"
        path = self._desk.within(key, f"Writing {dataset} as {format}", work)
        size = path.stat().st_size
        return f"{dataset} as {format}: {path.resolve()} ({size / 1e6:,.1f} MB). The export is also on the dataset's Exports page as {name!r}."

    def upload(
        self,
        dataset: Dataset,
        paths: Annotated[
            list[str], Field(description="Files or folders on this device: images, or a video.")
        ],
        labels: Annotated[
            str | None,
            Field(
                description="The images' labels, when there are some: a COCO .json file, or a folder of YOLO .txt or "
                "Pascal VOC .xml files, matched to the images by name. They replace what an image has."
            ),
        ] = None,
        every: Annotated[
            float,
            Field(gt=0, le=600, description="From a video, one frame every this many seconds."),
        ] = 1.0,
    ) -> str:
        """Upload images from this device to a dataset: files, a folder with its subfolders, or a video as frames. Their
        labels come too, from COCO, YOLO or Pascal VOC. paths=[] adds labels alone, to images that are there."""
        client = self._desk.client
        if not paths and labels is None:
            raise ToldError("There is nothing to upload: give paths, or labels.")
        files, folders, videos = _sorted_out(paths)
        said = []
        if files:
            done = client.images.bulk_upload(dataset, file_paths=files)
            said.append(f"Uploaded {count(done.count, 'image')} to {dataset}.")
            said += [f"  not {f.filename}: {f.error}" for f in done.failed[:5]]
        for folder in folders:
            report = client.images.upload_from_directory(
                dataset,
                source_path=folder,
                organize_by_class=False,
                preserve_structure=True,
                create_if_missing=False,
            )
            had = f", {report.images_skipped:,} were there" if report.images_skipped else ""
            said.append(
                f"Uploaded {count(report.images_uploaded, 'image')} from {folder.name}{had}."
            )
            said += [f"  not {f.path.name}: {f.reason}" for f in report.failures[:5]]
        for video in videos:
            handed = client.video.upload(video)
            job = client.video.extract_frames(
                dataset,
                handed.video,
                directory=f"/{video.stem}",
                sample_fps=1 / every,
                wait=False,
            )
            handle = self._desk.handle("video_extract", job.job_id)
            said.append(
                f"Taking a frame every {every:g} s of {video.name} into /{video.stem}: {handle}."
            )
        if labels is not None:
            said += self._labeled(dataset, Path(labels).expanduser())
        self._desk.changed(dataset)
        return "\n".join(said)

    def _labeled(self, dataset: str, source: Path) -> list[str]:
        """Labels made elsewhere, put on the dataset's images of the same names."""
        from pictograph.cli import _label_files as files

        put = self._desk.client.annotations
        if source.is_file():
            report = put.import_coco(dataset, coco=source)
        elif not source.is_dir():
            raise ToldError(f"There is no file or folder {source}.")
        elif any(source.rglob("*.xml")):
            texts = [files.read_text(p) for p in files.label_files(source, ".xml").values()]
            named = {files.voc_image_name(x) or str(n): x for n, x in enumerate(texts)}
            report = put.import_pascal_voc(dataset, xml_by_filename=named)
        else:
            names, listing = files.class_names(None, source)
            found = files.label_files(source, ".txt", skip={listing} if listing else None)
            texts_by = {name: files.read_text(p) for name, p in found.items()}
            files.check_class_numbers(texts_by, names, str(listing))
            report = put.import_yolo(dataset, labels=texts_by, class_names=names)
        lost = len(report.unmatched_files)
        said = [
            f"Put {count(report.annotations_saved, 'label')} on {count(report.images_saved, 'image')}."
        ]
        if lost:
            said.append(
                f"  {count(lost, 'file')} matched no image of {dataset}: {listed(report.unmatched_files, 5)}"
            )
        said += [f"  not {f.image_filename}: {f.reason}" for f in report.failures[:5]]
        return said

    # --------------------------------------------------------------------------------------- labeling and correcting

    def label(
        self,
        dataset: Dataset,
        classes: Annotated[
            list[str], Field(description="The classes to label; one the dataset lacks is added.")
        ],
        prompts: Annotated[
            dict[str, str] | None,
            Field(
                description="What to look for, by class, when a class's name alone is not enough."
            ),
        ] = None,
        model: Annotated[
            str | None,
            Field(
                description="A trained model to label with, by name. Default: SAM 3, from words."
            ),
        ] = None,
        shape: Literal["bbox", "polygon"] = "bbox",
        confidence: Annotated[float, Field(gt=0, lt=1)] = 0.5,
        most: Annotated[int | None, Field(ge=1, description="At most this many images.")] = None,
        redo: Annotated[
            bool, Field(description="Also label images that have labels; those stay.")
        ] = False,
    ) -> Plan:
        """Draft labels on a dataset's unlabeled images with SAM 3 or one of your models. They are drafts: look at some
        with dataset_look, fix or review them, then train. Try a few images first with most=20."""
        client = self._desk.client
        wanted = [
            {
                "name": c,
                "output_type": shape,
                **({"prompt": prompts[c]} if prompts and c in prompts else {}),
            }
            for c in dict.fromkeys(classes)
        ]
        images = [
            x.id
            for x in client.images.iter(dataset, page_size=1000, max_total=5000)
            if redo or x.annotation_count == 0
        ][:most]
        if not images:
            raise ToldError(
                f"Every image of {dataset} has labels. redo=true looks for more on them."
            )
        quote = client.auto_annotate.quote(
            dataset=dataset, images=images, classes=wanted, model=model
        )
        by = model or "SAM 3"
        blocked = None
        if quote.exceeds_max_images or quote.exceeds_max_classes:
            blocked = (
                f"a job takes up to {quote.max_images:,} images and {quote.max_classes} classes."
            )
        elif not quote.sufficient:
            blocked = f"it costs {usd(quote.estimated_credits)} and the organization has {usd(quote.remaining_credits)}."

        def start() -> Started:
            self._desk.changed(dataset)
            self._desk.with_classes(dataset, [(c, shape) for c in classes])
            job = client.auto_annotate.batch(
                dataset,
                images,
                classes=wanted,
                model=model,
                confidence_threshold=confidence,
                wait=False,
            )
            handle = self._desk.handle("auto_annotate", job.job_id)
            return Started(
                job.job_id,
                f"Labeling {count(len(images), 'image')} of {dataset} with {by}: {handle}. wait({handle!r}) tells you when the labels are ready.",
            )

        return Plan(
            f"Label {count(len(images), 'image')} of {dataset} with {by} ({listed(classes, 6)})",
            quote.estimated_credits,
            quote.estimated_credits,
            start,
            blocked=blocked,
        )

    def review(
        self,
        dataset: Dataset,
        images: Images,
        verdict: Annotated[
            Literal["accept", "flag"],
            Field(
                description="accept: the image's labels are right. flag: a person should look at the image."
            ),
        ],
        note: Annotated[
            str | None,
            Field(description="With flag: what is wrong, for the person who fixes the image."),
        ] = None,
    ) -> str:
        """Accept images whose labels are right, or send them back to a person with a note. train and evaluate can take
        only the accepted ones (reviewed=true)."""
        client = self._desk.client
        paths = self._desk.images(dataset, images)
        action: Any = "approve" if verdict == "accept" else "request_changes"

        def one(path: str) -> str | None:
            try:
                client.images.review(dataset, path, action=action, note=note)
            except PictographError as e:
                return f"{path}: {e.message}"
            return None

        with ThreadPoolExecutor(AT_ONCE) as pool:
            failed = [f for f in pool.map(one, paths) if f]
        self._desk.changed(dataset)
        done = count(len(paths) - len(failed), "image")
        said = (
            f"Accepted {done}." if verdict == "accept" else f"Sent {done} back for a person to fix."
        )
        return "\n".join([said, *failed[:5]])

    def dataset_classes(
        self,
        dataset: Dataset,
        add: Annotated[list[str] | None, Field(description="New classes.")] = None,
        shape: Annotated[
            Literal["bbox", "polygon", "tag"], Field(description="How the new classes are drawn.")
        ] = "bbox",
        rename: Annotated[
            dict[str, str] | None, Field(description="A class's name: its new name.")
        ] = None,
        merge: Annotated[
            dict[str, str] | None,
            Field(description="A class: the class that takes its labels. The first one is gone."),
        ] = None,
        remove: Annotated[
            list[str] | None, Field(description="Classes to delete, with every label of them.")
        ] = None,
    ) -> str:
        """Change a dataset's classes, and with them every label they have: add, rename, merge one into another, or
        delete. What is merged or deleted cannot be taken back: ask the person first."""
        put = self._desk.client.annotations
        if not (add or rename or merge or remove):
            raise ToldError("There is nothing to change: give add, rename, merge or remove.")
        have = {c.name for c in self._desk.client.datasets.get(dataset).classes}
        asked = [*(rename or {}), *(merge or {}), *(merge or {}).values(), *(remove or [])]
        if lost := [c for c in dict.fromkeys(asked) if c not in have]:
            raise ToldError(
                f"{dataset} has no class {listed(lost)}. The dataset's classes: {listed(sorted(have), 40)}."
            )
        said = []
        with self._desk.alone((dataset, "classes")):
            if add:
                self._desk.with_classes(dataset, [(name, shape) for name in add])
                said.append(f"Added {listed(add)}.")
            for source, into in (merge or {}).items():
                merged = put.merge_class(dataset, source, into=into)
                said.append(
                    f"{source} is part of {into} now, with {count(merged.annotations_updated, 'label')}."
                )
            for name in remove or ():
                gone = put.delete_class(dataset, name, delete_annotations=True)
                said.append(f"Deleted {name} and {count(gone.annotations_removed, 'label')}.")
            # last: what is merged or deleted is named as the person knows it
            for old, new in (rename or {}).items():
                done = put.rename_class(dataset, old, new_name=new)
                said.append(f"{old} is {new} now, on {count(done.annotations_updated, 'label')}.")
        self._desk.changed(dataset)
        return "\n".join(said)

    def fix(
        self,
        dataset: Dataset,
        image: Annotated[str, Field(description="One image, by path or number.")],
        remove: Annotated[
            list[int] | None, Field(description="Annotations to delete, by number.")
        ] = None,
        rename: Annotated[
            dict[str, str] | None,
            Field(description="Annotations to give another class, by number."),
        ] = None,
        add: Annotated[list[NewBox] | None, Field(description="Boxes to add.")] = None,
        caption: Annotated[
            str | None, Field(description="The text in the image; an empty text clears it.")
        ] = None,
    ) -> list[str | PILImage]:
        """Correct one image's labels: delete, rename or add, or write its caption. Look at the image first with
        dataset_look(dataset, image=...), which numbers its annotations."""
        client = self._desk.client
        path = self._desk.images(dataset, [image])[0]
        with self._desk.alone((dataset, path)):
            row = client.images.get(dataset, path)
            now = client.annotations.get(dataset, path)
            there = {str(a.id) for a in now}

            def named(n: int) -> str:
                found = self._desk.numbered((dataset, path), n)
                if found is None:
                    raise ToldError(
                        f"No annotation of {path} was shown as number {n}: look at the image first, "
                        f"dataset_look({dataset!r}, image={path!r})."
                    )
                if found not in there:
                    raise ToldError(f"Annotation {n} of {path} is not there any more.")
                return found

            called = {
                named(int(str(n).removeprefix("#"))): name for n, name in (rename or {}).items()
            }
            gone = {named(n) for n in remove or ()}
            kept = [
                a.model_copy(update={"name": called[str(a.id)]}) if str(a.id) in called else a
                for a in now
                if str(a.id) not in gone
            ]
            kept += [_box_of(b, row) for b in add or ()]
            new = {*called.values(), *(b.name for b in add or ())}
            if new:
                self._desk.with_classes(dataset, [(n, "bbox") for n in sorted(new)])
            if caption is None or remove or rename or add:
                client.annotations.save(dataset, path, annotations=kept)
            if caption is not None:
                client.images.set_caption(dataset, path, caption=caption or None)
            self._desk.changed(dataset)
            return self._one(dataset, path)


# ---------------------------------------------------------------------------------------------------------- the rows


def _rows(title: str, rows: list[tuple[str, str]], find: str | None) -> list[str]:
    """A titled list: what has ``find`` in its name, the rest counted."""
    if find is not None:
        rows = [r for r in rows if find.lower() in r[0].lower()]
        if not rows:
            return []
    if not rows:
        return [f"{title}: none."]
    out = [f"{title} ({len(rows)}):", *(f"  {n}: {w}" if w else f"  {n}" for n, w in rows[:ROWS])]
    if len(rows) > ROWS:
        out.append(f"  and {len(rows) - ROWS} more: overview(find=...)")
    return out


def _dataset_row(d: Any) -> str:
    done = f", {d.completed_image_count / d.image_count:.0%} complete" if d.image_count else ""
    return f"{count(d.image_count, 'image')}{done}, {listed((c.name for c in d.classes), 6) or 'no classes'}"


def _model_row(m: Any) -> str:
    """A model in a line: what it does, on what, and its scores as Pictograph shows them (its headline first)."""
    metrics = m.metrics or {}
    scores: dict[str, str] = {}
    for label, value in (
        (metrics.get("headline_metric"), metrics.get("headline_value")),
        ("mAP50", metrics.get("mAP50", metrics.get("map50"))),
        ("accuracy", metrics.get("accuracy")),
    ):
        said = score(value)
        if label and said is not None:
            scores.setdefault({"auroc": "AUROC"}.get(label, str(label)), said)
    parts = [
        str(m.model_type).replace("_", " "),
        m.architecture,
        *(f"{label} {said}" for label, said in list(scores.items())[:2]),
    ]
    return ", ".join(p for p in parts if p)


def _deployment_row(d: Any) -> str:
    if d.environment == "edge":
        return f"edge (browser, iPhone), {d.status}"
    cost = (
        f", {usd(d.cost_per_hour_micro_usd)} an hour while running"
        if d.cost_per_hour_micro_usd
        else ""
    )
    return f"cloud, {d.status}{_why(d) or cost}"


def _workflow_row(w: Any) -> str:
    endpoint = w.endpoint
    return "" if endpoint is None else f"{endpoint.environment}, {endpoint.status}{_why(endpoint)}"


def _why(endpoint: Any) -> str:
    """Why an endpoint is not up, in a line."""
    if endpoint.status not in ("failed", "draft") or not endpoint.error_message:
        return ""
    return f" ({' '.join(endpoint.error_message.split())[:160]})"


# -------------------------------------------------------------------------------------------------------- annotations


def _seen(
    annotations: list[Annotation],
    row: Image,
    jpeg: bytes,
    *,
    skeletons: Mapping[str, Mapping[str, Any]] | None = None,
    numbers: list[int] | None = None,
) -> list[Any]:
    """An image's annotations as objects to draw, by its own size (``numbers``: each with its number, a pose's every
    joint too)."""
    from dataclasses import replace

    width, height = row.width, row.height
    if not width or not height:
        with PILImages.open(io.BytesIO(jpeg)) as opened:
            width, height = opened.size
    plain = [a.model_dump(mode="json") for a in annotations]
    if numbers is None:
        return [replace(s, track=None) for s in seen_of(plain, width, height, skeletons=skeletons)]
    return [
        replace(s, track=n)
        for n, a in zip(numbers, plain, strict=True)
        for s in seen_of([a], width, height, apart=True)
    ]


def _box_of(b: NewBox, row: Image) -> Any:
    from pictograph.models.annotation import BBoxAnnotation
    from pictograph.models.common import BoundingBox

    if not row.width or not row.height:
        raise ToldError("The image's size is not known, so a box cannot be placed on it.")
    x, y, w, h = b.box
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1):
        raise ToldError("A box is left, top, width, height, each 0 to 1 of the picture.")
    w, h = min(w, 1 - x), min(h, 1 - y)
    return BBoxAnnotation(
        name=b.name,
        bounding_box=BoundingBox(
            x=x * row.width, y=y * row.height, w=w * row.width, h=h * row.height
        ),
    )


def _sorted_out(paths: list[str]) -> tuple[list[Path], list[Path], list[Path]]:
    """What was asked to be uploaded, as images, folders and videos."""
    files, folders, videos = [], [], []
    for given in paths:
        path = Path(given).expanduser()
        if path.is_dir():
            folders.append(path)
        elif not path.is_file():
            raise ToldError(f"There is no file at {path}.")
        elif path.suffix.lower() in VIDEOS:
            videos.append(path)
        elif path.suffix.lower() in IMAGES:
            files.append(path)
        else:
            raise ToldError(f"{path.name} is neither an image nor a video.")
    return files, folders, videos


__all__ = ["DataTools", "NewBox"]
