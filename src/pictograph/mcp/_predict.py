"""Running a model on images: files on this device, links, or a dataset's. What it finds comes back drawn on them."""

from __future__ import annotations

import contextlib
import io
import secrets
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

from PIL import Image as PILImages, ImageOps
from PIL.Image import Image as PILImage
from pydantic import Field

from pictograph._image_depth import to_8bit
from pictograph._image_input import is_url, read_image
from pictograph.exceptions import NotFoundError, PictographError
from pictograph.mcp import _draw
from pictograph.mcp._data import IMAGES, VIDEOS
from pictograph.mcp._desk import Desk, ToldError
from pictograph.mcp._history import counted
from pictograph.mcp._money import Plan, Started
from pictograph.mcp._say import count, score
from pictograph.mcp._scenes import seen_of

if TYPE_CHECKING:
    from collections.abc import Callable

    from pictograph.mcp._models import ModelTools

#: The most images of one call: enough to try a model on; a dataset is labeled or evaluated instead.
MOST = 20
#: How many go to the platform at once.
AT_ONCE = 4
#: How many finds of a single image are listed with their boxes.
LISTED = 40
#: What is sent as it is: these formats, up to this size. Anything else goes as a JPEG of what a person sees.
_PLAIN, SENT_BYTES = frozenset({"JPEG", "PNG", "WEBP"}), 20_000_000
#: The EXIF field that says how a camera was held.
_TURNED = 0x0112


@dataclass(frozen=True)
class Given:
    """An image somebody named, read when it is its turn."""

    name: str
    read: Callable[[], bytes]


@dataclass
class Found:
    """What a model answered on one image: its annotations, or a label's words."""

    annotations: list[dict[str, Any]] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)


class PredictTools:
    def __init__(self, desk: Desk, models: ModelTools) -> None:
        self._desk = desk
        self._models = models

    def predict(
        self,
        model: Annotated[
            str,
            Field(
                description="A model or a deployment, by name; a public model as explore names it; or sam3, which finds "
                "whatever you describe in find."
            ),
        ],
        images: Annotated[
            list[str],
            Field(
                description="Image files or folders on this device, or http(s) links; with dataset, images in it by "
                "their numbers or paths. At most 20."
            ),
        ],
        find: Annotated[
            str | None,
            Field(description="With sam3: what to look for, in a few words, such as 'red car'."),
        ] = None,
        dataset: Annotated[
            str | None, Field(description="Take the images from this dataset.")
        ] = None,
        confidence: Annotated[
            float | None,
            Field(
                ge=0.05,
                le=0.95,
                description="How sure the model must be of an object. Default: .5; sam3 .3.",
            ),
        ] = None,
    ) -> Plan | list[str | PILImage]:
        """Run a model on images and see what it finds, drawn on them. Your own models are free. sam3 finds anything you
        can describe, with no training, and is paid by the image. Nothing is saved: label drafts a whole dataset. For a
        video or a camera use stream."""
        given = self._given(images, dataset)
        client = self._desk.client
        if model.strip().lower() == "sam3":
            return self._sam3(given, find, confidence)
        if find is not None:
            raise ToldError("find is for sam3. A trained model finds the classes it was taught.")
        row = self._run_by(model)

        def one(image: bytes) -> Found:
            done = client.models._predict_resolved(
                row.id, image, "image.jpg", confidence=confidence or 0.5, top_k=None
            )
            labels = [f"{n} {score(s)}" for n, s in zip(done.tags, done.tag_scores, strict=False)]
            if done.anomaly_score is not None:
                verdict = "anomalous" if done.is_anomalous else "normal"
                labels = [f"{verdict}, score {score(done.anomaly_score)}"]
            if done.caption is not None:
                labels = [
                    f"{done.caption!r} {score(done.caption_confidence or 0)}"
                    if done.caption
                    else "no text"
                ]
            return Found(done.annotations, labels or list(done.tags))

        return _answer(given, one)

    def _run_by(self, name: str) -> Any:
        """The model a name runs: its own, a deployment's, or a public one."""
        with contextlib.suppress(NotFoundError):
            return self._models._model(name)
        client = self._desk.client
        with contextlib.suppress(NotFoundError):
            return client.models.get(self._desk.deployment(name).model_id)
        with contextlib.suppress(NotFoundError):
            flow = client.workflows.get(name).name
            raise ToldError(
                f"{flow} is a workflow, which reads video: stream({flow!r}, source='<file>') runs it on one here, free."
            )
        raise ToldError(f"No model is named {name!r}. overview() lists them; explore() finds more.")

    def _sam3(self, given: list[Given], find: str | None, confidence: float | None) -> Plan:
        if not find:
            raise ToldError("sam3 needs find: what to look for, in a few words, such as 'red car'.")
        client = self._desk.client
        price = client.credits.estimate("sam3_image", quantity=len(given)).total_micro_usd

        def one(image: bytes) -> Found:
            done = client.sam3.predict(image, text=find, output="bbox", confidence=confidence)
            return Found([a.model_dump(mode="json") for a in done.annotations])

        def start() -> Started:
            answer = _answer(given, one)
            return Started(f"sam3-{secrets.token_hex(6)}", "", answer=answer, charged=price)

        what = f"Look for {find!r} in {count(len(given), 'image')} with SAM3"
        return Plan(what, price, price, start)

    def _given(self, images: list[str], dataset: str | None) -> list[Given]:
        """The images somebody named: files, folders and links, or a dataset's."""
        if dataset is not None:
            given = [
                Given(path, partial(self._stored, dataset, path))
                for path in self._desk.images(dataset, images)
            ]
        else:
            given = [g for named in images for g in _found_at(named)]
        if not given:
            raise ToldError("There is no image there.")
        if len(given) > MOST:
            raise ToldError(
                f"That is {len(given)} images; predict takes {MOST} at a time. For a whole dataset, label drafts it, and "
                "evaluate scores a model on it."
            )
        return given

    def _stored(self, dataset: str, path: str) -> bytes:
        """A dataset's image, as it was uploaded."""
        with tempfile.TemporaryDirectory(prefix="pictograph-mcp-") as folder:
            file = self._desk.client.images.download(
                dataset, path, output_path=Path(folder) / "image"
            )
            return file.read_bytes()


def _found_at(named: str) -> list[Given]:
    """A file, every image of a folder, or a link."""
    if is_url(named):
        return [Given(named, lambda: read_image(named)[0])]
    path = Path(named).expanduser()
    if path.is_dir():
        found = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGES)
        return [Given(p.name, p.read_bytes) for p in found]
    if not path.is_file():
        raise ToldError(f"There is no file at {path}.")
    if path.suffix.lower() in VIDEOS:
        raise ToldError(f"{path.name} is a video: stream(model, source={named!r}) runs one here.")
    return [Given(path.name, path.read_bytes)]


def _answer(given: list[Given], one: Callable[[bytes], Found]) -> list[str | PILImage]:
    """Every image through the model, a few at a time, as words and pictures. One that cannot be read or is refused says so
    and holds up none of the others; when none could be, that is the answer's error."""
    alone = len(given) == 1

    def work(image: Given) -> tuple[Found | None, str, PILImage | None]:
        try:
            data = image.read()
            upright, plain = _upright(data)
            found = one(data if plain else _draw.as_jpeg(upright, 95))
        except (PictographError, OSError, ValueError) as e:
            return None, f"failed: {e}", None
        seen = [replace(s, track=None) for s in seen_of(found.annotations, *upright.size)]
        if alone:
            seen = [replace(s, track=n) for n, s in enumerate(seen, 1)]
        picture = _draw.drawn(
            _draw.as_jpeg(upright, 90), seen, size=1024 if alone else 512, bare=not alone
        )
        words = "; ".join(found.labels) or counted(s.name for s in seen)
        if alone:
            rows = [
                f"#{s.track} {s.name} at {', '.join(f'{v:.2f}' for v in s.box)}, {score(s.confidence)} sure"
                for s in seen[:LISTED]
                if s.box is not None
            ]
            more = len(seen) - len(rows)
            words = "\n".join([words, *rows, *([f"and {more} more"] if more > 0 else [])])
        return found, words, picture

    with ThreadPoolExecutor(AT_ONCE) as pool:
        done = list(pool.map(work, given))
    if all(found is None for found, _, _ in done):
        raise ToldError(f"{given[0].name} {done[0][1]}")
    lines = [
        f"{image.name}: {words}" if alone else f"{n}. {image.name}: {words}"
        for n, (image, (_, words, _)) in enumerate(zip(given, done, strict=True), 1)
    ]
    tiles = [(p, f"{n}. {given[n - 1].name}") for n, (_, _, p) in enumerate(done, 1) if p]
    picture = tiles[0][0] if len(tiles) == 1 else _draw.sheet(tiles)
    return ["\n".join(lines), picture]


def _upright(data: bytes) -> tuple[PILImage, bool]:
    """An image as a person sees it: turned as its camera says, at 8 bits, in RGB. And whether its file says just that,
    so it can be sent as it is."""
    with PILImages.open(io.BytesIO(data)) as opened:
        plain = (
            opened.format in _PLAIN
            and opened.mode in ("L", "RGB")
            and opened.getexif().get(_TURNED, 1) == 1
            and len(data) <= SENT_BYTES
        )
        return to_8bit(ImageOps.exif_transpose(opened) or opened).convert("RGB"), plain


__all__ = ["PredictTools"]
