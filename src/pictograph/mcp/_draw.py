"""What an agent looks at: a picture made small, with what was seen drawn on it in Pictograph's own look, and several of
them on one sheet.

A picture is scaled BEFORE it is drawn on, so a label stays readable at the size it is sent: an image costs a model
about its width times its height over 750 tokens, so the default (768 pixels on the longer side) is some 450.
"""

from __future__ import annotations

import io
import math
from typing import TYPE_CHECKING, Any

from PIL import Image as PILImages, ImageDraw, ImageFont

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from PIL.Image import Image as PILImage

    from pictograph.mcp._feed import Seen
    from pictograph.mcp._scenes import Place
    from pictograph.mcp._tracks import Box

SIZE = 768
SMALLEST, LARGEST = 256, 1568
#: Around one object: this much of its own size on every side, and never less than this much of the frame.
MARGIN, LEAST = 0.75, 0.22
#: A line's and a zone's colour when a workflow names none (the engine's own).
LINE, ZONE = "#38bdf8", "#a78bfa"
#: Past this many objects a label is only a number: words would cover the picture.
CROWD = 14


def tokens_of(image: PILImage) -> int:
    """About what an image costs a model to look at."""
    return math.ceil(image.width * image.height / 750)


def around(box: Box) -> Box:
    """The part of a frame to look at an object in: its box with room around it, of the frame's own shape."""
    x, y, w, h = box
    half_w = max(w * (0.5 + MARGIN), LEAST / 2)
    half_h = max(h * (0.5 + MARGIN), LEAST / 2)
    half = min(
        0.5, max(half_w, half_h)
    )  # one fraction on both sides: the crop keeps the frame's shape
    cx, cy = (min(1 - half, max(half, c)) for c in (x + w / 2, y + h / 2))
    return (cx - half, cy - half, 2 * half, 2 * half)


def drawn(
    jpeg: bytes,
    seen: Iterable[Seen],
    *,
    size: int = SIZE,
    places: Iterable[Place] = (),
    colors: Mapping[str, str] | None = None,
    crop: Box | None = None,
    pick: int | None = None,
    grid: bool = False,
    bare: bool = False,
    skeletons: Mapping[str, Mapping[str, Any]] | None = None,
) -> PILImage:
    """A frame with its objects drawn on it, in outline: what is in one keeps its own colours. ``crop``: only this part
    of it (fractions). ``pick``: the object to mark. ``bare``: their shapes without words. ``skeletons``: how a pose's
    joints are joined, by class (a dataset's). A ``size`` past the limits is taken as the nearest."""
    from pictograph.viz import draw_annotations

    size = max(SMALLEST, min(LARGEST, size))
    base: PILImage = PILImages.open(io.BytesIO(jpeg))
    if crop is None:
        base.draft("RGB", (size, size))
    base = base.convert("RGB")
    part = crop or (0.0, 0.0, 1.0, 1.0)
    if crop is not None:
        x, y, w, h = crop
        base = base.crop(
            (
                round(x * base.width),
                round(y * base.height),
                round((x + w) * base.width),
                round((y + h) * base.height),
            )
        )
    scale = size / max(base.width, base.height)
    if crop is None:
        scale = min(1.0, scale)
    base = base.resize(
        (max(1, round(base.width * scale)), max(1, round(base.height * scale))),
        PILImages.Resampling.LANCZOS,
    )
    here = [s for s in seen if s.box is not None and _shown(s.box, part)]
    crowded = len(here) > CROWD
    joints = {n for s in here if s.shape and s.shape.whose is None for n in s.shape.names}
    look: dict[str, Any] = {
        "box": {"fill": 0.0},
        "fill": {"opacity": 0.0},
        "classes": {n: {"label": False} for n in joints},  # the pose's own label says who
    }
    if crowded:
        look["label"] = {"parts": {"name": False}}
    picture = draw_annotations(
        base,
        [a for n, s in enumerate(here) for a in _annotations(n, s, part, base.width, base.height)],
        classification=[
            {"name": s.name, "confidence": s.confidence} for s in seen if s.box is None
        ],
        colors=colors,
        show_labels=not bare,
        show_confidence=not crowded and any(s.confidence < 1 for s in here),
        min_confidence=0.0,
        keypoint_templates=skeletons or None,
        look=look,
    )
    pen = ImageDraw.Draw(picture)
    for place in places:
        _place(pen, place, part, picture.width, picture.height)
    picked = next((s for s in here if pick is not None and s.track == pick), None)
    if picked is not None and picked.box is not None:
        _mark(pen, _on(picked.box, part, picture.width, picture.height))
    if grid:
        _grid(pen, part, picture.width, picture.height)
    return picture


def _shown(box: Box, part: Box) -> bool:
    """Whether any of a box is in a part of the frame (a flat line has no height, and is)."""
    return (
        box[0] <= part[0] + part[2]
        and box[0] + box[2] >= part[0]
        and box[1] <= part[1] + part[3]
        and box[1] + box[3] >= part[1]
    )


def _on(box: Box, part: Box, width: int, height: int) -> tuple[float, float, float, float]:
    """A box of the frame as pixels of the picture, held inside it and never less than one: left, top, right, bottom."""
    left = (box[0] - part[0]) / part[2] * width
    top = (box[1] - part[1]) / part[3] * height
    right, bottom = left + box[2] / part[2] * width, top + box[3] / part[3] * height
    left, top = min(max(0.0, left), width - 2.0), min(max(0.0, top), height - 2.0)
    return (
        left,
        top,
        min(max(left + 1.0, right), width - 1.0),
        min(max(top + 1.0, bottom), height - 1.0),
    )


def _annotations(n: int, s: Seen, part: Box, width: int, height: int) -> list[dict[str, Any]]:
    """An object as the platform writes it, in the picture's own pixels."""
    left, top, right, bottom = _on(s.box or part, part, width, height)
    sure = min(0.999, s.confidence)
    own: dict[str, Any] = {"id": f"{n}", "name": s.name, "confidence": sure}
    if s.track is not None:
        own["attributes"] = {"track_id": str(s.track)}
    box = {"x": left, "y": top, "w": right - left, "h": bottom - top}
    boxed = {**own, "type": "bbox", "bounding_box": box}
    if s.shape is None:
        return [boxed]
    if s.shape.kind == "turned":
        cx, cy, w, h, angle = s.shape.paths[0]
        scale = width / part[2]
        turned = {"w": max(1.0, w * scale), "h": max(1.0, h * scale), "angle": angle % 360}
        return [
            {**boxed, "oriented_box": {**_at(cx, cy, part, width, height, "cx", "cy"), **turned}}
        ]
    paths = [
        [_at(x, y, part, width, height) for x, y in zip(p[::2], p[1::2], strict=True)]
        for p in s.shape.paths
    ]
    if s.shape.kind == "polygon":
        return [{**own, "type": "polygon", "polygon": {"paths": paths}}]
    if s.shape.kind == "polyline":
        return [{**own, "type": "polyline", "polyline": {"path": paths[0]}}]
    whose = s.shape.whose
    points = [
        {
            "type": "keypoint",
            "keypoint": path[0],
            "name": name,
            "instance_id": n + 1 if whose is None else whose,
        }
        for name, path in zip(s.shape.names, paths, strict=True)
    ]
    if s.shape.names == (s.name,):  # a point of its own, labelled as itself
        return [{**own, **points[0]}]
    return [boxed, *({**p, "id": f"{n}.{i}", "confidence": sure} for i, p in enumerate(points))]


def _at(
    x: float, y: float, part: Box, width: int, height: int, xs: str = "x", ys: str = "y"
) -> dict[str, float]:
    """A point of the frame as one of the picture, by the names its annotation gives it."""
    return {xs: (x - part[0]) / part[2] * width, ys: (y - part[1]) / part[3] * height}


def _font(px: int) -> Any:
    return ImageFont.load_default(px)


def _place(pen: ImageDraw.ImageDraw, place: Place, part: Box, width: int, height: int) -> None:
    xs, ys = [x for x, _ in place.points], [y for _, y in place.points]
    if not xs or not _shown((min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)), part):
        return
    pts = [
        ((x - part[0]) / part[2] * width, (y - part[1]) / part[3] * height) for x, y in place.points
    ]
    color = place.color or (ZONE if place.kind == "zone" else LINE)
    stroke = max(2, round(max(width, height) / 320))
    pen.line([*pts, pts[0]] if place.kind == "zone" else pts, fill=color, width=stroke)
    x, y = min(max(4.0, pts[0][0] + 6), width - 60.0), min(max(4.0, pts[0][1] + 5), height - 18.0)
    pen.text((x, y), place.name, fill=color, font=_font(13), stroke_width=2, stroke_fill="#000000")


def _mark(pen: ImageDraw.ImageDraw, at: tuple[float, float, float, float]) -> None:
    left, top, right, bottom = at
    for out, color in ((5, "#000000"), (4, "#ffffff"), (3, "#ffffff"), (2, "#000000")):
        pen.rectangle((left - out, top - out, right + out, bottom + out), outline=color)


def _grid(pen: ImageDraw.ImageDraw, part: Box, width: int, height: int) -> None:
    """The feed's 8 x 8 cells, named along the top and the left."""
    font = _font(12)
    for i in range(9):
        x = (i / 8 - part[0]) / part[2] * width
        y = (i / 8 - part[1]) / part[3] * height
        if 0 <= x <= width:
            pen.line(((x, 0), (x, height)), fill="#ffffff", width=1)
        if 0 <= y <= height:
            pen.line(((0, y), (width, y)), fill="#ffffff", width=1)
        middle_x = ((i + 0.5) / 8 - part[0]) / part[2] * width
        middle_y = ((i + 0.5) / 8 - part[1]) / part[3] * height
        if i < 8 and 0 <= middle_x <= width:
            pen.text(
                (middle_x - 4, 2),
                chr(65 + i),
                fill="#ffffff",
                font=font,
                stroke_width=2,
                stroke_fill="#000000",
            )
        if i < 8 and 0 <= middle_y <= height:
            pen.text(
                (3, middle_y - 7),
                str(i + 1),
                fill="#ffffff",
                font=font,
                stroke_width=2,
                stroke_fill="#000000",
            )


def sheet(
    tiles: Sequence[tuple[PILImage, str]], *, size: int = 1152, columns: int | None = None
) -> PILImage:
    """Several pictures on one, each with its caption under it, in as square a grid as they make."""
    columns = columns or min(len(tiles), max(1, math.ceil(math.sqrt(len(tiles)))))
    width = (size - 6 * (columns - 1)) // columns
    caption = 20
    rows: list[list[tuple[PILImage, str]]] = [
        list(tiles[i : i + columns]) for i in range(0, len(tiles), columns)
    ]
    fitted = []
    for row in rows:
        made = []
        for image, words in row:
            s = width / image.width
            made.append(
                (
                    image.resize(
                        (width, max(1, round(image.height * s))), PILImages.Resampling.LANCZOS
                    )
                    if abs(s - 1) > 0.01
                    else image,
                    words,
                )
            )
        fitted.append(made)
    heights = [max(i.height for i, _ in row) + caption for row in fitted]
    out = PILImages.new("RGB", (size, sum(heights) + 6 * (len(rows) - 1)), "#17181c")
    pen = ImageDraw.Draw(out)
    top = 0
    for row, height in zip(fitted, heights, strict=True):
        for n, (image, words) in enumerate(row):
            left = n * (width + 6)
            out.paste(image, (left, top))
            pen.text(
                (left + 4, top + image.height + 2),
                _clip(words, width - 8),
                fill="#e8e9ed",
                font=_font(13),
            )
        top += height + 6
    return out


def _clip(words: str, width: int) -> str:
    most = max(4, int(width / 7.2))
    return words if len(words) <= most else words[: most - 2] + ".."


def as_jpeg(image: PILImage, quality: int = 82) -> bytes:
    out = io.BytesIO()
    image.save(out, "JPEG", quality=quality, optimize=True)
    return out.getvalue()


__all__ = ["SIZE", "around", "as_jpeg", "drawn", "sheet", "tokens_of"]
