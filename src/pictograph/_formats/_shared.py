"""Geometry the label readers and the metrics share: pure functions over :class:`~pictograph.models.common.Point` and
:class:`~pictograph.models.common.BoundingBox`, with no NumPy, so they work with the base install."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pictograph.models.common import BoundingBox, Point

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pictograph.models.annotation import Annotation


def bbox_from_points(points: Sequence[Point]) -> BoundingBox | None:
    """Axis-aligned enclosing box of ``points``, or ``None`` if degenerate.

    Returns ``None`` when the points span zero width or height (a box needs
    strictly-positive ``w``/``h`` per :class:`BoundingBox`).
    """
    if not points:
        return None
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return None
    return BoundingBox(x=x0, y=y0, w=w, h=h)


def annotation_bbox(ann: Annotation) -> BoundingBox | None:
    """Best-effort ``BoundingBox`` for any annotation type.

    Uses the stored ``bounding_box`` when present, else derives the enclosing
    rectangle from the geometry - for a polygon, over every vertex of every ring,
    as the platform derives it on save (a polygon in pieces is boxed whole).
    Returns ``None`` only for a keypoint (a single point has no positive-area box).
    """
    box = getattr(ann, "bounding_box", None)
    if isinstance(box, BoundingBox):
        return box
    if ann.type == "polygon":
        return bbox_from_points([p for ring in ann.polygon.paths for p in ring])
    if ann.type == "polyline":
        return bbox_from_points(ann.polyline.path)
    return None


def flatten_ring(ring: Sequence[Point]) -> list[float]:
    """``[x0, y0, x1, y1, ...]``: a ring as COCO writes one."""
    return [v for p in ring for v in (p.x, p.y)]


def points_from_flat(coords: Sequence[float]) -> list[Point]:
    """COCO's flat ``[x0, y0, x1, y1, ...]`` as points.

    A trailing odd coordinate (malformed input) is dropped rather than raising.
    """
    return [Point(x=coords[i], y=coords[i + 1]) for i in range(0, len(coords) - 1, 2)]
