"""Ground-truth masks to Pictograph polygons: COCO RLE decoding and the mask tracer.

A mask that IS the label (a dataset's ground truth, not a model's prediction)
becomes ONE polygon annotation per instance: its separate pieces and its holes are
rings of that one polygon, filled even-odd. Each ring is traced by OpenCV at the
platform's mask tolerance, ``min(0.0036 x perimeter, 0.00216 x image diagonal)``
(the same constants as the platform's model-mask tracer), but unlike a model's mask
nothing is cleared at the frame border and nothing is dropped for its size: a
contour too small for the tolerance keeps its exact traced outline, and only a
contour no polygon can hold (fewer than 3 points, or no area) is left out, counted
in :attr:`MaskTrace.dropped`.

Rings come out largest outer boundary first, then the other pieces, then the holes,
so a reader that takes ``paths[0]`` as "the outline" gets the main body.

Needs NumPy and OpenCV: ``pip install "pictograph[inference]"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pictograph.models.common import Point

if TYPE_CHECKING:
    from collections.abc import Mapping

#: The platform's mask tolerance (LOCKSTEP the platform's model-mask tracer).
EPS_PERIMETER = 0.0036
EPS_DIAGONAL = 0.00216

# A run length's characters (5 bits each): 12 is what 64-bit arithmetic holds.
_MAX_RUN_CHARS = 12

_NEEDS = 'needs NumPy and OpenCV: pip install "pictograph[inference]"'


def _np_cv2() -> tuple[Any, Any]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise ImportError(f"Tracing a mask {_NEEDS}") from exc
    return np, cv2


@dataclass(frozen=True)
class MaskTrace:
    """One instance mask, traced.

    Attributes:
        rings: The polygon's rings, in frame pixels: the largest outer boundary,
            then the other pieces, then the holes. Empty when no polygon can hold
            any part of the mask.
        dropped: Contours left out because no polygon can hold them (under 3
            points or zero area; at most a pixel or two wide).
    """

    rings: list[list[Point]] = field(default_factory=list)
    dropped: int = 0


def _counts_from_string(s: str) -> Any:
    """COCO's compressed RLE string to run lengths (pycocotools ``rleFrString``): 5 bits a
    character, the sixth set while a number goes on, its last character's fifth the sign,
    and each length from the fourth on kept as its difference from the one two before."""
    np, _ = _np_cv2()
    chars = np.frombuffer(s.encode("ascii"), np.uint8).astype(np.int64) - 48
    if not chars.size:
        return chars
    last = np.flatnonzero((chars & 0x20) == 0)
    if not last.size or last[-1] != chars.size - 1:
        raise ValueError("RLE counts string ends inside a run length")
    first = np.concatenate(([0], last[:-1] + 1))
    length = last - first + 1
    if int(length.max()) > _MAX_RUN_CHARS:
        raise ValueError("RLE counts string holds a run length no mask has")
    place = np.arange(chars.size) - np.repeat(first, length)
    counts = np.add.reduceat((chars & 0x1F) << (5 * place), first)
    counts -= np.where(chars[last] & 0x10, np.left_shift(1, 5 * length), 0)
    for chain in (counts[1::2], counts[2::2]):
        np.cumsum(chain, out=chain)
    return counts


def _runs(segmentation: Mapping[str, Any]) -> tuple[int, int, Any]:
    """A COCO RLE ``segmentation`` as ``(h, w, run lengths)``, checked to cover the mask."""
    np, _ = _np_cv2()
    raw = segmentation["counts"]
    if isinstance(raw, bytes):
        raw = raw.decode("ascii")
    try:
        h, w = (int(v) for v in segmentation["size"])
        runs = (
            _counts_from_string(raw)
            if isinstance(raw, str)
            else np.array([int(c) for c in raw], dtype=np.int64)
        )
    except OverflowError:  # an infinity, or an integer past 64 bits
        raise ValueError("a size or a run length no mask has") from None
    # each run within the mask BEFORE they are added up, so that the sum cannot wrap
    if runs.size and (int(runs.min()) < 0 or int(runs.max()) > h * w):
        raise ValueError(f"RLE runs do not fit a {h}x{w} mask")
    if h < 0 or w < 0 or int(runs.sum()) != h * w:
        raise ValueError(f"RLE runs cover {int(runs.sum())} pixels, the mask is {h}x{w} = {h * w}")
    return h, w, runs


def decode_rle(segmentation: Mapping[str, Any]) -> Any:
    """A COCO RLE ``segmentation`` (``{"size": [h, w], "counts": ...}``) to a boolean
    ``(h, w)`` NumPy mask.

    ``counts`` is either COCO's compressed string or the uncompressed list of run
    lengths; runs alternate background / foreground, column-major, starting with
    background (pycocotools' layout).

    Raises:
        ValueError: The runs do not cover exactly ``h x w`` pixels.
        ImportError: NumPy is not installed.
    """
    np, _ = _np_cv2()
    h, w, runs = _runs(segmentation)
    return np.repeat(np.arange(runs.size) % 2 == 1, runs).reshape((h, w), order="F")


def _shoelace(ring: Any) -> float:
    np, _ = _np_cv2()
    x = ring[:, 0].astype(np.float64)
    y = ring[:, 1].astype(np.float64)
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def trace_mask(
    mask: Any, *, diagonal: float | None = None, offset: tuple[int, int] = (0, 0)
) -> MaskTrace:
    """Trace one instance's mask into the rings of ONE polygon.

    Args:
        mask: A 2-D array; non-zero pixels are the instance.
        diagonal: The image diagonal the tolerance is relative to. Defaults to the
            mask's own; pass the full frame's when ``mask`` is a crop of it.
        offset: ``(x, y)`` added to every vertex - the crop's origin in the frame.

    Returns:
        A :class:`MaskTrace`. Traced in a crop of the mask's bounding box with a
        1 px margin: the same contours a full-frame trace finds, since outside the
        mask reads as background either way.
    """
    np, _ = _np_cv2()
    binary = (np.asarray(mask) != 0).astype(np.uint8)
    if binary.ndim != 2:
        raise ValueError(f"mask has shape {binary.shape}, expected 2-D")
    h, w = binary.shape
    if diagonal is None:
        diagonal = float((h * h + w * w) ** 0.5)
    ys, xs = np.nonzero(binary)
    if ys.size == 0:
        return MaskTrace()
    y0, y1 = max(int(ys.min()) - 1, 0), min(int(ys.max()) + 2, h)
    x0, x1 = max(int(xs.min()) - 1, 0), min(int(xs.max()) + 2, w)
    crop = np.ascontiguousarray(binary[y0:y1, x0:x1])
    return _rings(crop, (x0 + int(offset[0]), y0 + int(offset[1])), diagonal)


def trace_rle(segmentation: Mapping[str, Any]) -> MaskTrace:
    """``trace_mask(decode_rle(segmentation))`` at the cost of the mask, not of its photo.

    The photo is never painted: the mask's box comes from the runs, and only it (and a
    1 px margin) is drawn and traced. A segment-everything file has thousands of small
    masks on one photo, and painting the photo for each took minutes.
    """
    h, w, runs = _runs(segmentation)
    box = _box(h, w, runs)
    return _rings(*box, float((h * h + w * w) ** 0.5)) if box else MaskTrace()


def _box(h: int, w: int, runs: Any) -> tuple[Any, tuple[int, int]] | None:
    """The mask's own box with a 1 px margin, painted from its runs, and where its corner
    lies in the photo ``(x, y)``. None for an empty mask."""
    np, _ = _np_cv2()
    ends = np.cumsum(runs)
    start, stop = ends[0::2][: ends.size // 2], ends[1::2]
    drawn = stop > start
    start, stop = start[drawn], stop[drawn]
    if not start.size:
        return None
    col, row, last_col = start // h, start % h, (stop - 1) // h
    if (col != last_col).any():  # a run past its column's end holds the last row and the first
        y0, y1 = 0, h
    else:
        y0, y1 = max(int(row.min()) - 1, 0), min(int(((stop - 1) % h).max()) + 2, h)
    x0, x1 = max(int(col[0]) - 1, 0), min(int(last_col[-1]) + 2, w)
    # The same runs in the box's own column-major order (a run past its column's end keeps
    # its length: the box is then the photo's full height), the background between them.
    high, wide = y1 - y0, x1 - x0
    at = (col - x0) * high + (row - y0)
    length = stop - start
    fill = np.empty(2 * at.size + 1, np.int64)
    fill[1::2] = length
    fill[0] = at[0]
    fill[2:-1:2] = at[1:] - (at[:-1] + length[:-1])
    fill[-1] = high * wide - int(at[-1] + length[-1])
    ink = np.zeros(fill.size, np.uint8)
    ink[1::2] = 1
    return np.ascontiguousarray(np.repeat(ink, fill).reshape(wide, high).T), (x0, y0)


def _rings(image: Any, corner: tuple[int, int], diagonal: float) -> MaskTrace:
    """The one polygon in ``image`` (0 / 1), which lies at ``corner`` of its photo."""
    _, cv2 = _np_cv2()
    contours, hierarchy = cv2.findContours(
        image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE, offset=corner
    )
    outers: list[tuple[float, Any]] = []
    holes: list[tuple[float, Any]] = []
    dropped = 0
    for i, contour in enumerate(contours):
        ring = _ring_for(contour, diagonal, cv2)
        if ring is None:
            dropped += 1
            continue
        depth, parent = 0, int(hierarchy[0][i][3])
        while parent != -1:
            depth += 1
            parent = int(hierarchy[0][parent][3])
        (outers if depth % 2 == 0 else holes).append((_shoelace(ring), ring))
    if not outers:
        return MaskTrace(rings=[], dropped=dropped + len(holes))
    outers.sort(key=lambda t: -t[0])
    holes.sort(key=lambda t: -t[0])
    rings = [[Point(x=float(px), y=float(py)) for px, py in r.tolist()] for _, r in outers + holes]
    return MaskTrace(rings=rings, dropped=dropped)


def _ring_for(contour: Any, diagonal: float, cv2: Any) -> Any:
    """A contour to a ring at the platform tolerance, or None when no polygon can
    hold it. A contour too small for the tolerance keeps its exact traced outline."""
    eps = min(EPS_PERIMETER * cv2.arcLength(contour, True), EPS_DIAGONAL * diagonal)
    for candidate in (cv2.approxPolyDP(contour, eps, True), contour):
        ring = candidate.reshape(-1, 2)
        if len(ring) >= 3 and _shoelace(ring) > 0:
            return ring
    return None
