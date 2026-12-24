"""Binary mask → Pictograph polygon path conversion.

Mirrors ``_mask_to_polygon`` / ``_mask_to_all_polygons`` from
``pictograph_sam3_service.py`` (same image-diagonal-tuned RDP simplification:
``epsilon = min(0.0036 * perimeter, 0.00216 * image_diagonal)``) so auto-annotate
polygons produced by user-trained models land in the exact same shape as those
produced by SAM3. The 0.0036 coefficient is a backend LOCKSTEP constant (retuned
from 0.002 on 2026-08-28) grep-asserted by ``modal/tests/test_sahi_utils.py``.
"""

from __future__ import annotations

import cv2
import numpy as np

# ── Bounded-resolution contouring (workflow 4K perf, 2026-09-13) ──────────────
# The dominant cost of a segmentation workflow over 4K video was resizing EVERY
# instance mask to full frame (8.3 MP) and running findContours there, ~42x/frame.
# But the emitted polygon is Douglas-Peucker simplified to ~0.00216 * image_diagonal
# (~9.5 px at 4K), so tracing the contour at full 4K is wasted precision. Contour at
# a CAPPED resolution and scale the vertices up: because both approxPolyDP epsilon
# terms scale linearly with resolution, the scaled-up polygon has the SAME simplification
# granularity as one traced at full res - visually identical after simplification - at a
# fraction of the pixel work. A frame at or below the cap is untouched (scale == identity),
# so smaller images (deployment / batch / SDK) stay byte-identical.
SEG_CONTOUR_MAX_SIDE = 1024

# The smallest part of an object kept, a share of its largest ring. Until 2026-12-24 the FIRST ring traced (cv2 starts
# at the bottom of the image) was kept whatever its size: a stray speck under a small object became its outline, and
# under a large one stretched its box. Chosen on 500 COCO images and two RF-DETR Seg models: of the masks with more
# than one ring, boxes under half right fell from 13% to 6% and from 15% to 11%; the frame's floor alone, with the
# largest ring, raised the first to 14% (it drops the real parts of small objects). LOCKSTEP: pictograph-prt
# polygon.hpp kMinPartRatio, both SAM 3 services' _mask_to_all_polygons, the app's in-browser SAM 3 (polygons.ts)
# (modal/tests/test_mask_to_polygon.py runs every Python copy; the app's fixtures and PRT's are made by them).
MIN_PART_RATIO = 0.05


def bounded_mask_size(orig_w: int, orig_h: int, max_side: int | None) -> tuple[int, int]:
    """The (w, h) to contour a mask at so its longest side <= ``max_side`` (aspect
    preserved), or (orig_w, orig_h) when ``max_side`` is falsy or the frame already
    fits. Only ever downscales - a small image is returned unchanged, so the scaled
    polygon path is a no-op there."""
    if not max_side:
        return (orig_w, orig_h)
    longest = max(orig_w, orig_h)
    if longest <= max_side:
        return (orig_w, orig_h)
    s = max_side / float(longest)
    return (max(1, int(round(orig_w * s))), max(1, int(round(orig_h * s))))


def _as_binary_u8(mask: np.ndarray) -> np.ndarray:
    """A mask -> a fresh, writable ``uint8`` 0/1 array, in ONE full-resolution pass.

    ``(mask > 0.5).astype(np.uint8)`` allocates the full-resolution image TWICE -
    once for the bool result, once for the uint8 copy - and both are hot on the
    semantic-seg path, which runs this per class per component.

    A numpy bool array is one byte per element holding exactly 0 or 1, and the
    comparison already returned a fresh C-contiguous buffer, so reinterpreting it
    as ``uint8`` is free and produces byte-identical values. It is a VIEW of an
    array nobody else holds, which is what makes the in-place ``_clear_edges``
    below still safe.
    """
    return (mask > 0.5).view(np.uint8)


def _clear_edges(binary_mask: np.ndarray) -> None:
    """Zero out border pixels in-place so contours don't stick to the edge."""
    binary_mask[0, :] = 0
    binary_mask[-1, :] = 0
    binary_mask[:, 0] = 0
    binary_mask[:, -1] = 0


def mask_to_polygon(
    mask: np.ndarray, scale: tuple[float, float] = (1.0, 1.0)
) -> list[dict[str, float]]:
    """Convert a binary mask to a single polygon path (outer contour only).

    Returns the vertices of the largest contour as ``[{"x", "y"}, ...]``,
    simplified with Douglas-Peucker at the canonical Pictograph tolerance.
    Returns an empty list if no contour found.

    ``scale`` = (sx, sy) multiplies the output coordinates - used when the mask was
    contoured at a reduced resolution and the polygon must land in full-frame pixels
    (default (1, 1) = no scaling, byte-identical to before).
    """
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[..., 0]

    binary_mask = (mask > 0.5).astype(np.uint8)
    _clear_edges(binary_mask)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    largest = max(contours, key=cv2.contourArea)
    h, w = binary_mask.shape[:2]
    image_diagonal = (h * h + w * w) ** 0.5
    epsilon = min(0.0036 * cv2.arcLength(largest, True), 0.00216 * image_diagonal)
    simplified = cv2.approxPolyDP(largest, epsilon, True)
    if len(simplified) < 3:
        # A degenerate mask (a thin line / tiny blob) can simplify to 1-2 points,
        # which is NOT a valid polygon (>=3 vertices). Emit no polygon rather than
        # an invalid one - mirrors mask_to_all_polygons' >=3 guard, the SDK
        # auto-annotate guard, and the editor's sam3Rings check, and the caller
        # already treats [] as "no contour".
        return []
    sx, sy = scale
    return [{"x": float(pt[0][0]) * sx, "y": float(pt[0][1]) * sy} for pt in simplified]


def mask_to_all_polygons(
    mask: np.ndarray,
    min_area_ratio: float = 0.002,
    scale: tuple[float, float] = (1.0, 1.0),
) -> dict | None:
    """Convert a binary mask to a Pictograph polygon annotation body with holes.

    Uses ``RETR_TREE`` so outer contours *and* inner holes are all captured as
    separate rings in a single annotation; the frontend renders them with the
    even-odd fill rule. A ring counts when its area is at least ``min_area_ratio``
    of the image or :data:`MIN_PART_RATIO` of the object's largest ring, whichever
    is smaller: an object's own parts (somebody behind a pole) are kept, a stray
    speck is not. Returns ``None`` if no qualifying contour exists, or a
    dict ``{"bounding_box": {...}, "polygon": {"paths": [[{x,y}, ...], ...]}}``
    on success. Caller supplies ``id`` / ``name`` / ``type`` wrapper fields.

    ``scale`` = (sx, sy) multiplies every output coordinate + the bounding box, so a
    mask contoured at a REDUCED resolution lands in full-frame pixels. The RDP
    simplification runs at the reduced resolution, where both epsilon terms scale
    linearly with resolution, so the scaled-up polygon carries the SAME visual
    simplification granularity as one traced at full resolution. Default (1, 1) is
    a no-op (byte-identical to the pre-2026-09-13 behavior).
    """
    sx, sy = scale
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[..., 0]

    binary_mask = _as_binary_u8(mask)
    _clear_edges(binary_mask)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    img_h, img_w = binary_mask.shape[:2]
    image_diagonal = (img_h * img_h + img_w * img_w) ** 0.5
    diagonal_eps_cap = 0.00216 * image_diagonal
    # A ring is kept for its size, never for its place: at least ``min_area_ratio`` of the image or, of an object
    # smaller than that, a visible share of its largest (MIN_PART_RATIO).
    areas = [cv2.contourArea(contour) for contour in contours]
    smallest = min(img_h * img_w * min_area_ratio, MIN_PART_RATIO * max(areas))

    all_paths: list[list[dict[str, float]]] = []
    global_min_x = float("inf")
    global_min_y = float("inf")
    global_max_x = 0
    global_max_y = 0

    for contour, area in zip(contours, areas):
        if area < smallest:
            continue

        epsilon = min(0.0036 * cv2.arcLength(contour, True), diagonal_eps_cap)
        simplified = cv2.approxPolyDP(contour, epsilon, True)
        if len(simplified) < 3:
            continue

        points = [{"x": float(pt[0][0]), "y": float(pt[0][1])} for pt in simplified]
        all_paths.append(points)

        x, y, w, h = cv2.boundingRect(simplified)
        global_min_x = min(global_min_x, int(x))
        global_min_y = min(global_min_y, int(y))
        global_max_x = max(global_max_x, int(x) + int(w))
        global_max_y = max(global_max_y, int(y) + int(h))

    if not all_paths:
        return None

    if sx != 1.0 or sy != 1.0:
        # Contoured at reduced resolution - lift every vertex + the bbox into full-frame px.
        all_paths = [[{"x": p["x"] * sx, "y": p["y"] * sy} for p in ring] for ring in all_paths]
        bx0, by0 = global_min_x * sx, global_min_y * sy
        bx1, by1 = global_max_x * sx, global_max_y * sy
    else:
        bx0, by0, bx1, by1 = global_min_x, global_min_y, global_max_x, global_max_y

    return {
        "bounding_box": {"x": bx0, "y": by0, "w": bx1 - bx0, "h": by1 - by0},
        "polygon": {"paths": all_paths},
    }


# A noisy / low-quality semantic-seg model fragments a class mask into hundreds
# or thousands of tiny connected components. Without a real area floor + a hard
# cap this emits thousands of junk polygons per image (measured LIVE: 4289 on
# one 640×513 image from an 11%-mIoU model, warm latency 8.5s) that pollute
# annotations_json and hammer both the deployment /predict path and the batch
# auto-annotate path (both reach this through the shared single-image dispatch).
# Keep only components above the area floor, and at most this many (largest
# first); a per-image, per-class instance count in the hundreds is already
# extreme (a dense crowd), the thousands are always noise.
MAX_INSTANCES_PER_CLASS = 300


def mask_to_instance_polygons(
    mask: np.ndarray,
    min_area_ratio: float = 0.002,
    max_instances: int = MAX_INSTANCES_PER_CLASS,
    scale: tuple[float, float] = (1.0, 1.0),
    score_map: np.ndarray | None = None,
) -> list[dict]:
    """Split a class mask into per-instance polygon annotation bodies.

    Each connected component in the binary mask becomes its own annotation:
    holes inside a component are preserved as additional rings within that
    annotation's ``polygon.paths``, but spatially-distinct components are
    returned as separate entries in the list.

    Components below ``min_area_ratio`` of the image are dropped as noise (if
    NONE qualify, the single largest is kept so a legitimately-small lone object
    still yields a polygon), and at most ``max_instances`` are returned (largest
    first). ``connectedComponentsWithStats`` gives per-component area in one pass,
    so the area floor is applied HERE - previously it was silently defeated,
    because ``mask_to_all_polygons`` called on a single-component mask hits its
    "keep the largest contour" fallback and never actually filtered by area.

    Used by semantic segmentation where a single class mask may contain
    multiple disjoint objects that should each be their own annotation.

    ``score_map`` (optional, the mask's shape): each body then carries
    ``"confidence"``, the highest value of the map over its component's pixels -
    an anomaly model's region score (inference_wrappers/anomaly_wrapper.py,
    LOCKSTEP pictograph-prt). Without it the bodies are exactly as before.
    """
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[..., 0]

    binary_mask = _as_binary_u8(mask)
    _clear_edges(binary_mask)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return []

    img_h, img_w = binary_mask.shape[:2]
    area_threshold = img_h * img_w * min_area_ratio
    # (label_id, pixel_area) for every real component (label 0 is background).
    comps = [(i, int(stats[i, cv2.CC_STAT_AREA])) for i in range(1, num_labels)]
    qualifying = [c for c in comps if c[1] >= area_threshold]
    if not qualifying:
        # Nothing clears the floor - keep the single largest so a small lone
        # object (or a whole-image-below-threshold mask) still yields a polygon.
        qualifying = [max(comps, key=lambda t: t[1])]
    # Largest first, then cap - thousands of instances per class are never useful.
    qualifying.sort(key=lambda t: t[1], reverse=True)
    if len(qualifying) > max_instances:
        qualifying = qualifying[:max_instances]

    results: list[dict] = []
    for label_id, _area in qualifying:
        component = (labels == label_id).view(np.uint8)
        poly_body = mask_to_all_polygons(component, min_area_ratio=min_area_ratio, scale=scale)
        if poly_body is not None:
            if score_map is not None:
                poly_body["confidence"] = float(np.asarray(score_map)[component.astype(bool)].max())
            results.append(poly_body)
    return results
