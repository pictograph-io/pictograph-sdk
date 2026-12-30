"""A COCO detection / segmentation / keypoint JSON as Pictograph annotations.

:func:`from_coco` groups them by image file name, ready for ``client.annotations.save`` / ``bulk_save``.

- COCO ``bbox`` is ``[x, y, w, h]`` (top-left + size) - identical to
  :class:`~pictograph.models.common.BoundingBox`, so boxes carry over exactly.
- A COCO polygon ``segmentation`` is a list of flat coordinate rings: ONE
  object's pieces. They become the paths of ONE :class:`PolygonAnnotation`
  (filled even-odd, which for separate pieces is the same as COCO's union), so
  an object split by an occluder stays one object.
- **RLE** (``segmentation`` is a dict: COCO's crowd regions, and the platform's
  own export of a polygon with holes) is traced into one polygon, holes included,
  by :func:`~pictograph._formats.trace_mask` - which needs NumPy + OpenCV
  (``pip install "pictograph[inference]"``). Without them, or for a malformed
  mask, the annotation is listed in :attr:`CocoImport.unconverted`, never
  replaced by its box.
- Priority when an annotation carries several geometries: visible ``keypoints``
  → segmentation → ``bbox``.

**Keypoints are INSTANCE-grouped.** One COCO annotation is one OBJECT, so a pose
category's ``[x, y, v]`` triplets become one ``keypoint`` annotation per placed
joint - each named for the JOINT's own class, all sharing an ``instance_id``.
There is no ``skeleton`` annotation type; the connectivity lives once per class,
as a template, and travels on :attr:`CocoImport.keypoint_templates`.

**Keypoint visibility is kept.** COCO's flag is carried verbatim (0 = not labelled,
1 = labelled but occluded, 2 = visible): ``v == 1`` becomes the ontology attribute
``{"occluded": "true"}`` on that joint - the one fact a bare point cannot hold in its
geometry - and the platform's COCO export writes it back as 1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pictograph._keypoint import OCCLUDED_ATTRIBUTE, VIS_OCCLUDED, VIS_UNLABELED, VIS_VISIBLE
from pictograph.models.annotation import (
    Annotation,
    BBoxAnnotation,
    KeypointAnnotation,
    PolygonAnnotation,
    PolygonGeometry,
)
from pictograph.models.common import BoundingBox, Point

from ._shared import annotation_bbox, flatten_ring, points_from_flat

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


@dataclass
class CocoImport:
    """Result of :func:`from_coco`.

    Attributes:
        annotations: ``file_name`` → the list of :data:`Annotation` on that image.
            Feed a single entry to ``client.annotations.save`` (after resolving the
            image id) or the whole map - one list per image - to ``bulk_save``.
        class_names: The distinct class names seen, in COCO ``category`` id order -
            use them to create/extend the destination project's class list. A pose
            category contributes its own name AND its joint names, in template order:
            the imported annotations are named for the JOINTS, so a project created
            without them would have every keypoint referencing a class it does not
            declare.
        keypoint_templates: Class name → ``{"nodes": [{"name": ...}], "edges": [[i, j]]}``
            for every pose category, ready to put on that class in ``project_config``.
            ``edges`` come back **0-indexed** (COCO's are 1-indexed; the ``-1`` happens
            once, here). COCO carries no template LAYOUT, so ``nodes`` have only a
            ``name`` - add normalized ``x``/``y`` if you want an editor starting pose.
        unconverted: One line per COCO annotation that could not be converted and
            is NOT in ``annotations`` (an RLE mask without NumPy + OpenCV installed,
            or a malformed one) - never silently replaced by its box.
    """

    annotations: dict[str, list[Annotation]] = field(default_factory=dict)
    class_names: list[str] = field(default_factory=list)
    keypoint_templates: dict[str, dict[str, Any]] = field(default_factory=dict)
    unconverted: list[str] = field(default_factory=list)


def _load(coco: dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(coco, (str, Path)):
        with Path(coco).expanduser().open(encoding="utf-8") as fh:
            loaded: Any = json.load(fh)
        if not isinstance(loaded, dict):
            raise ValueError("COCO JSON must be an object at the top level.")
        return loaded
    return coco


def _point(
    name: str,
    x: float,
    y: float,
    confidence: float,
    kp_id: str | None,
    instance_id: int | None,
    attributes: dict[str, object] | None = None,
) -> KeypointAnnotation:
    kwargs: dict[str, Any] = {
        "name": name,
        "keypoint": Point(x=x, y=y),
        "confidence": confidence,
        "instance_id": instance_id,
    }
    if kp_id is not None:
        kwargs["id"] = kp_id
    # Only a non-empty map - an absent one keeps the model's legacy `[]` default, so a
    # point with nothing to say stays byte-identical to what this emitted before.
    if attributes:
        kwargs["attributes"] = attributes
    return KeypointAnnotation(**kwargs)


def _keypoint_annotations(
    kps: Sequence[float],
    joint_names: Sequence[str],
    name: str,
    confidence: float,
    base_id: str | None,
    instance_id: int,
    attributes: dict[str, object] | None = None,
) -> list[Annotation]:
    """Expand one COCO ``keypoints`` entry into per-joint annotations (v > 0).

    **One COCO annotation is one OBJECT**, so every point produced here shares an
      ``instance_id`` - that grouping is the entire supervision signal for a top-down
      keypoint head, and expanding into N *unassociated* points (what the reader used to do
      for a non-pose category) throws it away.

      ``joint_names`` is the category's ``keypoints`` array: the joint CLASS names the
      triplets are positionally aligned to. When it names more than one joint, each point
      takes its JOINT's name. When the category does not declare joint names at all, every
      point falls back to the category name - the arity-1 / keypoint-as-class shape.

      ``v == 0`` means never placed (the module docstring explains why the coordinate beside
      it is meaningless), so those triplets produce no annotation at all. Under the instance
      model that costs nothing: the exporter re-slots by NAME, not by list position, so an
      absent joint cannot shift the ones that are present.

      ``v == 1`` means labelled but OCCLUDED, and that is the one fact a bare point cannot
      carry in its geometry - so it rides on the ontology attribute ``{"occluded": "true"}``,
      the encoding :func:`pictograph._keypoint.point_visibility` reads back on export. Drop
      it here and the round trip is lossy in the other direction: the flag is thrown away on
      the way IN, and every occluded joint comes back out as v=2.

      ``attributes`` are the COCO annotation's own ontology attributes, inherited by each
      point of the instance (a COCO annotation is one object, so it carries one attribute
      set); the per-joint ``occluded`` is layered on top of them. This is the exact shape of
      the backend importer's ``import_formats._common.make_keypoint_instance``.

      A lone point (one placed joint, no joint-name array) stays UNASSOCIATED - it is a
      landmark, not an object, and Pictograph's own lone-keypoint export round-trips
      unchanged.
    """
    placed: list[tuple[int, float, float, int]] = []
    for slot, i in enumerate(range(0, len(kps) - 2, 3)):
        x, y, v = kps[i], kps[i + 1], kps[i + 2]
        try:
            # COCO defines exactly 0/1/2; clamp anything else rather than trusting it into
            # the pipeline, and degrade an unreadable flag to "not labelled" (the backend
            # importer does both).
            visibility = max(VIS_UNLABELED, min(VIS_VISIBLE, int(v)))
        except (TypeError, ValueError):
            continue
        if visibility == VIS_UNLABELED:
            continue
        placed.append((slot, float(x), float(y), visibility))
    if not placed:
        return []

    # A single point from a category with no joint-name array is a lone landmark.
    lone = len(placed) == 1 and len(joint_names) <= 1
    inherited: dict[str, object] = dict(attributes) if attributes else {}
    out: list[Annotation] = []
    for idx, (slot, x, y, visibility) in enumerate(placed):
        joint = joint_names[slot] if slot < len(joint_names) and len(joint_names) > 1 else name
        point_attributes = dict(inherited)
        if visibility == VIS_OCCLUDED:
            point_attributes[OCCLUDED_ATTRIBUTE] = "true"
        out.append(
            _point(
                joint,
                x,
                y,
                confidence,
                f"{base_id}-{idx}" if base_id else None,
                None if lone else instance_id,
                point_attributes or None,
            )
        )
    return out


def _polygon_annotation(
    seg: list[Any], name: str, confidence: float, base_id: str | None
) -> PolygonAnnotation | None:
    """A COCO polygon ``segmentation`` (a list of flat rings) to ONE annotation.

    COCO's list is one object's pieces (an object split by an occluder, or the
    platform's own export of a polygon in several pieces), so every ring is a path
    of the same polygon, filled even-odd - never one annotation per ring, which
    turned one occluded car into two.
    """
    rings: list[list[Point]] = []
    for ring_coords in seg:
        if not isinstance(ring_coords, list) or len(ring_coords) < 6:
            continue
        pts = points_from_flat([float(c) for c in ring_coords])
        if len(pts) >= 3:
            rings.append(pts)
    if not rings:
        return None
    geometry = PolygonGeometry(paths=rings)
    kwargs: dict[str, Any] = {
        "name": name,
        "polygon": geometry,
        "bounding_box": annotation_bbox(PolygonAnnotation(name=name, polygon=geometry)),
        "confidence": confidence,
    }
    if base_id is not None:
        kwargs["id"] = base_id
    return PolygonAnnotation(**kwargs)


def _rle_annotation(
    seg: Mapping[str, Any], name: str, confidence: float, base_id: str | None
) -> PolygonAnnotation | None:
    """A COCO RLE ``segmentation`` to ONE polygon annotation, traced at the platform's
    mask tolerance, as ``pictograph._formats.trace_mask`` does. ``None`` when no polygon can
    hold any of it. Raises ImportError without NumPy + OpenCV, ValueError on a
    malformed RLE."""
    from pictograph._formats._mask import trace_rle

    traced = trace_rle(seg)
    if not traced.rings:
        return None
    return _polygon_annotation([flatten_ring(r) for r in traced.rings], name, confidence, base_id)


def from_coco(coco: dict[str, Any] | str | Path) -> CocoImport:
    """Parse a COCO dataset into Pictograph annotations grouped by image file name.

    Args:
        coco: A parsed COCO dict, or a path / JSON string to one. Must have the
            standard ``images`` / ``annotations`` / ``categories`` arrays.

    Returns:
        A :class:`CocoImport` - ``annotations`` (``file_name`` → annotations), the
        ordered ``class_names``, and the ``keypoint_templates`` recovered from any
        pose categories.

    Raises:
        ValueError: The payload is not a COCO object.

    Example:
        >>> imp = from_coco("instances_val.json")  # doctest: +SKIP
        >>> project = client.datasets.create(  # doctest: +SKIP
        ...     "my-set", classes=[{"name": n, "type": "bbox"} for n in imp.class_names]
        ... )
        >>> ids = {img.filename: img.id for img in client.images.iter(project.id)}  # doctest: +SKIP
        >>> for fname, anns in imp.annotations.items():  # doctest: +SKIP
        ...     client.annotations.save(ids[fname], anns)
    """
    data = _load(coco)
    categories: dict[int, str] = {int(c["id"]): str(c["name"]) for c in data.get("categories", [])}
    # A pose category carries its joint NAMES (the array every triplet is positionally
    # aligned to) and its connectivity graph. Both are needed to rebuild the grouping
    # rather than a bag of points, and neither is present on a detection category.
    category_keypoints: dict[int, list[str]] = {
        int(c["id"]): [str(k) for k in c["keypoints"]]
        for c in data.get("categories", [])
        if isinstance(c.get("keypoints"), list) and c["keypoints"]
    }
    category_skeletons: dict[int, list[list[int]]] = {
        int(c["id"]): [[int(a), int(b)] for a, b in c["skeleton"] if True]
        for c in data.get("categories", [])
        if isinstance(c.get("skeleton"), list) and c["skeleton"]
    }
    images: dict[int, str] = {int(im["id"]): str(im["file_name"]) for im in data.get("images", [])}

    result = CocoImport()
    # Preserve COCO category-id order for a stable, reproducible class list. A pose
    # category also contributes its JOINT classes - the annotations it produces are named
    # for the joints, so a project created from `class_names` alone would be missing every
    # class its own keypoints reference.
    for cid in sorted(categories):
        result.class_names.append(categories[cid])
        joints = category_keypoints.get(cid, [])
        if len(joints) > 1:
            result.keypoint_templates[categories[cid]] = {
                # COCO carries no template LAYOUT - only the ordering - so nodes come back
                # with a name and nothing else.
                "nodes": [{"name": j} for j in joints],
                # COCO's `skeleton` is 1-INDEXED into `keypoints`; ours is 0-indexed. The
                # -1 happens here, exactly once, mirroring the +1 in the writer.
                "edges": [
                    [i - 1, j - 1]
                    for i, j in category_skeletons.get(cid, [])
                    if i != j and 1 <= i <= len(joints) and 1 <= j <= len(joints)
                ],
            }
            result.class_names.extend(j for j in joints if j not in result.class_names)

    # `instance_id` is 1-based and scoped to the IMAGE, so the counter restarts per image.
    instance_counter: dict[str, int] = {}

    for ann in data.get("annotations", []):
        image_id = ann.get("image_id")
        cat_id = ann.get("category_id")
        if image_id is None or int(image_id) not in images:
            continue
        name = categories.get(int(cat_id)) if cat_id is not None else None
        if name is None:
            continue
        confidence = float(ann.get("score", 1.0))
        base_id = str(ann["id"]) if "id" in ann else None
        filename = images[int(image_id)]
        # Preserve COCO per-annotation ontology attributes (a {name: value} object).
        coco_attrs = ann.get("attributes")
        ann_attrs = coco_attrs if isinstance(coco_attrs, dict) and coco_attrs else None

        built: list[Annotation] = []
        # Keypoints INHERIT the annotation's attributes point by point (so the per-joint
        # `occluded` from `v == 1` can layer on top); every other geometry takes them
        # wholesale below. Without this flag the wholesale copy would overwrite - and lose
        # - the visibility the reader just recovered.
        attributes_inherited = False
        kps = ann.get("keypoints")
        seg = ann.get("segmentation")
        bbox = ann.get("bbox")
        if isinstance(kps, list) and any(kps[i + 2] > 0 for i in range(0, len(kps) - 2, 3)):
            next_id = instance_counter.get(filename, 0) + 1
            built = _keypoint_annotations(
                kps,
                category_keypoints.get(int(cat_id), []) if cat_id is not None else [],
                name,
                confidence,
                base_id,
                next_id,
                ann_attrs,
            )
            attributes_inherited = True
            # A lone landmark stays UNASSOCIATED, so it must not consume an id - otherwise
            # the first real object on the image would come back numbered 2.
            if any(getattr(a, "instance_id", None) == next_id for a in built):
                instance_counter[filename] = next_id
        elif isinstance(seg, list) and seg:
            poly = _polygon_annotation(seg, name, confidence, base_id)
            built = [poly] if poly is not None else []
        elif isinstance(seg, dict) and "counts" in seg and "size" in seg:
            # A mask (COCO's crowd regions, and the platform's own export of a
            # polygon with holes). Traced, or reported: its box is not its shape.
            try:
                poly = _rle_annotation(seg, name, confidence, base_id)
            except (ImportError, ValueError, KeyError, TypeError) as exc:
                result.unconverted.append(
                    f"{filename}: annotation {base_id or '?'} ({name}): RLE mask not converted: {exc}"
                )
                continue
            built = [poly] if poly is not None else []
            if not built:
                result.unconverted.append(
                    f"{filename}: annotation {base_id or '?'} ({name}): RLE mask holds no polygon"
                )
                continue
        if not built and isinstance(bbox, list) and len(bbox) == 4:
            x, y, w, h = (float(v) for v in bbox)
            if w > 0 and h > 0:
                kwargs: dict[str, Any] = {
                    "name": name,
                    "bounding_box": BoundingBox(x=x, y=y, w=w, h=h),
                    "confidence": confidence,
                }
                if base_id is not None:
                    kwargs["id"] = base_id
                built = [BBoxAnnotation(**kwargs)]
        if built:
            if ann_attrs is not None and not attributes_inherited:
                built = [a.model_copy(update={"attributes": ann_attrs}) for a in built]
            result.annotations.setdefault(filename, []).extend(built)

    return result
