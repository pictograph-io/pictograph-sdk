"""Keypoint INSTANCE grouping - the SDK's copy of the one grouping rule.

**A joint is a CLASS. ``instance_id`` is the OBJECT.** Three people at seventeen joints
each is fifty-one ``keypoint`` annotations whose ``name``s are the seventeen joint class
names (``nose``, ``left_eye``, …) and whose ``instance_id``s are 1, 2, 3. The edges between
the joints live once per class, on its template, never on an annotation.

It is one shared definition, implemented once per language - the backend copy is the
REFERENCE the other three are ported from:

* backend  → the server's keypoint grouping (the reference)
* editor   → the annotation editor
* SDK      → this module (what ``viz`` draws a pose by, and the COCO reader's flags)
* trainer  → an inline twin in the training-data preprocessor

**Node ORDER is a wire contract.** The template's node ordering is what COCO's
``categories[].keypoints`` array holds and what every ``[x, y, v]`` triplet is positionally
aligned to.

**VISIBILITY is COCO's, verbatim** - 0 = not labelled, 1 = labelled but occluded, 2 = labelled
and visible. v=1 is the one fact a point cannot carry in its geometry, so it rides on the
annotation's ontology ``attributes`` as ``{"occluded": "true"}``; the platform's COCO export
writes it back.

Dependency-free (no numpy), like ``_obb``: the base SDK installs with nothing but
httpx + pydantic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .models.annotation import KeypointAnnotation

if TYPE_CHECKING:
    from .models.annotation import Annotation

__all__ = [
    "OCCLUDED_ATTRIBUTE",
    "VIS_OCCLUDED",
    "VIS_UNLABELED",
    "VIS_VISIBLE",
    "KeypointInstance",
    "group_instances",
    "keypoint_annotations",
    "match_template",
    "slot_instance",
    "template_edge_pairs",
    "template_node_names",
]

VIS_UNLABELED = 0
VIS_OCCLUDED = 1
VIS_VISIBLE = 2

# The ontology attribute that carries COCO's v=1 ("labelled but not visible"), as the backend twin names it
# (``keypoint_instances.OCCLUDED_ATTRIBUTE``).
OCCLUDED_ATTRIBUTE = "occluded"


@dataclass(frozen=True)
class KeypointInstance:
    """One OBJECT on one image: the keypoint annotations that share an ``instance_id``.

    ``instance_id`` is ``None`` for an UNASSOCIATED point - a lone landmark with no
    multi-joint object around it. Each such point is its own instance, so a project that
    only ever places single landmarks (the ``cook-medical`` 4x ``bag_corner`` shape) keeps
    working untouched without anyone assigning ids.
    """

    instance_id: int | None
    points: tuple[KeypointAnnotation, ...]


def has_finite_point(annotation: KeypointAnnotation) -> bool:
    """Whether the point's ``x`` and ``y`` are both finite numbers.

    A point with a NaN or infinite coordinate is DROPPED, not repaired - as the server's
    export and its training preparation drop it (the backend's
    ``keypoint_instances.keypoint_xy`` returns ``None`` for one). The model accepts it
    (``float`` fields allow ``inf`` / ``nan``, and an API answer can carry ``"nan"``), and
    kept it would be drawn nowhere a person could find it.
    """
    return math.isfinite(annotation.keypoint.x) and math.isfinite(annotation.keypoint.y)


def keypoint_annotations(annotations: Iterable[Annotation]) -> list[KeypointAnnotation]:
    """Just the usable ``type == "keypoint"`` annotations, in the order given: a point whose
    coordinate is not finite is dropped (:func:`has_finite_point`), as the backend drops it."""
    return [a for a in annotations if isinstance(a, KeypointAnnotation) and has_finite_point(a)]


def group_instances(
    annotations: Iterable[Annotation],
    template_names: Sequence[str] | None = None,
) -> list[KeypointInstance]:
    """Group one image's keypoint annotations into objects.

    Args:
        annotations: Every annotation on ONE image. Non-keypoint types are ignored.
        template_names: The class template's joint-name ordering, when known. Used only
            to order the points WITHIN an instance, so an export is stable no matter which
            order the editor emitted them in; off-template points keep annotation order
            and sort last. Grouping itself never depends on it.

    Returns:
        Instances sorted by ``instance_id`` ascending, with the ``None``-keyed singletons
        last in annotation order. **The ordering is deterministic**: two runs over the
        same image produce byte-identical output, so a re-export never re-shuffles a
        dataset.
    """
    keyed: dict[int, list[KeypointAnnotation]] = {}
    singletons: list[KeypointAnnotation] = []
    for point in keypoint_annotations(annotations):
        if point.instance_id is None:
            singletons.append(point)
        else:
            keyed.setdefault(point.instance_id, []).append(point)

    index_of = {name: i for i, name in enumerate(template_names or ())}
    spill_rank = len(index_of)

    out = [
        KeypointInstance(
            instance_id=iid,
            # `sorted` is stable, so two points sharing a name keep annotation order -
            # which is what makes the first-wins slot rule below deterministic.
            points=tuple(sorted(keyed[iid], key=lambda p: index_of.get(p.name, spill_rank))),
        )
        for iid in sorted(keyed)
    ]
    out.extend(KeypointInstance(instance_id=None, points=(p,)) for p in singletons)
    return out


def slot_instance(
    points: Sequence[KeypointAnnotation],
    template_names: Sequence[str],
) -> tuple[list[KeypointAnnotation | None], list[KeypointAnnotation]]:
    """Place an instance's points into the template by NAME.

    Returns:
        ``(slots, spilled)``. ``slots`` is positionally aligned to ``template_names``,
        with ``None`` wherever the instance has no point for that joint. ``spilled`` is
        every point that could not take a slot.

    A point SPILLS for one of two reasons, and in neither case is it dropped - it falls
    back to its own arity-1 category, which is today's keypoint-as-class behaviour:

    * its ``name`` is not in the template at all, or
    * its slot is already taken. The editor deliberately allows two annotations of one
      class on ONE instance (that is what the ID bubble's cycle is FOR - two ``ear_l``
      auto-label 1 and 2, and clicking the second makes them one object). COCO has exactly
      one slot per joint name and cannot express that, so the first point in order wins
      the slot and the second spills. Silently overwriting would lose a human-placed
      annotation; silently dropping is the bug this codebase has been bitten by twice.
    """
    slots: list[KeypointAnnotation | None] = [None] * len(template_names)
    index_of = {name: i for i, name in enumerate(template_names)}
    spilled: list[KeypointAnnotation] = []
    for point in points:
        index = index_of.get(point.name)
        if index is None or slots[index] is not None:
            spilled.append(point)
            continue
        slots[index] = point
    return slots, spilled


def template_node_names(template: Mapping[str, Any] | None) -> list[str]:
    """The joint CLASS names a ``project_config`` keypoint-class template declares.

    The template shape is retained verbatim from the old skeleton class option::

        {"nodes": [{"name": "nose", "x": 0.5, "y": 0.06}, ...], "edges": [[15, 13], ...]}

    ``nodes[].x/y`` are normalized [0, 1] template positions - a starting pose for the
    editor, not a constraint - and are irrelevant here.
    """
    if not template:
        return []
    nodes = template.get("nodes")
    if not isinstance(nodes, list):
        return []
    out: list[str] = []
    for node in nodes:
        if isinstance(node, Mapping):
            name = node.get("name")
            if isinstance(name, str) and name:
                out.append(name)
    return out


def template_edge_pairs(template: Mapping[str, Any] | None) -> list[tuple[int, int]]:
    """A template's connectivity, as **0-indexed** pairs into its ``nodes``.

    COCO's own ``categories[].skeleton`` is 1-indexed; that ``+1`` happens exactly once,
    in the COCO writer, and its ``-1`` exactly once in the reader. Do not pre-shift.
    Out-of-range and self-loop pairs are dropped rather than emitted as a broken edge.
    """
    if not template:
        return []
    raw = template.get("edges")
    if not isinstance(raw, list):
        return []
    size = len(template_node_names(template))
    out: list[tuple[int, int]] = []
    for pair in raw:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        try:
            i, j = int(pair[0]), int(pair[1])
        except (TypeError, ValueError):
            continue
        if i == j or not (0 <= i < size) or not (0 <= j < size):
            continue
        out.append((i, j))
    return out


def match_template(
    points: Sequence[KeypointAnnotation],
    templates: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """Which class's template an instance's joints belong to, or ``None``.

      The object class is no longer written on the annotation - a joint is named for its own
      class - so it is recovered by asking which template COVERS the most of the instance's
      joint names. An instance no template covers returns ``None``, and its points export as
      their own arity-1 categories rather than vanishing.

    **Ties break on the order ``templates`` is given in, first match wins**: a caller who builds
    the mapping from the dataset's classes gives them in the project's own order, which is how the
    server's ``keypoint_instances`` and the training's twin break a tie too. Never alphabetically.
    """
    names = {p.name for p in points}
    best: str | None = None
    best_hits = 0
    for class_name in templates:
        hits = len(names & set(template_node_names(templates[class_name])))
        if hits > best_hits:
            best, best_hits = class_name, hits
    return best
