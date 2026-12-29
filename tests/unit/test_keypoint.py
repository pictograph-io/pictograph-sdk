"""Keypoint INSTANCES - the model that replaced the ``skeleton`` primitive (SDK 1.68.1).

A joint is a CLASS; ``instance_id`` is the OBJECT. Three people at seventeen joints each
is fifty-one ``keypoint`` annotations whose ``name``s are the joint class names and whose
``instance_id``s are 1, 2, 3 - not three ``skeleton`` annotations.

What is held here: the union member parses (``extra="forbid"`` means a missed field RAISES, it is not ignored - the reason
core's ``requirements.txt`` pins a hard SDK floor) and ``instance_id`` round-trips; ``Skeleton*`` is gone from the public
API; a COCO file's poses come in grouped, with each joint's visibility; a drawing connects one pose's joints alone.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from pictograph._formats import from_coco
from pictograph._keypoint import group_instances, match_template, slot_instance
from pictograph.models.annotation import Annotation, KeypointAnnotation
from pictograph.models.common import BoundingBox, Point

_ADAPTER: TypeAdapter[Annotation] = TypeAdapter(Annotation)

# The COCO-ish template the fixtures below are drawn against: node names are JOINT CLASS
# names, edges are 0-INDEXED pairs into `nodes` (the +1 to COCO's 1-indexing happens
# exactly once, in the writer).
PERSON_TEMPLATE: dict[str, Any] = {
    "nodes": [
        {"name": "head", "x": 0.5, "y": 0.1},
        {"name": "left_hand", "x": 0.2, "y": 0.5},
        {"name": "right_hand", "x": 0.8, "y": 0.5},
        {"name": "left_foot", "x": 0.35, "y": 0.95},
    ],
    "edges": [[0, 1], [0, 2], [1, 3]],
}
JOINTS = ["head", "left_hand", "right_hand", "left_foot"]


def _kp(
    name: str,
    x: float,
    y: float,
    instance_id: int | None = None,
    attributes: dict[str, object] | list[object] | None = None,
) -> KeypointAnnotation:
    return KeypointAnnotation(
        id=f"{name}-{instance_id}",
        name=name,
        keypoint=Point(x=x, y=y),
        instance_id=instance_id,
        attributes=[] if attributes is None else attributes,
    )


def _visibilities(flat: list[float]) -> list[float]:
    """Just the ``v`` of each ``[x, y, v]`` triplet."""
    return flat[2::3]


def _one_person() -> list[KeypointAnnotation]:
    """One object, three of the four template joints placed (left_foot never was)."""
    return [
        _kp("head", 100, 40, 1),
        _kp("left_hand", 60, 120, 1),
        _kp("right_hand", 160, 120, 1),
    ]


def _two_people() -> list[KeypointAnnotation]:
    """TWO objects on one image, joints interleaved - which is exactly how the editor
    emits them, and exactly what a positional grouping rule would get wrong."""
    return [
        _kp("head", 100, 40, 1),
        _kp("head", 300, 50, 2),
        _kp("left_hand", 60, 120, 1),
        _kp("left_hand", 260, 130, 2),
        _kp("right_hand", 160, 120, 1),
        _kp("left_foot", 280, 200, 2),
    ]


# ───────────── the field itself ─────────────


class TestInstanceIdOnTheWire:
    def test_instance_id_round_trips_through_model_validate(self) -> None:
        """The whole point of the change. ``extra="forbid"`` makes this self-detecting:
        without the field the wire dict RAISES rather than being quietly ignored."""
        ann = KeypointAnnotation.model_validate(
            {
                "id": "a",
                "name": "nose",
                "type": "keypoint",
                "keypoint": {"x": 1.0, "y": 2.0},
                "confidence": 1.0,
                "created_by": None,
                "attributes": [],
                "instance_id": 3,
            }
        )
        assert ann.instance_id == 3
        assert ann.model_dump(mode="json", exclude_none=True)["instance_id"] == 3

    def test_it_parses_through_the_discriminated_union(self) -> None:
        ann = _ADAPTER.validate_python(
            {"name": "nose", "type": "keypoint", "keypoint": {"x": 1, "y": 2}, "instance_id": 1}
        )
        assert isinstance(ann, KeypointAnnotation)
        assert ann.instance_id == 1

    def test_it_is_last_in_the_canonical_wire_order(self) -> None:
        """The wire order is a contract shared with the backend and the editor; the new
        optional field goes LAST so nothing before it shifts."""
        keys = list(_kp("nose", 1, 2, 1).model_dump(mode="json").keys())
        assert keys == [
            "id",
            "name",
            "type",
            "keypoint",
            "confidence",
            "created_by",
            "attributes",
            "instance_id",
        ]

    def test_an_unassociated_point_stays_byte_identical(self) -> None:
        """The stored form dumps with ``exclude_none``, so an annotation that does not use
        the field is unchanged by the migration - which is why there is no data backfill."""
        dumped = _kp("nose", 1, 2).model_dump(mode="json", exclude_none=True)
        assert set(dumped) == {"id", "name", "type", "keypoint", "confidence", "attributes"}

    def test_instance_id_is_one_based(self) -> None:
        with pytest.raises(ValidationError):
            KeypointAnnotation(name="nose", keypoint=Point(x=0, y=0), instance_id=0)

    def test_a_keypoint_still_carries_no_bounding_box(self) -> None:
        """The other half of the contract survives the rewrite: a point has no extent."""
        with pytest.raises(ValidationError, match="bounding_box"):
            _ADAPTER.validate_python(
                {
                    "name": "nose",
                    "type": "keypoint",
                    "keypoint": {"x": 1, "y": 2},
                    "bounding_box": {"x": 0, "y": 0, "w": 1, "h": 1},
                }
            )


class TestSkeletonIsGone:
    """No back-compat alias: zero rows carried ``type: "skeleton"`` and there are no
    external SDK consumers, so a shim would only keep the dead paradigm alive."""

    def test_skeleton_names_are_not_importable(self) -> None:
        import pictograph
        import pictograph.models as models_pkg

        for name in ("SkeletonAnnotation", "SkeletonGeometry", "SkeletonNode"):
            assert name not in pictograph.__all__
            assert name not in models_pkg.__all__
            assert not hasattr(pictograph, name)
            assert not hasattr(models_pkg, name)

    def test_the_skeleton_module_is_gone(self) -> None:
        with pytest.raises(ImportError):
            import pictograph._skeleton  # noqa: F401

    def test_a_skeleton_shaped_payload_no_longer_validates(self) -> None:
        with pytest.raises(ValidationError):
            _ADAPTER.validate_python(
                {
                    "name": "person",
                    "type": "skeleton",
                    "skeleton": {"nodes": [{"name": "nose", "x": 1, "y": 2}], "edges": []},
                }
            )


# ───────────── grouping ─────────────


class TestGrouping:
    def test_interleaved_joints_group_by_instance_not_by_position(self) -> None:
        instances = group_instances(_two_people(), JOINTS)
        assert [i.instance_id for i in instances] == [1, 2]
        assert [p.name for p in instances[0].points] == ["head", "left_hand", "right_hand"]
        assert [p.name for p in instances[1].points] == ["head", "left_hand", "left_foot"]

    def test_ordering_is_deterministic_across_runs(self) -> None:
        """Two runs over the same image MUST produce byte-identical output - an exporter
        whose object order wanders re-shuffles a dataset on every re-export."""
        first = [
            (i.instance_id, [p.id for p in i.points])
            for i in group_instances(_two_people(), JOINTS)
        ]
        second = [
            (i.instance_id, [p.id for p in i.points])
            for i in group_instances(list(reversed(_two_people())), JOINTS)
        ]
        assert first == second

    def test_unassociated_points_are_singletons_and_come_last(self) -> None:
        anns = [_kp("corner", 5, 5), *_one_person(), _kp("corner", 9, 9)]
        instances = group_instances(anns, JOINTS)
        assert [i.instance_id for i in instances] == [1, None, None]
        assert [len(i.points) for i in instances] == [3, 1, 1]
        # …in annotation order, so the two lone corners never swap.
        assert [i.points[0].keypoint.x for i in instances[1:]] == [5.0, 9.0]

    def test_non_keypoint_annotations_are_ignored(self) -> None:
        from pictograph.models.annotation import BBoxAnnotation

        box = BBoxAnnotation(name="car", bounding_box=BoundingBox(x=0, y=0, w=1, h=1))
        assert len(group_instances([box, *_one_person()], JOINTS)) == 1

    def test_points_are_ordered_by_template_index(self) -> None:
        shuffled = [_kp("right_hand", 160, 120, 1), _kp("head", 100, 40, 1)]
        instance = group_instances(shuffled, JOINTS)[0]
        assert [p.name for p in instance.points] == ["head", "right_hand"]


class TestSlotting:
    def test_a_point_outside_the_template_is_not_dropped(self) -> None:
        """It falls back to its own arity-1 category - today's keypoint-as-class
        behaviour. Silence is what the original bug was."""
        slots, spilled = slot_instance([*_one_person(), _kp("antenna", 1, 1, 1)], JOINTS)
        assert [s.name if s else None for s in slots] == [
            "head",
            "left_hand",
            "right_hand",
            None,
        ]
        assert [p.name for p in spilled] == ["antenna"]

    def test_a_duplicate_joint_on_one_instance_spills_rather_than_overwrites(self) -> None:
        """The editor deliberately allows two annotations of one class on ONE instance
        (click the ID bubble). COCO has exactly one slot per joint name, so the first
        wins the slot and the second is exported as its own point - never silently lost.
        """
        dup = [_kp("head", 100, 40, 1), _kp("head", 105, 45, 1)]
        slots, spilled = slot_instance(dup, JOINTS)
        assert slots[0] is not None and slots[0].keypoint.x == 100.0
        assert [p.keypoint.x for p in spilled] == [105.0]


class TestTemplateMatching:
    def test_the_best_covering_template_wins(self) -> None:
        templates = {
            "person": PERSON_TEMPLATE,
            "robot": {"nodes": [{"name": "antenna"}, {"name": "head"}], "edges": []},
        }
        assert match_template(_one_person(), templates) == "person"

    def test_an_instance_matching_nothing_returns_none(self) -> None:
        assert match_template([_kp("corner", 1, 1)], {"person": PERSON_TEMPLATE}) is None

    def test_a_tie_breaks_on_the_given_order_not_alphabetically(self) -> None:
        """LOCKSTEP with the service's ``keypoint_instances._ordered_templates``.

        Two templates covering an instance equally must resolve the same way on the
        server and in the SDK, or the same instance exports under a DIFFERENT COCO
        category depending on which side wrote it.

        The server orders candidates by the dataset's ``class_names`` (ontology order)
        and falls back to dict order - never alphabetically. This used to be
        ``sorted(templates)``, so on the mapping below the server answered "zebra" and
        the SDK answered "antelope". Iterating as given is the half of that rule the
        SDK can apply: it is handed no ``class_names``, but a mapping built from
        ``project_config`` is already in ontology order.

        The two names are chosen so alphabetical and insertion order DISAGREE - with
        any pair where they coincide this test would pass either way.
        """
        shared = {"nodes": [{"name": "nose"}, {"name": "eye"}], "edges": []}
        instance = [_kp("nose", 1, 1), _kp("eye", 2, 2)]

        assert match_template(instance, {"zebra": shared, "antelope": shared}) == "zebra"
        # ...and it genuinely follows the mapping rather than any fixed rule:
        assert match_template(instance, {"antelope": shared, "zebra": shared}) == "antelope"


# ───────────── COCO ─────────────


#: Two people as the platform's COCO export writes them: one annotation each, a joint nobody placed as ``0, 0, 0``.
_TWO_PEOPLE_COCO: dict[str, Any] = {
    "images": [{"id": 1, "file_name": "pose.png", "width": 400, "height": 300}],
    "categories": [
        {
            "id": 1,
            "name": "person",
            "keypoints": JOINTS,
            "skeleton": [[1, 2], [1, 3], [2, 4]],
        }
    ],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "keypoints": [100, 40, 2, 60, 120, 2, 160, 120, 2, 0, 0, 0],
            "num_keypoints": 3,
        },
        {
            "id": 2,
            "image_id": 1,
            "category_id": 1,
            "keypoints": [300, 40, 2, 260, 120, 2, 0, 0, 0, 280, 260, 2],
            "num_keypoints": 3,
        },
    ],
}


class TestFromCoco:
    def test_two_people_come_in_as_two_poses(self) -> None:
        anns = from_coco(_TWO_PEOPLE_COCO).annotations["pose.png"]
        assert all(isinstance(a, KeypointAnnotation) for a in anns)
        # 6 placed joints across 2 objects - the absent ones do not come in as points.
        assert len(anns) == 6

        regrouped = group_instances(anns, JOINTS)
        assert [i.instance_id for i in regrouped] == [1, 2]
        assert [p.name for p in regrouped[0].points] == ["head", "left_hand", "right_hand"]
        assert [p.name for p in regrouped[1].points] == ["head", "left_hand", "left_foot"]
        assert regrouped[1].points[2].keypoint.x == 280.0

    def test_the_template_comes_with_them_so_the_class_can_be_made(self) -> None:
        """The joint names are what every ``[x, y, v]`` triplet is positionally aligned
        to. Import them and the destination project can declare the same class; drop
        them and the poses cannot be exported again."""
        imported = from_coco(_TWO_PEOPLE_COCO)

        template = imported.keypoint_templates["person"]
        assert [n["name"] for n in template["nodes"]] == JOINTS
        assert template["edges"] == [[0, 1], [0, 2], [1, 3]], "edges come in 0-indexed"
        # The joint classes must reach the destination project, or every imported
        # annotation references a class that does not exist there.
        for joint in JOINTS:
            assert joint in imported.class_names

    def test_a_single_name_keypoint_category_still_imports_as_a_lone_point(self) -> None:
        """Pictograph's own lone-keypoint export writes a one-name category. It must keep
        round-tripping as an UNASSOCIATED point, not acquire a spurious instance."""
        coco = {
            "images": [{"id": 1, "file_name": "a.png"}],
            "categories": [{"id": 1, "name": "corner", "keypoints": ["corner"], "skeleton": []}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "keypoints": [5, 6, 2],
                    "num_keypoints": 1,
                }
            ],
        }
        anns = from_coco(coco).annotations["a.png"]
        assert len(anns) == 1
        assert anns[0].type == "keypoint"
        assert isinstance(anns[0], KeypointAnnotation)
        assert anns[0].instance_id is None

    def test_a_template_less_multi_point_entry_still_groups(self) -> None:
        """A plain detection category carrying triplets has no joint names, so every point
        takes the category's own name - but they still came from ONE object, and that
        grouping is the one thing the old reader threw away."""
        coco = {
            "images": [{"id": 1, "file_name": "a.png"}],
            "categories": [{"id": 1, "name": "hand"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "keypoints": [3, 4, 2, 7, 8, 0, 9, 9, 1],  # middle one v=0 → skipped
                }
            ],
        }
        anns = from_coco(coco).annotations["a.png"]
        assert len(anns) == 2
        assert {a.instance_id for a in anns} == {1}


# ───────────── visibility: the third state a placed point can be in ─────────────


class TestCocoVisibility:
    """COCO's three visibility values, read."""

    @staticmethod
    def _pose_coco(visibilities: tuple[int, int, int]) -> dict[str, Any]:
        v1, v2, v3 = visibilities
        return {
            "images": [{"id": 1, "file_name": "pose.png", "width": 400, "height": 300}],
            "categories": [
                {
                    "id": 1,
                    "name": "person",
                    "keypoints": JOINTS,
                    "skeleton": [[1, 2], [1, 3], [2, 4]],
                }
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "keypoints": [100, 40, v1, 60, 120, v2, 160, 120, v3, 0, 0, 0],
                    "num_keypoints": 3,
                    "bbox": [60, 40, 100, 80],
                }
            ],
        }

    def test_the_reader_maps_v1_onto_the_occluded_attribute(self) -> None:
        """The one fact a point cannot carry in its geometry: the platform's export writes it back as 1."""
        anns = from_coco(self._pose_coco((2, 1, 2))).annotations["pose.png"]
        by_name = {a.name: a for a in anns}
        assert by_name["left_hand"].attributes == {"occluded": "true"}
        assert by_name["head"].attributes == []
        assert by_name["right_hand"].attributes == []

    def test_a_lone_landmark_keeps_its_occlusion(self) -> None:
        coco = {
            "images": [{"id": 1, "file_name": "a.png"}],
            "categories": [{"id": 1, "name": "corner", "keypoints": ["corner"], "skeleton": []}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "keypoints": [5, 6, 1]}],
        }
        anns = from_coco(coco).annotations["a.png"]
        assert len(anns) == 1
        assert anns[0].instance_id is None, "still unassociated - occlusion is not grouping"
        assert anns[0].attributes == {"occluded": "true"}

    def test_a_v0_slot_still_produces_no_annotation_at_all(self) -> None:
        anns = from_coco(self._pose_coco((2, 0, 2))).annotations["pose.png"]
        assert [a.name for a in anns] == ["head", "right_hand"]

    def test_an_out_of_range_flag_is_clamped_not_trusted(self) -> None:
        """COCO defines 0/1/2. A 7 is clamped to "visible" and a -1 to "absent", exactly
        as the backend importer does, rather than reaching the exporter as a 7."""
        anns = from_coco(self._pose_coco((7, -1, 2))).annotations["pose.png"]
        assert [a.name for a in anns] == ["head", "right_hand"]
        assert all(a.attributes == [] for a in anns)


# ───────────── the two places a pose used to be corrupted invisibly ─────────────


def _lit(img: Any) -> int:
    """Count of non-black pixels. ``histogram()[0]`` is the black bucket in mode "L"."""
    grey = img.convert("L")
    return grey.width * grey.height - grey.histogram()[0]


class TestVizDrawsInstances:
    def test_a_lone_point_still_renders(self) -> None:
        from PIL import Image as _PILImage

        from pictograph.viz import draw_annotations

        img = _PILImage.new("RGB", (200, 200), "black")
        out = draw_annotations(img, [_kp("corner", 50, 50)])
        assert out.size == (200, 200)
        assert _lit(out) > 0, "something was drawn"

    def test_a_template_connects_the_joints_of_one_instance(self) -> None:
        """The limbs are the template's job now - group by ``instance_id``, connect via
        the per-class edges. Without the template the joints still render; only the
        cosmetic connectivity is missing."""
        from PIL import Image as _PILImage

        from pictograph.viz import draw_annotations

        base = _PILImage.new("RGB", (400, 300), "black")
        bare = draw_annotations(base, _one_person(), show_labels=False)
        limbed = draw_annotations(
            base,
            _one_person(),
            show_labels=False,
            keypoint_templates={"person": PERSON_TEMPLATE},
        )

        assert _lit(limbed) > _lit(bare), "the edges must add drawn pixels"

    def test_edges_are_not_drawn_between_two_different_instances(self) -> None:
        """The whole reason the grouping exists: two people's heads are not connected."""
        from PIL import Image as _PILImage

        from pictograph.viz import draw_annotations

        base = _PILImage.new("RGB", (400, 300), "black")
        together = draw_annotations(
            base, _two_people(), show_labels=False, keypoint_templates={"person": PERSON_TEMPLATE}
        )
        # Draw each object alone and sum the lit pixels; a renderer that joined the two
        # objects would light strictly MORE than the two drawn apart (the two are far
        # enough apart that their own marks never overlap).
        apart = _lit(
            draw_annotations(
                base,
                [p for p in _two_people() if p.instance_id == 1],
                show_labels=False,
                keypoint_templates={"person": PERSON_TEMPLATE},
            )
        ) + _lit(
            draw_annotations(
                base,
                [p for p in _two_people() if p.instance_id == 2],
                show_labels=False,
                keypoint_templates={"person": PERSON_TEMPLATE},
            )
        )

        assert _lit(together) == apart


# ───────────── the trainable box (B543) ─────────────


# ───────────── a point that is not a point (B405) ─────────────


class TestANonFiniteCoordinateIsDropped:
    """The SDK twin of the backend's and Modal's ``keypoint_xy`` guard (B404 / B405).

    ``Point`` accepts ``inf`` / ``nan`` (pydantic floats allow them, and an API answer can carry
    ``"nan"``), so the reducer must DROP such a point - as both other twins do - rather than drag
    its instance's box to NaN and write a literal ``NaN`` / ``Infinity`` into a COCO file that a
    strict reader refuses. Same input, same ground truth as the backend guard
    (``tests/exports/test_keypoint_reducer_modal_parity.py::test_a_non_finite_coordinate_is_dropped_on_both``).
    """

    @pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
    def test_the_reducer_drops_it_and_keeps_the_rest(self, bad: float) -> None:
        for x, y in ((bad, 8.0), (9.0, bad)):
            anns = [_kp("head", x, y, instance_id=1), _kp("left_hand", 9, 8, instance_id=1)]
            (instance,) = group_instances(anns, JOINTS)
            assert [p.name for p in instance.points] == ["left_hand"]

    def test_an_instance_of_nothing_but_bad_points_is_gone_not_empty(self) -> None:
        anns = [
            _kp("head", float("nan"), 1, instance_id=1),
            _kp("left_hand", 2, float("inf"), instance_id=1),
        ]
        assert group_instances(anns, JOINTS) == []
