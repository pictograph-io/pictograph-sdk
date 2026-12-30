"""The label readers behind ``client.annotations.import_*``: COCO, YOLO and Pascal VOC files as annotations, and what each
passes over (a COCO annotation of an unknown category or image, a malformed YOLO line, an object with no box)."""

from __future__ import annotations

import json

import pytest

from pictograph._formats import CocoImport, from_coco, from_pascal_voc, from_yolo
from pictograph._formats._shared import bbox_from_points, points_from_flat
from pictograph.models.annotation import (
    BBoxAnnotation,
    KeypointAnnotation,
    PolygonAnnotation,
)
from pictograph.models.common import Point


def _coco_min(**over: object) -> dict[str, object]:
    base: dict[str, object] = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "road"}],
        "annotations": [],
    }
    base.update(over)
    return base


# ───────────── shared helpers ─────────────


def test_bbox_from_points_degenerate_is_none() -> None:
    assert bbox_from_points([]) is None
    assert bbox_from_points([Point(x=5, y=5), Point(x=5, y=9)]) is None  # zero width
    box = bbox_from_points([Point(x=0, y=0), Point(x=10, y=4)])
    assert box is not None and (box.x, box.y, box.w, box.h) == (0, 0, 10, 4)


def test_points_from_flat_drops_odd_trailing() -> None:
    pts = points_from_flat([1, 2, 3, 4, 5])  # trailing 5 dropped
    assert pts == [Point(x=1, y=2), Point(x=3, y=4)]


# ───────────── COCO import ─────────────


def test_from_coco_bbox_and_polygon() -> None:
    coco = _coco_min(
        annotations=[
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40]},
            {
                "id": 11,
                "image_id": 1,
                "category_id": 2,
                "segmentation": [[0, 0, 50, 0, 50, 50, 0, 50]],
            },
        ]
    )
    imp = from_coco(coco)
    assert isinstance(imp, CocoImport)
    assert imp.class_names == ["car", "road"]
    anns = imp.annotations["a.jpg"]
    assert [a.type for a in anns] == ["bbox", "polygon"]
    box = anns[0]
    assert isinstance(box, BBoxAnnotation)
    assert (box.bounding_box.x, box.bounding_box.w) == (10, 30)
    poly = anns[1]
    assert isinstance(poly, PolygonAnnotation)
    assert len(poly.polygon.paths[0]) == 4


def test_from_coco_score_becomes_confidence() -> None:
    coco = _coco_min(
        annotations=[{"image_id": 1, "category_id": 1, "bbox": [1, 1, 2, 2], "score": 0.42}]
    )
    imp = from_coco(coco)
    assert imp.annotations["a.jpg"][0].confidence == pytest.approx(0.42)


def test_from_coco_keypoints_expand_visible_only() -> None:
    coco = _coco_min(
        annotations=[
            {
                "id": 5,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 10, 10],
                "keypoints": [3, 4, 2, 7, 8, 0, 9, 9, 1],  # middle one v=0 → skipped
            }
        ]
    )
    imp = from_coco(coco)
    anns = imp.annotations["a.jpg"]
    assert all(isinstance(a, KeypointAnnotation) for a in anns)
    assert len(anns) == 2  # 2 visible, 1 skipped
    assert isinstance(anns[0], KeypointAnnotation)
    assert (anns[0].keypoint.x, anns[0].keypoint.y) == (3, 4)


def test_from_coco_skips_rle_and_unknown_refs() -> None:
    coco = _coco_min(
        annotations=[
            {
                "image_id": 1,
                "category_id": 1,
                "segmentation": {"counts": "abc", "size": [100, 100]},
            },
            {"image_id": 99, "category_id": 1, "bbox": [1, 1, 2, 2]},  # unknown image
            {"image_id": 1, "category_id": 99, "bbox": [1, 1, 2, 2]},  # unknown category
        ]
    )
    imp = from_coco(coco)
    assert imp.annotations == {}  # all three skipped
    # The malformed RLE is REPORTED (its runs do not cover 100x100), never boxed.
    assert len(imp.unconverted) == 1 and "RLE mask not converted" in imp.unconverted[0]


def test_from_coco_from_path_and_string(tmp_path: object) -> None:
    from pathlib import Path

    coco = _coco_min(annotations=[{"image_id": 1, "category_id": 1, "bbox": [1, 1, 2, 2]}])
    p = Path(str(tmp_path)) / "c.json"
    p.write_text(json.dumps(coco), encoding="utf-8")
    assert from_coco(p).annotations["a.jpg"]
    assert from_coco(str(p)).annotations["a.jpg"]


def test_from_coco_non_object_raises(tmp_path: object) -> None:
    from pathlib import Path

    p = Path(str(tmp_path)) / "bad.json"
    p.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="COCO JSON"):
        from_coco(p)


# ───────────── COCO export ─────────────


# ───────────── COCO round-trip ─────────────


# ───────────── YOLO import ─────────────


def test_from_yolo_bbox_and_segmentation() -> None:
    text = "0 0.25 0.40 0.30 0.40\n1 0.0 0.0 0.5 0.0 0.5 0.5\n"
    anns = from_yolo(text, ["car", "road"], 100, 100)
    assert [a.type for a in anns] == ["bbox", "polygon"]
    box = anns[0]
    assert isinstance(box, BBoxAnnotation)
    assert box.bounding_box.x == pytest.approx(10.0)
    assert box.bounding_box.w == pytest.approx(30.0)


def test_from_yolo_skips_blank_malformed_and_oob_class() -> None:
    text = "\n  \n5 0.1 0.1 0.1 0.1\nnot a number\n0 0.5 0.5 0.2 0.2\n"
    anns = from_yolo(text, ["car"], 100, 100)  # class 5 out of range, junk line skipped
    assert len(anns) == 1 and anns[0].name == "car"


def test_from_yolo_bad_dims_raises() -> None:
    with pytest.raises(ValueError, match="positive"):
        from_yolo("0 0.5 0.5 0.2 0.2", ["car"], 0, 100)


# ───────────── YOLO export ─────────────


# ───────────── Pascal VOC ─────────────


def test_from_pascal_voc_bbox() -> None:
    xml = """
    <annotation>
      <filename>a.jpg</filename>
      <size><width>100</width><height>100</height></size>
      <object><name>car</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>40</xmax><ymax>60</ymax></bndbox></object>
      <object><name>sign</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>5</xmax><ymax>5</ymax></bndbox></object>
    </annotation>
    """
    anns = from_pascal_voc(xml)
    assert [a.name for a in anns] == ["car", "sign"]
    car = anns[0]
    assert isinstance(car, BBoxAnnotation)
    assert (car.bounding_box.x, car.bounding_box.w) == (10, 30)


def test_from_pascal_voc_skips_invalid_objects() -> None:
    xml = """
    <annotation>
      <object><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox></object>
      <object><name>x</name></object>
      <object><name>y</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>5</xmax><ymax>9</ymax></bndbox></object>
      <object><name>ok</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>3</xmax><ymax>3</ymax></bndbox></object>
    </annotation>
    """
    anns = from_pascal_voc(xml)  # no-name, no-box, zero-width all skipped
    assert [a.name for a in anns] == ["ok"]


def test_from_pascal_voc_malformed_raises() -> None:
    with pytest.raises(ValueError, match="Invalid Pascal VOC XML"):
        from_pascal_voc("<annotation><object>")
