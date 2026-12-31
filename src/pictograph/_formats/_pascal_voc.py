"""One image's Pascal VOC XML as Pictograph annotations: axis-aligned boxes in absolute pixel corners (``xmin, ymin,
xmax, ymax``). The standard library's XML reader, no other package."""

from __future__ import annotations

from xml.etree import ElementTree as ET

from pictograph.models.annotation import Annotation, BBoxAnnotation
from pictograph.models.common import BoundingBox


def from_pascal_voc(xml: str) -> list[Annotation]:
    """Parse one Pascal VOC XML annotation file into Pictograph annotations.

    Args:
        xml: The contents of a Pascal VOC ``.xml`` file (an ``<annotation>``
            document with ``<object>`` children).

    Returns:
        One :class:`BBoxAnnotation` per ``<object>`` with a valid ``<bndbox>``.
        Objects without a name or a positive-area box are skipped.

    Raises:
        ValueError: ``xml`` is not well-formed XML.
    """
    try:
        root = ET.fromstring(xml)  # noqa: S314 - user's own local annotation file
    except ET.ParseError as e:
        raise ValueError(f"Invalid Pascal VOC XML: {e}") from e

    out: list[Annotation] = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        box_el = obj.find("bndbox")
        if name_el is None or not (name_el.text or "").strip() or box_el is None:
            continue
        xmin = _float(box_el, "xmin")
        ymin = _float(box_el, "ymin")
        xmax = _float(box_el, "xmax")
        ymax = _float(box_el, "ymax")
        if xmin is None or ymin is None or xmax is None or ymax is None:
            continue
        w, h = xmax - xmin, ymax - ymin
        if w <= 0 or h <= 0:
            continue
        out.append(
            BBoxAnnotation(
                name=(name_el.text or "").strip(),
                bounding_box=BoundingBox(x=xmin, y=ymin, w=w, h=h),
            )
        )
    return out


def _float(parent: ET.Element, tag: str) -> float | None:
    """Parse ``<tag>`` as a float, or ``None`` if missing / non-numeric."""
    el = parent.find(tag)
    if el is None or el.text is None:
        return None
    try:
        return float(el.text)
    except ValueError:
        return None
