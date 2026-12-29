"""The readers behind ``client.annotations.import_coco`` / ``import_yolo`` / ``import_pascal_voc``.

Each turns a label file into Pictograph's typed annotations on this device, with no request and no other library: a COCO
JSON, a YOLO ``.txt``, a Pascal VOC ``.xml``. A COCO RLE mask is traced into a polygon, which needs NumPy and OpenCV
(``pictograph[inference]``). To write a format, export the dataset: ``client.exports.create(..., format=...)``.
"""

from __future__ import annotations

from pictograph._formats._coco import CocoImport, from_coco
from pictograph._formats._mask import MaskTrace, decode_rle, trace_mask
from pictograph._formats._pascal_voc import from_pascal_voc
from pictograph._formats._yolo import from_yolo

__all__ = [
    "CocoImport",
    "MaskTrace",
    "decode_rle",
    "from_coco",
    "from_pascal_voc",
    "from_yolo",
    "trace_mask",
]
