# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------
# VENDORED INTO THE PICTOGRAPH SDK from rfdetr 1.13.2 (Apache-2.0).
# Modified by Pictograph: imports rewritten onto this package, training-only
# code paths removed. See ../_rfdetr/NOTICE.
# ------------------------------------------------------------------------
"""Detection and segmentation head subpackage."""

from pictograph.inference._rfdetr.models.heads.keypoints import ConditionalQueryInitializer
from pictograph.inference._rfdetr.models.heads.segmentation import DepthwiseConvBlock, MLPBlock, SegmentationHead

__all__ = [
    "SegmentationHead",
    "DepthwiseConvBlock",
    "MLPBlock",
    "ConditionalQueryInitializer",
]
