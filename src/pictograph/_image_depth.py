"""One rule for an image whose pixels are wider than 8 bits (16-bit grayscale, 32-bit integer or float).

Pillow opens a 16-bit grayscale PNG or TIFF (near-infrared, thermal, depth, medical) as mode ``I;16``,
and its ``convert("RGB")`` CLIPS every value above 255: a 16-bit near-infrared image came out 84% pure
white in a thumbnail. Every reader of a stored image that decodes it for a person or a model calls
``to_8bit`` before it converts, so all of them see the same 8-bit pixels:

- a 16-bit image keeps its HIGH BYTE (``value >> 8``) - exactly what OpenCV decodes a 16-bit image to and
  what Pillow reads a 16-bit RGB image as, so a reader that decodes with OpenCV agrees with one that
  decodes with Pillow;
- a 32-bit image is read by its range: integers within 0..255 keep their values, integers within
  0..65535 keep their high byte as a 16-bit image's do, floats within 0..1 are scaled by 255, and
  anything else (a depth map in metres, a thermal image in degrees, signed data) is stretched linearly
  from its own minimum..maximum onto 0..255. A float's NaN or infinity is 0.

The stored bytes are never changed. Identical copies of this file live beside the other Pictograph
services that decode images; a test holds them byte for byte.
"""

from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:  # annotations only: importing this module needs nothing but the standard library
    from PIL.Image import Image as PILImage

#: Pillow's single-channel modes wider than 8 bits: 16-bit grayscale (``I;16`` and its byte orders),
#: 32-bit signed integer (``I``) and 32-bit float (``F``). Every other mode is left as it is.
HIGH_DEPTH_MODES = frozenset({"I;16", "I;16L", "I;16B", "I;16N", "I", "F"})


def is_high_depth(image: Any) -> bool:
    """True when ``image`` (a Pillow image) has pixels wider than 8 bits."""
    return getattr(image, "mode", None) in HIGH_DEPTH_MODES


def scale_for(mode: str, low: float, high: float) -> tuple[float, float]:
    """``(scale, offset)`` that map a ``mode`` image whose finite values span ``low..high`` onto 0..255:
    ``value * scale + offset``, then floored and clipped to 0..255."""
    if mode.startswith("I;16"):
        return 1.0 / 256.0, 0.0
    if mode == "I" and low >= 0 and high <= 255:
        return 1.0, 0.0
    if mode == "I" and low >= 0 and high <= 65535:
        return 1.0 / 256.0, 0.0
    if mode == "F" and low >= 0 and high <= 1:
        # Rounded, not floored: 1.0 is 255 and 0.5 is 128, as a float image's own 0..1 scale reads.
        return 255.0, 0.5
    if high <= low:
        # A flat image outside the ranges above: one value, shown as black.
        return 0.0, 0.0
    scale = 255.0 / (high - low)
    return scale, 0.5 - low * scale


def to_8bit(image: PILImage) -> PILImage:
    """``image`` as an 8-bit grayscale (``L``) image when its pixels are wider than 8 bits, else ``image``.

    Call it before ``convert("RGB")`` / ``convert("RGBA")`` wherever an image is decoded to be shown or to
    feed a model. Uses NumPy when it is installed and Pillow alone otherwise: the two give the same pixels
    for an integer image, and for a float or stretched image to within one level (Pillow rounds through
    32-bit floats).
    """
    if not is_high_depth(image):
        return image
    if image.mode.startswith("I;16"):
        out = _high_bytes(image)
    else:
        try:
            import numpy as np
        except ImportError:  # the Pillow-only path (an install without NumPy)
            out = _to_8bit_pillow(image)
        else:
            out = _to_8bit_numpy(image, np)
    # The image's EXIF, ICC profile and the rest go with its pixels, as Pillow's own convert keeps them (a
    # later exif_transpose still turns it); a transparent colour named in the wide values no longer names one.
    out.info.update({k: v for k, v in image.info.items() if k != "transparency"})
    return out


def _high_bytes(image: PILImage) -> PILImage:
    """A 16-bit image's high byte of every pixel, which is one of the two bytes Pillow stores each pixel
    as: no arithmetic and no conversion (Pillow before 13 converts ``I;16N`` to ``I`` through 8 bits)."""
    from PIL import Image

    raw = image.tobytes()
    little = image.mode in ("I;16", "I;16L") or (
        image.mode == "I;16N" and sys.byteorder == "little"
    )
    return Image.frombytes("L", image.size, raw[1::2] if little else raw[0::2])


def _to_8bit_numpy(image: PILImage, np: Any) -> PILImage:
    from PIL import Image

    mode = image.mode
    wide = np.asarray(image).astype(np.float64)
    finite = np.isfinite(wide)
    if not finite.any():
        return Image.new("L", image.size, 0)
    low, high = float(wide[finite].min()), float(wide[finite].max())
    scale, offset = scale_for(mode, low, high)
    mapped = np.floor(np.where(finite, wide, 0.0) * scale + offset)
    mapped = np.where(finite, mapped, 0.0)
    return Image.fromarray(np.clip(mapped, 0, 255).astype(np.uint8), "L")


#: What a float's NaN or infinity becomes on the Pillow-only path before it is scaled: below 0 under every
#: ``scale_for`` answer (a flat image's scale of 0 gives -0.0), so it ends as 0, as on the NumPy path.
_NON_FINITE_FLOOR = -1e30


def _to_8bit_pillow(image: PILImage) -> PILImage:
    from PIL import Image

    mode = image.mode
    if mode == "F":
        # Pillow's own extrema read past a NaN (or are all NaN after a leading one), so the raw 32-bit
        # floats are read here: a NaN or infinity ends as 0, as on the NumPy path.
        from array import array

        values = array("f", image.tobytes())
        finite = [v for v in values if math.isfinite(v)]
        if not finite:
            return Image.new("L", image.size, 0)
        low, high = min(finite), max(finite)
        if len(finite) != len(values):
            cleaned = array("f", (v if math.isfinite(v) else _NON_FINITE_FLOOR for v in values))
            image = Image.frombytes("F", image.size, cleaned.tobytes())
    else:
        band = cast("tuple[float, float]", image.getextrema())  # one band: (min, max)
        low, high = band
    scale, offset = scale_for(mode, float(low), float(high))
    return image.convert("F").point(lambda v: v * scale + offset).convert("L")
