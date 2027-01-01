"""Text recognition (PARSeq) - the canonical pre- and post-processing.

A text model's ONNX graph takes ``(B, 3, H, W)`` RGB in [0, 1] - the image stretched to the model's
input by ``resize_linear_u8`` (x86 OpenCV's INTER_LINEAR, bit for bit, on every host), exactly as
the training pipeline read its images - and answers ``logits`` ``(B, steps, characters + 1)``: for
each place of the text, how likely each character is. Index 0 is the end of the text; index ``i``
is the character ``alphabet[i - 1]`` of the model's ``config.json`` (``_pictograph.text``).

THE reading (:func:`read_text`): the likeliest character of each place up to the first end, and its
confidence, the chance that all of it is right: the product over the characters and the end. An
image has one reading, always given with its confidence; whoever writes it down decides whether it
is sure enough. It is the image's ``caption``, as a person's would be.

LOCKSTEP: pictograph-prt ``decode_text`` (src/core/decode.cpp) ports this arithmetic and is held to
it by the parity fixtures; the SDK's ``_wrappers`` is a synced copy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from .anomaly_wrapper import resize_linear_u8


def stretch(image_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """A BGR uint8 image -> ``(height, width, 3)`` uint8 RGB: what the network looks at. The
    training pipeline reads its images with this very function."""
    return resize_linear_u8(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), int(width), int(height))


@dataclass(frozen=True)
class Reading:
    """What one image says. ``characters`` holds each character with its own confidence."""

    text: str
    confidence: float
    characters: list[tuple[str, float]] = field(default_factory=list)


def read_text(logits: np.ndarray, alphabet: list[str]) -> Reading:
    """One image's logits ``(steps, characters + 1)`` -> its reading."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(alphabet) + 1:
        raise ValueError(
            f"a reading of {len(alphabet)} characters has {len(alphabet) + 1} columns; got {x.shape}"
        )
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    chance = x / x.sum(axis=-1, keepdims=True)
    said = chance.argmax(axis=-1)
    sure = chance.max(axis=-1)
    ends = np.flatnonzero(said == 0)
    n = int(ends[0]) if ends.size else len(said)
    characters = [(alphabet[int(i) - 1], float(p)) for i, p in zip(said[:n], sure[:n])]
    return Reading(
        "".join(c for c, _ in characters),
        float(math.prod(float(p) for p in sure[: n + 1])),
        characters,
    )


class TextReader:
    """A text model's ONNX graph with its alphabet (``text``: the ``_pictograph.text`` block)."""

    DEFAULT_PROVIDERS: tuple[str, ...] = (
        "CUDAExecutionProvider",
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    )

    def __init__(
        self,
        model_path: str,
        input_shape: tuple[int, int],
        text: dict[str, Any] | None = None,
        providers: list[str] | None = None,
        sess_options: ort.SessionOptions | None = None,
    ):
        alphabet = text.get("alphabet") if isinstance(text, dict) else None
        if not isinstance(alphabet, str) or not alphabet:
            # Without it an answer is a row of numbers (LOCKSTEP pictograph-prt: refused at load).
            raise ValueError(
                "a text recognition model needs its alphabet - config.json `_pictograph.text` - "
                "and this model has none"
            )
        self.model_path = model_path
        self.alphabet = list(alphabet)
        self.height, self.width = int(input_shape[0]), int(input_shape[1])
        if sess_options is None:
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path,
            providers=list(providers) if providers is not None else list(self.DEFAULT_PROVIDERS),
            sess_options=sess_options,
        )
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        """A BGR uint8 image -> ``(3, H, W)`` float32 RGB in [0, 1]."""
        rgb = stretch(image_bgr, self.width, self.height)
        return np.ascontiguousarray((rgb.astype(np.float32) / np.float32(255.0)).transpose(2, 0, 1))

    def read(self, images: list[np.ndarray]) -> list[Reading]:
        """The readings of several images, one run of the network for all of them."""
        if not len(images):
            return []
        tensors = np.stack([self.preprocess(image) for image in images]).astype(np.float32)
        logits = self.session.run(None, {self.input_name: tensors})[0]
        return [read_text(row, self.alphabet) for row in logits]

    def predict(self, image_bgr: np.ndarray) -> Reading:
        return self.read([image_bgr])[0]

    def __repr__(self) -> str:
        return f"TextReader(model='{self.model_path}', characters={len(self.alphabet)}, input=({self.height}, {self.width}))"
