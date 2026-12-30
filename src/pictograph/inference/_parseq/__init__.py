# ------------------------------------------------------------------------
# Pictograph - original work, not vendored.
# ------------------------------------------------------------------------
"""The text recognition network, PARSeq: the one definition a run trains, every export is made from and this SDK runs.

**The contract** (``config.json`` ``_pictograph.text``; ROADMAP Program F): input ``images`` ``(B, 3, H, W)`` RGB in [0, 1], the
picture stretched to the network's size; output ``logits`` ``(B, steps, characters + 1)``, index 0 the end of the text and index
``i`` the character ``alphabet[i - 1]``. ``steps`` is the longest text the model reads, and its end. Nothing here turns logits into
text: ``text_wrapper.read_text`` does, and every engine's copy of it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: The commit of baudm/parseq these definitions come from. Its weights are release v1.0.0's.
PARSEQ_VENDORED_COMMIT = "1902db043c029a7e03a3818c616c06600af574be"

#: The text recognition families, as a model's ``_pictograph.text.family`` names them (and its ``pipeline``).
FAMILIES = ("parseq",)

#: The alphabet of the released weights, in their order.
RELEASED_ALPHABET = (
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)


def text_meta_of(config: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The ``_pictograph.text`` block of a model's ``config.json`` (the full artifact or a bare envelope), or None for a model
    that reads no text."""
    if not isinstance(config, Mapping):
        return None
    env = config.get("_pictograph") if isinstance(config.get("_pictograph"), Mapping) else config
    if not isinstance(env, Mapping):
        return None
    meta = env.get("text")
    return dict(meta) if isinstance(meta, Mapping) else None


def build_text_module(meta: Mapping[str, Any]) -> Any:
    """An untrained network of the size, alphabet, length and picture ``meta`` names."""
    family = str(meta.get("family") or "")
    if family != "parseq":
        raise ValueError(f"unknown text recognition family {family!r}; one of {FAMILIES}")
    from .network import PARSeq

    alphabet = meta.get("alphabet")
    if not isinstance(alphabet, str) or not alphabet:
        raise ValueError("a text recognition model's config names no alphabet")
    height, width = (int(side) for side in meta["input_size"])
    return PARSeq(
        str(meta.get("size") or "small"),
        characters=len(alphabet),
        steps=int(meta["max_characters"]) + 1,
        input_size=(height, width),
    )


def load_text_module(meta: Mapping[str, Any], state_dict: Mapping[str, Any]) -> Any:
    """:func:`build_text_module` with the trained ``state_dict`` loaded STRICTLY (every key present, none extra), in eval mode."""
    module = build_text_module(meta)
    module.load_state_dict(dict(state_dict), strict=True)
    return module.eval()


def reader_of(module: Any, form: str = "accurate", batch: int | None = None) -> Any:
    """The form of a trained network that is exported (``network.Reader``): images in, logits out, whole on any chip."""
    from .network import Reader

    return Reader(module, form, batch).eval()


__all__ = [
    "FAMILIES",
    "PARSEQ_VENDORED_COMMIT",
    "RELEASED_ALPHABET",
    "build_text_module",
    "load_text_module",
    "reader_of",
    "text_meta_of",
]
