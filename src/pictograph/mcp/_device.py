"""This device, as an agent needs to know it: whether it can run a model, and its cameras."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from pictograph.exceptions import PictographError


def cameras() -> list[tuple[str, str]]:
    """This device's cameras: the source each is opened by, and its name."""
    if sys.platform.startswith("linux"):
        nodes = {int(p.name[5:]): str(p) for p in Path("/dev").glob("video[0-9]*")}
        return [(f"camera:{n}", nodes[n]) for n in sorted(nodes)]
    from pictograph.local import _engine

    answer: dict[str, Any] = _engine.cameras(_engine.find_engine())
    rows = []
    for c in answer.get("cameras") or ():
        index = int(c.get("index") or 0)
        rows.append(("camera" if index == 0 else f"camera:{index}", str(c.get("name") or "camera")))
    if rows and answer.get("access") == "denied":
        rows = [
            (
                source,
                f"{name} (macOS has not let this app use the camera: System Settings, Privacy, Camera)",
            )
            for source, name in rows
        ]
    return rows


def device_rows() -> list[str]:
    """This device's part of the overview."""
    try:
        found = cameras()
    except PictographError as e:
        return [f"This device cannot run a model: {e.message}" + (f" {e.fix}" if e.fix else "")]
    if not found:
        return ["This device runs models. It has no camera; a video file or rtsp://... works too."]
    named = ", ".join(f"{source} ({name})" for source, name in found)
    return [f"This device runs models. Cameras: {named}. A video file or rtsp://... works too."]


__all__ = ["cameras", "device_rows"]
