"""This device, as an agent needs to know it: whether it can run a model, and its cameras."""

from __future__ import annotations

from typing import Any

from pictograph.exceptions import PictographError


def cameras() -> list[tuple[str, str]]:
    """This device's cameras: the source each is opened by, and its name. Raises, saying why, where no model runs."""
    from pictograph.local import _doctor, _engine

    cuda = _doctor.cuda_present()
    answer: dict[str, Any] = (
        _engine.v4l2_cameras() if cuda else _engine.cameras(_engine.find_engine())
    )
    denied = ""
    if answer.get("access") == "denied":
        denied = (
            " (this user may not read the camera: add them to the video group)"
            if cuda
            else " (macOS has not let this app use the camera: System Settings, Privacy, Camera)"
        )
    rows = []
    for c in answer.get("cameras") or ():
        index = int(c.get("index") or 0)
        source = "camera" if index == 0 else f"camera:{index}"
        rows.append((source, f"{c.get('name') or 'camera'}{denied}"))
    return rows


def device_rows() -> list[str]:
    """This device's part of the overview."""
    try:
        found = cameras()
    except PictographError as e:
        return [f"This device cannot run a model: {e.message}" + (f" {e.fix}" if e.fix else "")]
    if not found:
        return ["This device runs models and has no camera: a video file or rtsp://... works."]
    named = ", ".join(f"{source} ({name})" for source, name in found)
    return [f"This device runs models. Cameras: {named}. A video file or rtsp://... works too."]


def engine_to_come(accelerator: str | None) -> str:
    """What the first run on Linux + CUDA waits for, in words: its engine, where Docker does not have it yet."""
    from pictograph.local import _engine, _engine_image

    if accelerator != "cuda":
        return ""
    docker = str(_engine.find_docker())
    if _engine_image.inspect(docker, _engine_image.runnable_image(docker)) is not None:
        return ""
    return " (the engine comes first, about 10 GB, once)"


__all__ = ["cameras", "device_rows", "engine_to_come"]
