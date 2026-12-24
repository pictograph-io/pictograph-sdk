"""One frame of a source, as a JPEG: the picture the workflow builder draws its lines and zones on.

A Mac's engine takes it (``frame``: the source opened as a run opens it, and let go at once). On a Linux + CUDA device the
engine's container does, given what a run of that source would be and nothing more.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from pictograph.local import _doctor, _engine
from pictograph.local._bundle import shown
from pictograph.local._errors import EngineError, LocalConflictError

if TYPE_CHECKING:
    from pictograph.local._store import LocalHome

#: The longest a source may take to give one: a camera across a network, its container started first.
FRAME_TIMEOUT_S = 45.0


def frame_of(home: LocalHome, source: str) -> bytes:
    """``source``'s frame. :class:`EngineError`, in the engine's words, for one that gives none."""
    accelerator = _doctor.device_accelerator()
    if accelerator not in ("silicon", "cuda"):
        raise LocalConflictError(
            "This device has no engine to open a source with.", code="no_accelerator"
        )
    with tempfile.TemporaryDirectory(prefix="pictograph-frame-") as scratch:
        # a container is given a run's two folders: a bundle's to read (nothing here), a log's to write (the picture's)
        nothing, folder = Path(scratch) / "bundle", Path(scratch) / "out"
        nothing.mkdir()
        folder.mkdir()
        out = folder / "frame.jpg"
        command = _engine.engine_command(
            _engine.engine_for(accelerator),
            ["frame", "--source", source, "--out", str(out)],
            accelerator=accelerator,
            bundle_dir=nothing,
            log_dir=folder,
            source=source,
            offline=home.offline,
        )
        try:
            done = subprocess.run(  # noqa: S603 - the engine as every run finds it, words of our own
                command.argv,
                capture_output=True,
                timeout=FRAME_TIMEOUT_S,
                check=False,
                stdin=subprocess.DEVNULL,
                env=command.environ(),
            )
        except subprocess.TimeoutExpired:
            raise EngineError(
                f"{shown(source)} gave no frame for {int(FRAME_TIMEOUT_S)} s."
            ) from None
        if done.returncode == 0 and out.is_file():
            return out.read_bytes()
        said = [x for x in (_engine.parse_line(raw) for raw in done.stdout.splitlines()) if x]
        why = next((str(x.get("message")) for x in said if x.get("type") == "error"), None)
        raise EngineError(shown(why or f"{source} gave no frame."))


__all__ = ["FRAME_TIMEOUT_S", "frame_of"]
