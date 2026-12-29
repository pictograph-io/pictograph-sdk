"""A bundle made ready where it is kept, as it is pulled (the engine's ``prepare``), so its first run starts at once.

On a Mac each Core ML program is compiled, proven and loaded once, in the one place the home keeps it by its content: Core ML
makes the Neural Engine's program for the place a model is loaded from, which a first run otherwise waits for. On a
Linux + CUDA device each TensorRT plan is built into the plans' volume (a first run's minute and a half). The CLI's ``create`` / ``pull`` and the
local UI's pulls (the hub's jobs) both end with it. A failure keeps the bundle: its first run prepares it.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pictograph.local import _doctor, _engine, _programs
from pictograph.local._errors import EngineNotFoundError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pictograph.local._bundle import Bundle
    from pictograph.local._store import LocalHome

#: The longest a prepare may take: a large model's plans on a small GPU.
PREPARE_TIMEOUT_S = 3600.0


@dataclass
class Prepared:
    """How a prepare ended: ``ready`` (``ms``), ``failed`` (``error``), ``timeout``, or ``skipped`` - nothing here
    prepares it: a bundle for another device's accelerator (no ``error``), or an engine this Mac does not have or
    cannot run (``error`` says why and what to do, ``docs_url`` where to read it). ``proofs``: each program's proof
    line, as the engine said it."""

    state: str
    doing: str | None = None
    ms: float | None = None
    proofs: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    docs_url: str | None = None


def signature(accelerator: str, said: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """What this device's engine signs a program it made ready with (``_programs.made_by``): on a Mac the engine's own word
    (``prepared`` in its ``version`` line, ``said``: itself and its macOS); its image on a Linux + CUDA device. Empty for an
    engine that says none."""
    if accelerator == "cuda":
        from pictograph.local._engine_image import runnable_image

        return {"engine": runnable_image(str(_engine.find_docker()))}
    own = (said or {}).get("prepared")
    return dict(own) if isinstance(own, dict) else {}


def plan(bundle: Bundle, home: LocalHome) -> tuple[list[str], str] | None:
    """The command that prepares ``bundle`` on this device and what it does, in words; None when nothing here can (a
    bundle for another device's accelerator). :class:`EngineNotFoundError` (or its :class:`EngineUnsupportedError`)
    when this device is the one for it but has no engine it can run."""
    words = ["prepare", "--bundle", str(bundle.dir)]
    if bundle.accelerator == "cuda":
        if not _doctor.cuda_present():
            return None
        command = _engine.engine_command(
            _engine.find_docker(),
            words,
            accelerator="cuda",
            bundle_dir=bundle.dir,
            offline=home.offline,
        )
        doing = "Building the TensorRT plans on this GPU (once - a minute or two)..."
        return command.argv, doing
    if _doctor.device().get("system") == "macOS":
        engine = _engine.find_engine()  # a Mac that cannot run it, or has none, says so here
        words += ["--programs", str(home.programs_dir)]
        return [str(engine), *words], "Preparing the model for this Mac's Neural Engine (once)..."
    return None


def prepare_bundle(
    bundle: Bundle, home: LocalHome, *, on_start: Callable[[str], None] | None = None
) -> Prepared:
    """``bundle`` prepared here (``on_start`` told what is being done, as it begins): at once for a model whose program
    ``home`` holds ready."""
    try:
        planned = plan(bundle, home)
    except EngineNotFoundError as e:
        # kept, never failed: its first run prepares it once the engine is here - and the person is told now
        why = f"{e.message} {e.fix}" if e.fix else e.message
        return Prepared("skipped", error=why, docs_url=e.docs_url)
    if planned is None:
        return Prepared("skipped")
    argv, doing = planned
    if on_start is not None:
        on_start(doing)
    try:
        ran = subprocess.run(  # noqa: S603 - the engine (or Docker) found as every run finds it, words of our own
            argv, capture_output=True, text=True, timeout=PREPARE_TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired:
        return Prepared("timeout", doing)
    said = [line for line in (_engine.parse_line(x) for x in ran.stdout.splitlines()) if line]
    proofs = [x for x in said if x.get("type") == "proof"]
    done = next((x for x in said if x.get("type") == "prepared"), None)
    if ran.returncode == 0 and done is not None:
        if (
            bundle.accelerator == "cuda"
        ):  # its plans are where only its engine looks: who built them is kept here
            _programs.say_made(home, bundle, signature("cuda"))
        return Prepared("ready", doing, ms=float(done.get("ms") or 0), proofs=proofs)
    error = next((str(x.get("message")) for x in said if x.get("type") == "error"), None)
    return Prepared(
        "failed", doing, proofs=proofs, error=error or ran.stderr.strip()[-300:] or "no word"
    )


__all__ = ["PREPARE_TIMEOUT_S", "Prepared", "plan", "prepare_bundle", "signature"]
