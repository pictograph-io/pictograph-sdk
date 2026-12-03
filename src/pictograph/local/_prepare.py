"""A bundle made ready where it is kept, as it is pulled (the engine's ``prepare``), so its first run starts at once.

On a Mac each Core ML program is compiled, proven and loaded once at its own path - Core ML makes the Neural Engine's
program for the place a model is loaded from, 7 to 9 seconds a first run otherwise waits; on an NVIDIA machine each
TensorRT plan is built into the plans' volume (a first run's minute and a half). The CLI's ``create`` / ``pull`` and the
local UI's pulls (the hub's jobs) both end with it. A failure keeps the bundle: its first run prepares it.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pictograph.local import _doctor, _engine
from pictograph.local._errors import EngineNotFoundError

if TYPE_CHECKING:
    from collections.abc import Callable

    from pictograph.local._bundle import Bundle

#: The longest a prepare may take: a large model's plans on a small GPU.
PREPARE_TIMEOUT_S = 3600.0


@dataclass
class Prepared:
    """How a prepare ended: ``ready`` (``ms``), ``failed`` (``error``), ``timeout``, or ``skipped`` - nothing here
    prepares it: a bundle for another machine's accelerator (no ``error``), or an engine this Mac does not have or
    cannot run (``error`` says why and what to do, ``docs_url`` where to read it). ``proofs``: each program's proof
    line, as the engine said it."""

    state: str
    doing: str | None = None
    ms: float | None = None
    proofs: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    docs_url: str | None = None


def plan(bundle: Bundle, *, offline: bool) -> tuple[list[str], str] | None:
    """The command that prepares ``bundle`` on this machine and what it does, in words; None when nothing here can (a
    bundle for another machine's accelerator). :class:`EngineNotFoundError` (or its :class:`EngineUnsupportedError`)
    when this machine is the one for it but has no engine it can run."""
    words = ["prepare", "--bundle", str(bundle.dir)]
    if bundle.accelerator == "cuda":
        if not _doctor.cuda_present():
            return None
        command = _engine.engine_command(
            _engine.find_docker(),
            words,
            accelerator="cuda",
            bundle_dir=bundle.dir,
            offline=offline,
        )
        doing = "Building its TensorRT plans on this GPU (once - a minute or two)..."
        return command.argv, doing
    if _doctor.machine().get("system") == "macOS":
        engine = _engine.find_engine()  # a Mac that cannot run it, or has none, says so here
        return [str(engine), *words], "Preparing it for this Mac's Neural Engine (once)..."
    return None


def prepare_bundle(
    bundle: Bundle, *, offline: bool, on_start: Callable[[str], None] | None = None
) -> Prepared:
    """``bundle`` prepared here (``on_start`` told what is being done, as it begins)."""
    try:
        planned = plan(bundle, offline=offline)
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
        return Prepared("ready", doing, ms=float(done.get("ms") or 0), proofs=proofs)
    error = next((str(x.get("message")) for x in said if x.get("type") == "error"), None)
    return Prepared(
        "failed", doing, proofs=proofs, error=error or ran.stderr.strip()[-300:] or "no word"
    )


__all__ = ["PREPARE_TIMEOUT_S", "Prepared", "plan", "prepare_bundle"]
