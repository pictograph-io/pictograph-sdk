"""The workflow compiler this device's engine carries: the platform's own, so a workflow made here runs as one made on the
web does, and needs no network to be made.

A Mac's engine package holds it for each Python the SDK runs on (``pictograph_local_engine/compiler/<cache tag>/``), and it is
asked in this process. A Linux + CUDA device's is in the engine's image, asked as the engine is: ``compile``, what is asked on its
stdin. ``PICTOGRAPH_LOCAL_COMPILER`` names another folder of sets (one of your own build).
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pictograph.local import _doctor, _engine
from pictograph.local._errors import EngineError, EngineNotFoundError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from types import ModuleType

    from pictograph.local._library import KeptModel

COMPILER_ENV = "PICTOGRAPH_LOCAL_COMPILER"
PACKAGE = "pictograph_local_compiler"
#: The longest a container may take to answer (its start is most of it).
COMPILE_TIMEOUT_S = 60.0
#: How many answers are kept. A workflow is asked about as it stands again and again (each time the page reads its list), and
#: on Linux + CUDA each time is a container's start.
KEPT_ANSWERS = 64
_answers: OrderedDict[str, str] = OrderedDict()
_answers_lock = threading.Lock()


@dataclass(frozen=True)
class Compiled:
    """A graph as this device sees it. ``issues``: what is wrong with it, each ``{code, message, node_id, severity}``.
    ``why``: why it cannot run as it is, in words (None: it can). ``bundle``, when it can: what a run of it needs."""

    issues: list[dict[str, Any]]
    why: str | None
    bundle: dict[str, Any] | None


def _sets() -> Path | None:
    """The folder that holds a compiler for each Python: the one named, else the Mac engine package's."""
    named = os.environ.get(COMPILER_ENV, "").strip()
    if named:
        return Path(named).expanduser()
    try:
        module = importlib.import_module(_engine.COMPANION_MODULE)
    except ImportError:
        return None
    path = getattr(module, "compiler_path", None)
    return Path(path()) if callable(path) else None


def _here() -> ModuleType:
    """The compiler for this Python, loaded once. :class:`EngineNotFoundError` when this device has none."""
    loaded = sys.modules.get(PACKAGE)
    if loaded is not None:
        return loaded
    sets = _sets()
    place = sets / str(sys.implementation.cache_tag) / PACKAGE if sets is not None else None
    if place is None or not place.is_dir():
        have = (
            sorted(p.name for p in sets.iterdir() if p.is_dir()) if sets and sets.is_dir() else []
        )
        python = f"{sys.version_info.major}.{sys.version_info.minor}"
        raise EngineNotFoundError(
            f"This device's engine has no workflow compiler for Python {python}."
            if have
            else "This device's engine has no workflow compiler.",
            fix='`pip install -U "pictograph[cli]"` updates the engine.',
        )
    init = next(p for p in (place / "__init__.pyc", place / "__init__.py") if p.is_file())
    spec = importlib.util.spec_from_file_location(
        PACKAGE, init, submodule_search_locations=[str(place)]
    )
    if (
        spec is None or spec.loader is None
    ):  # pragma: no cover - a file with a known suffix always has a loader
        raise EngineNotFoundError(
            "This device's engine has a workflow compiler this Python cannot read."
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(PACKAGE, None)
        raise
    return module


def _in_the_image(asked: Mapping[str, Any]) -> dict[str, Any]:
    """The Linux + CUDA engine asked: its image's ``compile``, with no network, no GPU and nothing of this device's."""
    from pictograph.local._engine_image import runnable_image

    docker = str(_engine.find_docker())
    argv = [docker, "run", "--rm", "-i", "--pull", "never", "--network", "none", "--read-only"]
    argv += [
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        runnable_image(docker),
        "compile",
    ]
    try:
        done = subprocess.run(  # noqa: S603 - Docker as every run finds it, words of our own
            argv,
            input=json.dumps(asked).encode(),
            capture_output=True,
            timeout=COMPILE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise EngineError(f"The engine's workflow compiler did not answer: {e}") from e
    said = [line for line in (_engine.parse_line(x) for x in done.stdout.splitlines()) if line]
    for line in said:
        if line.get("type") == "compiled":
            return line
    why = next((str(x.get("message")) for x in said if x.get("type") == "error"), None)
    why = why or done.stderr.decode("utf-8", "replace").strip()[-300:]
    raise EngineError(f"The engine's workflow compiler did not answer: {why}")


def _remembered(asked: Any, answer: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """``answer()``, or what it was when the same was ``asked`` before: the compiler reads nothing but what it is asked."""
    question = json.dumps([os.environ.get(COMPILER_ENV), asked], sort_keys=True)
    key = hashlib.sha256(question.encode()).hexdigest()
    with _answers_lock:
        known = _answers.get(key)
        if known is not None:
            _answers.move_to_end(key)
    if known is None:
        known = json.dumps(answer())
        with _answers_lock:
            _answers[key] = known
            while len(_answers) > KEPT_ANSWERS:
                _answers.popitem(last=False)
    said: dict[str, Any] = json.loads(
        known
    )  # each caller's own: one changed by its caller changes no other's
    return said


def _asked(
    question: Mapping[str, Any], own: Callable[[ModuleType], dict[str, Any]]
) -> dict[str, Any]:
    """The compiler that is here answering: its engine's image's on a Linux + CUDA device, else this Python's own
    (``own``). They are one compiler, so what it is asked about may be for either kind of device."""
    return _in_the_image(question) if _doctor.device_accelerator() == "cuda" else own(_here())


def compile_workflow(graph: Any, models: Sequence[KeptModel]) -> Compiled:
    """``graph`` compiled for a device that keeps ``models``."""
    # of two versions of a model, the first listed
    kept = {m.id: m.for_compiler() for m in reversed(models)}

    said = _remembered(
        [graph, kept],
        lambda: _asked({"graph": graph, "models": kept}, lambda c: c.compile_workflow(graph, kept)),
    )
    bundle, why = said.get("bundle"), said.get("why")
    return Compiled(
        [i for i in said.get("issues") or [] if isinstance(i, dict)],
        str(why) if why else None,
        bundle if isinstance(bundle, dict) else None,
    )


def compile_deployment(model: KeptModel) -> dict[str, Any]:
    """A model run as a deployment of it, ``{spec, visualization}``: the platform's own answer for the model."""
    kept = model.for_compiler()
    return _asked({"deployment": kept}, lambda c: c.deployment(kept))


__all__ = ["COMPILER_ENV", "Compiled", "compile_deployment", "compile_workflow"]
