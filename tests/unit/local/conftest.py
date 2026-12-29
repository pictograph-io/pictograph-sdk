"""Pictograph local's test fixtures: a home of its own (``PICTOGRAPH_LOCAL_HOME``), a bundle in it, the fake engine
(``fake_engine.py``, run through ``PICTOGRAPH_LOCAL_ENGINE``), and a device that is a Mac with Apple silicon wherever
the suite runs (the fake engine runs anywhere)."""

from __future__ import annotations

import os
import shutil
import stat
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from pictograph.local import LocalHome, _compiler, _doctor as doctor
from tests.unit.local.helpers import FAKE_COMPILER, FAKE_ENGINE, MAC, make_bundle

#: What a real engine path in the environment named when the suite started (the real-engine tests read it; every
#: other test runs the fake engine).
REAL_ENGINE = os.environ.get("PICTOGRAPH_LOCAL_ENGINE", "").strip() or None


@pytest.fixture(autouse=True)
def _a_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every local test runs on a Mac with Apple silicon, as far as the code can tell - and with no engine but the one
    a test names: the real engine (a dependency of the SDK on a Mac with Apple silicon, so in every dev environment
    there) is never found by accident (a None in ``sys.modules`` is an import that fails)."""
    monkeypatch.setattr(doctor, "device", lambda: dict(MAC))
    monkeypatch.setitem(sys.modules, "pictograph_local_engine", None)
    monkeypatch.delenv("PICTOGRAPH_LOCAL_ENGINE", raising=False)
    monkeypatch.delenv("PICTOGRAPH_LOCAL_UI", raising=False)
    monkeypatch.delenv(_compiler.COMPILER_ENV, raising=False)
    _compiler._answers.clear()
    for name in list(os.environ):
        if name.startswith("FAKE_ENGINE_"):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalHome:
    root = tmp_path / "home"
    monkeypatch.setenv("PICTOGRAPH_LOCAL_HOME", str(root))
    return LocalHome(root)


@pytest.fixture
def fake_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The fake engine as an executable the CLI finds through PICTOGRAPH_LOCAL_ENGINE."""
    path = tmp_path / "bin" / "pictograph-local-engine"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_ENGINE}" "$@"\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    monkeypatch.setenv("PICTOGRAPH_LOCAL_ENGINE", str(path))
    monkeypatch.setenv("FAKE_ENGINE_FPS", "200")
    return path


@pytest.fixture
def compiler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The workflow compiler's stand-in (``fake_compiler.py``), where the SDK looks for this Python's."""
    place = tmp_path / "compiler" / str(sys.implementation.cache_tag) / _compiler.PACKAGE
    place.mkdir(parents=True)
    shutil.copyfile(FAKE_COMPILER, place / "__init__.py")
    monkeypatch.setenv(_compiler.COMPILER_ENV, str(tmp_path / "compiler"))
    monkeypatch.delitem(sys.modules, _compiler.PACKAGE, raising=False)
    yield place
    sys.modules.pop(_compiler.PACKAGE, None)


@pytest.fixture
def bundle(home: LocalHome) -> Path:
    return make_bundle(home)
