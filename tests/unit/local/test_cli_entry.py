"""The ``pictograph`` script's entry (``pictograph.cli._entry``): ``pictograph local ...`` on a lean root holding the
local commands alone, everything else on the whole CLI - the same root options, the same error contract (2026-11-29,
Noah: "the startup time to be as minimal as possible": a local start's CLI went from 0.85 s to 0.12 s)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pictograph.cli._entry import first_word, main

SRC = Path(__file__).resolve().parents[3] / "src"


@pytest.mark.parametrize(
    ("argv", "word"),
    [
        (["local", "deployments", "list"], "local"),
        (["--profile", "work", "local", "cameras"], "local"),
        (["--version"], None),
        ([], None),
        (
            ["--profile", "local", "datasets", "list"],
            "datasets",
        ),  # a profile named local is the profile's
        (["datasets", "local"], "datasets"),
    ],
)
def test_the_first_word_is_past_the_roots_own_options(argv: list[str], word: str | None) -> None:
    assert first_word(argv) == word


def _fresh(code: str, home: Path) -> str:
    env = {**os.environ, "PYTHONPATH": str(SRC), "PICTOGRAPH_LOCAL_HOME": str(home)}
    ran = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60
    )
    assert ran.returncode == 0, ran.stderr[-1500:]
    return ran.stdout.strip().splitlines()[-1]


def test_a_local_command_imports_no_other_command_group(tmp_path: Path) -> None:
    loaded = json.loads(
        _fresh(
            "import io, contextlib, json, sys\n"
            "from pictograph.cli._entry import main\n"
            "with contextlib.redirect_stdout(io.StringIO()):\n"
            "    main(['local', 'deployments', 'list', '--json'])\n"
            "print(json.dumps(sorted(m for m in sys.modules if m.startswith('pictograph.cli.commands.') "
            "or m in ('pictograph.client', 'pictograph.agents', 'pictograph.augment', 'httpx'))))\n",
            tmp_path,
        )
    )
    assert loaded == ["pictograph.cli.commands.local"], loaded


def test_import_pictograph_loads_nothing_heavy_and_still_turns_onnx_runtimes_telemetry_off(
    tmp_path: Path,
) -> None:
    said = json.loads(
        _fresh(
            "import os, json, sys\n"
            "os.environ.pop('ORT_DISABLE_TELEMETRY', None)\n"
            "import pictograph\n"
            "heavy = [m for m in ('pictograph.client', 'pictograph.inference', 'pydantic', 'httpx') if m in sys.modules]\n"
            "from pictograph import Client, BBoxAnnotation\n"
            "print(json.dumps([os.environ.get('ORT_DISABLE_TELEMETRY'), heavy, Client.__name__, "
            "pictograph.inference.__name__]))\n",
            tmp_path,
        )
    )
    assert said == ["1", [], "Client", "pictograph.inference"]


def test_the_local_root_keeps_the_roots_options_and_its_error_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lean root answers as the whole CLI does: the same version, the same exit code, the same JSON error."""
    from pictograph._version import __version__
    from pictograph.cli import _app

    monkeypatch.setenv("PICTOGRAPH_LOCAL_HOME", str(tmp_path / "home"))
    assert main(["--version", "local"]) == 0
    assert capsys.readouterr().out.strip() == f"pictograph {__version__}"
    lean = main(["local", "deployments", "get", "nothing", "--json"]), capsys.readouterr().err
    whole = _app.main(["local", "deployments", "get", "nothing", "--json"]), capsys.readouterr().err
    assert lean == whole and lean[0] == 4, "not found, said as the whole CLI says it"
    assert json.loads(lean[1].strip().splitlines()[-1])["error"]["code"] == "not_found"
