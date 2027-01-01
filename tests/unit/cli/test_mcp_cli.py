"""``pictograph mcp``: what a person who runs it reads, what an agent that starts it gets, and how fast."""

from __future__ import annotations

import builtins
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from pictograph.cli._entry import first_word, main
from pictograph.cli.commands import mcp as mcp_command
from pictograph.mcp import _server

if TYPE_CHECKING:
    from collections.abc import Callable

SRC = Path(__file__).resolve().parents[3] / "src"


class _Stdin:
    def __init__(self, tty: bool) -> None:
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The desks a server was started over, instead of serving; how long a call may wait is on each."""
    desks: list[Any] = []

    def run(desk: Any, *, wait_s: float | None = None) -> None:
        desk.wait_s = wait_s
        desks.append(desk)

    monkeypatch.setattr(_server, "run", run)
    monkeypatch.setattr(sys, "stdin", _Stdin(tty=False))
    return desks


@pytest.fixture
def by_hand(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], served: list[Any]
) -> Callable[..., str]:
    """What a person who runs the program at ``path`` in a terminal reads."""

    def run(path: Path, *args: str) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)
        monkeypatch.setattr(sys, "argv", [str(path)])
        monkeypatch.setattr(sys, "stdin", _Stdin(tty=True))
        assert main(["mcp", *args]) == 0
        assert served == []
        return capsys.readouterr().out

    return run


def _clients(said: str) -> dict[str, list[str]]:
    """The command each client would start, read as that client reads it."""
    lines = [x.strip() for x in said.splitlines()]
    out: dict[str, list[str]] = {}
    for client in ("claude", "codex", "agy"):
        words = shlex.split(next(x for x in lines if f" {client} mcp add" in f" {x}"))
        after = words[words.index("pictograph") + 1 :]
        assert after[0] == "--"
        out[client] = after[1:]
    server = json.loads(next(x for x in lines if '"mcpServers"' in x).partition("other")[2])
    entry = server["mcpServers"]["pictograph"]
    assert set(entry) == {"command", "args"}
    out["other"] = [entry["command"], *entry["args"]]
    return out


@pytest.mark.parametrize("windows", [False, True])
def test_a_person_who_runs_it_is_told_how_to_connect_each_agent(
    by_hand: Callable[..., str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, windows: bool
) -> None:
    """By its whole path: an app's PATH is not a terminal's. On Windows no single quote (cmd.exe takes it for a letter)
    and no JSON in a command (PowerShell takes it apart)."""
    monkeypatch.setattr(mcp_command, "WINDOWS", windows)
    program = tmp_path / "my env" / "bin" / "pictograph"
    said = by_hand(program)
    for client, command in _clients(said).items():
        assert command == [str(program), "mcp"], client
    assert ("'" in said) is not windows


def test_what_the_person_asked_for_is_in_what_they_paste(
    by_hand: Callable[..., str], tmp_path: Path
) -> None:
    said = by_hand(tmp_path / "pictograph", "--budget", "5", "--read-only")
    for client, command in _clients(said).items():
        assert command[1:] == ["mcp", "--budget", "5", "--read-only"], client


def test_asked_for_json_it_prints_the_settings_entry_and_serves_nothing(
    by_hand: Callable[..., str],
    served: list[Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    program = tmp_path / "bin" / "pictograph"
    entry = {"command": str(program), "args": ["mcp", "--budget", "5"]}
    printed = by_hand(program, "--budget", "5", "--json")
    assert json.loads(printed) == {"mcpServers": {"pictograph": entry}}
    # An agent asks from a shell of its own, which is no terminal.
    monkeypatch.setattr(sys, "stdin", _Stdin(tty=False))
    assert main(["mcp", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["mcpServers"]["pictograph"]["args"] == ["mcp"]
    assert served == []


def test_run_with_uvx_it_is_started_with_uvx(by_hand: Callable[..., str], tmp_path: Path) -> None:
    """uv clears its cache: a path into it would stop working."""
    said = by_hand(tmp_path / "uv" / "archive-v0" / "x1" / "bin" / "pictograph")
    for client, command in _clients(said).items():
        assert command == ["uvx", "--from", "pictograph[mcp]", "pictograph", "mcp"], client


def test_it_starts_with_no_key_and_asks_before_spending(
    served: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PICTOGRAPH_API_KEY", raising=False)
    monkeypatch.delenv("PICTOGRAPH_MCP_BUDGET", raising=False)
    assert main(["mcp"]) == 0
    (desk,) = served
    assert (desk.purse.budget, desk.read_only, desk.wait_s) == (None, False, None)


def test_an_environment_that_wants_json_still_gets_the_server(
    served: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """PICTOGRAPH_OUTPUT=json turns every command's --json on. The agent then read a settings file, and had no tools."""
    monkeypatch.setenv("PICTOGRAPH_OUTPUT", "json")
    assert main(["mcp"]) == 0
    assert len(served) == 1


def test_a_longer_wait_is_the_persons_word_on_what_their_agent_allows(
    served: list[Any], by_hand: Callable[..., str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said = by_hand(tmp_path / "pictograph", "--wait", "3600")
    assert _clients(said)["codex"][1:] == ["mcp", "--wait", "3600"]
    monkeypatch.setattr(sys, "stdin", _Stdin(tty=False))
    assert main(["mcp", "--wait", "3600"]) == 0
    assert served[0].wait_s == 3600


@pytest.mark.parametrize("from_env", [True, False])
def test_a_budget_is_dollars_a_month(
    served: list[Any], monkeypatch: pytest.MonkeyPatch, from_env: bool
) -> None:
    if from_env:
        monkeypatch.setenv("PICTOGRAPH_MCP_BUDGET", "7.5")
    assert main(["mcp", "--read-only", *([] if from_env else ["--budget", "7.5"])]) == 0
    (desk,) = served
    assert (desk.purse.budget, desk.read_only) == (7_500_000, True)


def test_without_its_extra_it_says_what_to_install(
    served: list[Any], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = builtins.__import__

    def without(name: str, *a: Any, **kw: Any) -> Any:
        if name == "pictograph.mcp._desk":
            raise ModuleNotFoundError("No module named 'mcp'", name="mcp")
        return real(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", without)
    assert main(["mcp"]) != 0
    assert 'pip install "pictograph[mcp]"' in capsys.readouterr().err
    assert served == []


def test_the_whole_cli_lists_it_too(capsys: pytest.CaptureFixture[str]) -> None:
    from pictograph.cli import _app

    assert _app.main(["--help"]) == 0
    said = " ".join(capsys.readouterr().out.replace("│", " ").split())
    assert "The MCP server for Claude Code, Codex and Antigravity CLI." in said
    assert first_word(["--profile", "work", "mcp", "--budget", "5"]) == "mcp"


def test_an_agent_waits_for_no_other_command_as_it_starts() -> None:
    """An agent starts its servers before its first turn: nothing is loaded that a first answer does not need."""
    code = (
        "import json, sys\n"
        "from pictograph.mcp import _server\n"
        "_server.run = lambda desk, wait_s=None: None\n"
        "from pictograph.cli._entry import main\n"
        "main(['mcp'])\n"
        "print(json.dumps(sorted(m for m in sys.modules if m.startswith('pictograph.cli.commands.') or m in "
        "('torch', 'numpy', 'onnxruntime', 'cv2', 'pictograph.aio', 'pictograph.inference'))))\n"
    )
    ran = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(SRC)},
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    assert ran.returncode == 0, ran.stderr[-1500:]
    assert json.loads(ran.stdout.strip().splitlines()[-1]) == ["pictograph.cli.commands.mcp"]
