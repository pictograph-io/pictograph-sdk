"""``pictograph mcp``: eyes for agents. The MCP server a Claude Code, Cursor or other agent starts on this device."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from pictograph.cli._client import get_client
from pictograph.cli._errors import CliError, ExitCode

#: One line on either root (``_app``, ``_mcp_root``).
MCP_HELP = (
    "Eyes for agents: the MCP server Claude Code, Cursor and other agents start on this device."
)
#: What a person who runs it by hand is told: an agent starts it, and here is how.
BY_HAND = """\
An agent starts this, not a person. Connect yours once:

  Claude Code   claude mcp add pictograph -- {line}
  Codex         codex mcp add pictograph -- {line}
  VS Code{code}
  Cursor, Claude Desktop and others, among their MCP servers:
                {servers}

Then ask it to watch your camera. It uses the API key `pictograph login` saved. Paid steps ask you first; to let an
agent spend on its own, add a monthly budget in dollars: pictograph mcp --budget 5"""


#: A Windows terminal reads quotes its own way.
WINDOWS = os.name == "nt"


def _server(args: list[str]) -> dict[str, Any]:
    """What an agent starts: this program by its whole path (an app's PATH is not a terminal's), or ``uvx`` when that is
    what ran it, whose own copy of the program does not stay."""
    found = shutil.which(sys.argv[0]) or shutil.which("pictograph")
    path = Path(found).absolute() if found else Path("pictograph")
    if any(part.startswith("archive-v") for part in path.parts):
        return {"command": "uvx", "args": ["--from", "pictograph[mcp]", "pictograph", *args]}
    return {"command": str(path), "args": args}


def _by_hand(server: dict[str, Any]) -> str:
    """:data:`BY_HAND` with the command each agent starts, as this device's terminal takes it."""
    command = [server["command"], *server["args"]]
    if WINDOWS:  # no quoting of JSON is right in both cmd.exe and PowerShell
        line = subprocess.list2cmdline(command)
        entry = json.dumps({"servers": {"pictograph": server}})
        code = f', in the file "MCP: Open User Configuration" opens:\n{" " * 16}{entry}'
    else:
        line = shlex.join(command)
        code = f"       code --add-mcp {shlex.quote(json.dumps({'name': 'pictograph', **server}))}"
    servers = json.dumps({"mcpServers": {"pictograph": server}})
    return BY_HAND.format(line=line, code=code, servers=servers)


def mcp(
    budget: Annotated[
        float | None,
        typer.Option(
            "--budget",
            envvar="PICTOGRAPH_MCP_BUDGET",
            min=0,
            help="Dollars a month the agents on this device may spend without asking. Default: every paid step asks "
            "you first.",
        ),
    ] = None,
    read_only: Annotated[
        bool,
        typer.Option(
            "--read-only", help="Leave out every tool that changes your organization or spends."
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print the entry for an agent's MCP settings file, and stop."),
    ] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    """Serve MCP over stdin and stdout until the agent hangs up."""
    if json_output or sys.stdin.isatty():
        asked = [] if budget is None else ["--budget", f"{budget:g}"]
        server = _server(["mcp", *asked, *(["--read-only"] if read_only else [])])
        if json_output:
            typer.echo(json.dumps({"mcpServers": {"pictograph": server}}, indent=2))
        else:
            typer.echo(_by_hand(server))
        return
    try:
        from pictograph.mcp._desk import Desk
        from pictograph.mcp._server import run
    except ModuleNotFoundError as exc:
        if exc.name not in ("mcp", "mcp_types"):
            raise
        raise CliError(
            "pictograph mcp needs the mcp extra.",
            exit_code=ExitCode.INVALID,
            code="extra_missing",
            fix='pip install "pictograph[mcp]"',
        ) from None
    run(Desk(client=lambda: get_client(api_key), budget_usd=budget, read_only=read_only))


__all__ = ["BY_HAND", "MCP_HELP", "mcp"]
