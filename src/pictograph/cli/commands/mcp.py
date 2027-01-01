"""``pictograph mcp``: the MCP server an agent (Claude Code, Codex, Antigravity CLI) starts on this device."""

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
    "The MCP server for Claude Code, Codex and Antigravity CLI. Run `pictograph mcp` to see how to connect "
    "your agent."
)
#: What a person who runs it by hand is told: an agent starts it, and here is how.
BY_HAND = """\
An agent starts this server, not a person. Connect your agent once:

  Claude Code       claude mcp add --scope user pictograph -- {line}
  Codex             codex mcp add pictograph -- {line}
  Antigravity CLI   agy mcp add pictograph -- {line}
  Any other         {servers}

Then ask for what you want, such as "watch my camera and tell me when somebody comes in". The server uses the
API key `pictograph login` saved. Paid steps ask you first; to let an agent spend without asking, add a monthly
budget in dollars:
pictograph mcp --budget 5"""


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
    join = subprocess.list2cmdline if WINDOWS else shlex.join
    return BY_HAND.format(
        line=join([server["command"], *server["args"]]),
        servers=json.dumps({"mcpServers": {"pictograph": server}}),
    )


def mcp(
    ctx: typer.Context,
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
    wait: Annotated[
        float | None,
        typer.Option(
            "--wait",
            min=1,
            max=86_400,
            help="Seconds one call may wait for an event or a job. Default: what your agent allows. In Codex, "
            "first raise tool_timeout_sec, which ends a call after 60 s.",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print the entry for an agent's MCP settings file, and stop."),
    ] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    """Serve MCP over stdin and stdout until the agent hangs up."""
    # (PICTOGRAPH_OUTPUT=json turns every --json on: the agent that starts the server still gets the server)
    # (compared by its name: Typer brings a click of its own)
    source = getattr(ctx.get_parameter_source("json_output"), "name", "")
    if (json_output and source != "DEFAULT_MAP") or sys.stdin.isatty():
        asked = [] if budget is None else ["--budget", f"{budget:g}"]
        asked += [] if wait is None else ["--wait", f"{wait:g}"]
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
    desk = Desk(client=lambda: get_client(api_key), budget_usd=budget, read_only=read_only)
    run(desk, wait_s=wait)


__all__ = ["BY_HAND", "MCP_HELP", "mcp"]
