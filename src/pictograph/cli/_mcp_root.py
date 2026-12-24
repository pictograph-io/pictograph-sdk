"""``pictograph mcp`` on a root that holds it alone (the ``pictograph`` script's ``_entry`` picks it by the first
word), for the reason ``_local_root`` has one: an agent waits for its servers as it starts, and the whole CLI imports
every command group. The same root options, the same error contract."""

from __future__ import annotations

from pictograph.cli._errors import command_group
from pictograph.cli._root import add_root
from pictograph.cli.commands.mcp import MCP_HELP, mcp

app = command_group(name="pictograph", no_args_is_help=True, add_completion=False)
add_root(app)
app.command("mcp", help=MCP_HELP)(mcp)


def main(argv: list[str]) -> int:
    code: int = app(args=argv, prog_name="pictograph", standalone_mode=False)
    return code
