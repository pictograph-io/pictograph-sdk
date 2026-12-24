"""``pictograph local ...`` on a root that holds the local commands alone (the ``pictograph`` script's ``_entry``
picks it by the first word): the whole CLI imports every command group - the deployments' streaming client, the
agents' registry - which cost a local start 0.3 s before its engine was even asked (2026-11-29, Noah: "prioritize ...
the startup time to be as minimal as possible"). The same root options, the same error contract (``command_group``),
the same local group as the whole CLI's."""

from __future__ import annotations

from pictograph.cli._errors import command_group
from pictograph.cli._root import LOCAL_HELP, add_root
from pictograph.cli.commands import local

app = command_group(name="pictograph", no_args_is_help=True, add_completion=False)
add_root(app)
app.add_typer(local.app, name="local", help=LOCAL_HELP)


def main(argv: list[str]) -> int:
    code: int = app(args=argv, prog_name="pictograph", standalone_mode=False)
    return code
