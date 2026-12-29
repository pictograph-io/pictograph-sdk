"""The ``pictograph`` script (``pyproject.toml``'s entry point): ``pictograph local ...`` runs on the lean root that
holds the local commands alone (``_local_root``), ``pictograph mcp`` on the one that holds it alone (``_mcp_root``);
everything else on the whole CLI (``_app``). Every root takes the same root options and fails the same way."""

from __future__ import annotations

import sys

#: The root options that take a value (their value is never the first word).
_VALUED = ("--profile",)


def first_word(argv: list[str]) -> str | None:
    """The command's first word, past the root's own options (``--profile X``, ``--version``); None: none."""
    skip = False
    for word in argv:
        if skip:
            skip = False
            continue
        if word in _VALUED:
            skip = True
            continue
        if word.startswith("-"):
            continue
        return word
    return None


#: What the CLI's own extra brings: a `pip install pictograph` alone has the library, and this script beside it.
_EXTRA = ("typer", "rich", "tomli")
NO_EXTRA = """The pictograph command needs the CLI's extra. Install the extra:

    pip install "pictograph[cli]"
"""


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        return _run(args)
    except ModuleNotFoundError as e:
        if (e.name or "").split(".")[0] not in _EXTRA:
            raise
        sys.stderr.write(NO_EXTRA)
        return 1


def _run(args: list[str]) -> int:
    word = first_word(args)
    if word == "local":
        from pictograph.cli._local_root import main as local_main

        return local_main(args)
    if word == "mcp":
        from pictograph.cli._mcp_root import main as mcp_main

        return mcp_main(args)
    from pictograph.cli._app import main as full_main

    return full_main(args)


if __name__ == "__main__":
    sys.exit(main())
