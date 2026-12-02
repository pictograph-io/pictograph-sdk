"""The ``pictograph`` root's own options - the eager ``--version`` and the ``--profile`` every command runs as - for
both roots: the whole CLI (``pictograph.cli._app``) and Pictograph local's lean one (``pictograph.cli._local_root``)."""

from __future__ import annotations

from typing import Annotated

import typer

from pictograph._version import __version__
from pictograph.cli._config import set_flag_profile


def _version_callback(show: bool) -> None:
    if show:
        typer.echo(f"pictograph {__version__}")
        raise typer.Exit()


def add_root(app: typer.Typer) -> None:
    """``app``'s root callback: the eager --version flag, and the profile every command runs as."""

    @app.callback()
    def _root(
        version: Annotated[
            bool,
            typer.Option(
                "--version",
                "-V",
                callback=_version_callback,
                is_eager=True,
                help="Show CLI version and exit.",
            ),
        ] = False,
        profile: Annotated[
            str | None,
            typer.Option(
                "--profile",
                help="Run as this profile of ~/.pictograph/config.toml - one per API key "
                "(organization), saved with `pictograph login --profile <name>`. Also "
                "PICTOGRAPH_PROFILE.",
            ),
        ] = None,
    ) -> None:
        """Root callback: the eager --version flag, and the profile every command runs as."""
        del version  # answered (and exited on) by its eager callback, before this body runs
        try:
            set_flag_profile(profile)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--profile") from None


#: The local group's one line on either root.
LOCAL_HELP = (
    "Pictograph local: deployments and workflows run on this machine, offline - the local UI, headless runs, their "
    "logs."
)
