"""``pictograph agents install-skill``: the bundled Pictograph skill, where a coding agent looks for its skills."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Annotated

import typer

from pictograph._path_safety import safe_path_component
from pictograph.cli._errors import command_group
from pictograph.cli._format import print_json
from pictograph.skills import skill_path

app = command_group(no_args_is_help=True)

#: Where each program reads a person's own skills. Codex and Antigravity CLI share one folder.
_FOLDERS = {
    "claude-code": Path(".claude/skills"),
    "codex": Path(".agents/skills"),
    "antigravity": Path(".agents/skills"),
}
#: ``both``: what 1.70.34 and older called a copy for Claude Code and a zip for claude.ai at once.
_TARGETS = (*_FOLDERS, "claude-ai", "both")


@app.callback()
def _group() -> None:
    """Keeps ``install-skill`` a command of its own while it is the only one."""


@app.command(
    "install-skill",
    help="Copy the pictograph-cv skill to where your agent reads skills: how to use the CLI and the "
    "Python SDK, step by step. In Claude Code, the plugin brings the skill and the MCP server in one "
    "step: /plugin install pictograph --marketplace pictograph-io/pictograph-sdk",
)
def install_skill(
    target: Annotated[
        str,
        typer.Option(
            "--target",
            help="claude-code (~/.claude/skills), codex or antigravity (~/.agents/skills), or claude-ai "
            "(a zip to upload there).",
        ),
    ] = "claude-code",
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Write to this directory instead, such as ./.agents/skills in a repository.",
        ),
    ] = None,
    skill_name: Annotated[
        str,
        typer.Option("--skill", help="Skill name (default: pictograph-cv)."),
    ] = "pictograph-cv",
) -> None:
    if target not in _TARGETS:
        raise typer.BadParameter(
            f"Invalid target: {target!r}. Use claude-code, codex, antigravity or claude-ai.",
            param_hint="--target",
        )
    # A skill name is a slug, and it is about to be joined to a folder and
    # handed to shutil.rmtree. Unvalidated, `--skill ..` resolves dest to
    # ~/.claude and deletes the user's entire Claude configuration; `--skill
    # ../../x` reaches further still. Reject anything that is not one component.
    if skill_name != safe_path_component(skill_name):
        raise typer.BadParameter(
            f"Invalid skill name: {skill_name!r}. Expected a plain name such as "
            "'pictograph-cv' - no path separators or '..'.",
            param_hint="--skill",
        )
    src = skill_path(skill_name)

    results: dict[str, str] = {}

    folder = _FOLDERS.get("claude-code" if target == "both" else target)
    if folder is not None:
        dest_root = output_dir or (Path.home() / folder)
        dest = dest_root / skill_name
        dest_root.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        results["path"] = str(dest)

    if target in ("claude-ai", "both"):
        zip_dest = (output_dir or Path.cwd()) / f"{skill_name}.zip"
        # shutil.make_archive expects basename without extension.
        archive = shutil.make_archive(
            base_name=str(zip_dest.with_suffix("")),
            format="zip",
            root_dir=str(src.parent),
            base_dir=skill_name,
        )
        results["claude_ai_zip"] = archive

    print_json({"installed": True, "skill": skill_name, **results})


__all__ = ["app"]
