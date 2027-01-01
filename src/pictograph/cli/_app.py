"""Top-level Typer app - entry point for the ``pictograph`` CLI."""

from __future__ import annotations

import sys
from typing import Any

import typer

from pictograph.cli._errors import PictographCli
from pictograph.cli._root import LOCAL_HELP, add_root
from pictograph.cli.commands import (
    agents,
    alert_channels,
    annotation_comments,
    annotations as annotations_cmd,
    api_keys,
    auto_annotate,
    classes,
    connectors,
    credits,
    datasets,
    deployments,
    directories,
    explore,
    exports,
    images,
    init,
    jobs,
    local,
    login,
    metrics,
    models,
    notifications,
    organizations,
    profiles,
    sam3,
    search,
    tasks,
    train,
    video,
    webhooks,
    workflows,
)
from pictograph.cli.commands.mcp import MCP_HELP, mcp

#: The panels of ``pictograph --help``, in the order of the work: the documentation's guides and its API reference have the
#: same groups in the same order.
PANELS = DATA, LABEL, TRAIN, DEPLOY, MONITOR, AGENTS, ACCOUNT = (
    "Data",
    "Label",
    "Train",
    "Deploy",
    "Monitor",
    "Agents",
    "Account",
)


class _Cli(PictographCli):
    def list_commands(self, ctx: Any) -> list[str]:
        """By panel (Typer puts every plain command before every group, and a panel where its first one is)."""

        def rank(name: str) -> int:
            return PANELS.index(str(getattr(self.commands[name], "rich_help_panel", DATA)))

        return sorted(super().list_commands(ctx), key=rank)


app = typer.Typer(
    cls=_Cli,
    name="pictograph",
    help="Label images, train vision models and run them, from the terminal. Every command has a twin in the Python SDK.",
    no_args_is_help=True,
    add_completion=True,
    pretty_exceptions_show_locals=False,
)

for group, name, panel, text in (
    (datasets, "datasets", DATA, "Create, list, update, download, archive and delete datasets."),
    (directories, "directories", DATA, "A dataset's directories: list, create, rename, delete."),
    (images, "images", DATA, "Upload, list, tag, split, move, copy and delete images."),
    (video, "video", DATA, "Upload a video and extract its frames into a dataset."),
    (search, "search", DATA, "Find images by similarity or by tag."),
    (connectors, "connectors", DATA, "Import datasets from V7 or Roboflow."),
    (
        explore,
        "explore",
        DATA,
        "The public catalog: datasets and models any organization published.",
    ),
    (classes, "classes", LABEL, "A dataset's classes: list, add, update, remove."),
    (
        annotations_cmd,
        "annotations",
        LABEL,
        "Read, save, delete and import an image's annotations.",
    ),
    (auto_annotate, "auto-annotate", LABEL, "Draft labels with SAM3 or one of your models."),
    (sam3, "sam3", LABEL, "Run SAM3 on any image, URL, video or dataset. Saves nothing."),
    (
        annotation_comments,
        "annotation-comments",
        LABEL,
        "Comments on annotations: add, reply, resolve.",
    ),
    (tasks, "tasks", LABEL, "Annotation tasks, and who has done how much of each."),
    (exports, "exports", TRAIN, "Create, list, download and delete a dataset's exports."),
    (train, "train", TRAIN, "Price, start, watch and cancel training runs."),
    (models, "models", TRAIN, "Your models: list, download, evaluate, run, fork, delete."),
    (metrics, "metrics", TRAIN, "Score predictions against labels on this device."),
    (deployments, "deployments", DEPLOY, "Deploy a model, then send images or stream live video."),
    (
        workflows,
        "workflows",
        DEPLOY,
        "Build, run and serve workflows: detect, track, count, alert.",
    ),
    (local, "local", DEPLOY, LOCAL_HELP),
    (webhooks, "webhooks", MONITOR, "Send events to your server: endpoints and deliveries."),
    (
        alert_channels,
        "alert-channels",
        MONITOR,
        "Where your workflows' alerts go: Slack, email, phones.",
    ),
    (jobs, "jobs", MONITOR, "Every job in one list: get, wait for or cancel one."),
    (
        notifications,
        "notifications",
        MONITOR,
        "Your organization's notifications: list and mark read.",
    ),
    (agents, "agents", AGENTS, "Give a coding agent the Pictograph skill."),
    (api_keys, "api-keys", ACCOUNT, "List, create, update and revoke API keys."),
    (profiles, "profiles", ACCOUNT, "The API keys saved on this device, one profile each."),
    (organizations, "organizations", ACCOUNT, "Your organization, its members and invites."),
    (credits, "credits", ACCOUNT, "Your balance, what was spent, and what a step would cost."),
):
    app.add_typer(group.app, name=name, help=text, rich_help_panel=panel)

app.command("mcp", help=MCP_HELP, rich_help_panel=AGENTS)(mcp)
app.command(
    "init", help="Write an AGENTS.md for this project's coding agents.", rich_help_panel=AGENTS
)(init.command)
app.command(
    "login",
    help="Save an API key on this device (~/.pictograph/config.toml).",
    rich_help_panel=ACCOUNT,
)(login.command)


add_root(app)


def main(argv: list[str] | None = None) -> int:
    """The ``pictograph`` script: run the CLI and return its exit code.

    Every failure is rendered and mapped to its exit code by :class:`PictographCli`.
    """
    code: int = app(args=argv, prog_name="pictograph", standalone_mode=False)
    return code


if __name__ == "__main__":
    sys.exit(main())
