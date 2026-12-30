"""``pictograph alert-channels {create,list,update,delete,test,deliveries,replay}``.

Where your workflows' alerts go. An Alert block names its channels by id::

    pictograph alert-channels create slack --name "#gate-alerts"
    pictograph alert-channels create email --member ana@example.com --name "Night shift"
    pictograph alert-channels test "#gate-alerts"

A Slack channel's address lets whoever has the address post there, so ``create slack`` asks for the
address and does not show what you type. ``--address -`` reads the address from standard input.
"""

from __future__ import annotations

import sys
from typing import Annotated, Any, Literal, cast

import typer

from pictograph.cli._choices import choice
from pictograph.cli._client import get_client
from pictograph.cli._errors import command_group
from pictograph.cli._format import print_json, print_table

app = command_group(no_args_is_help=True)

ADDRESS_HELP = (
    "The Slack channel's address, from your Slack app's Incoming Webhooks page "
    "(https://hooks.slack.com/services/...); - reads the address from standard input."
)
MEMBER_HELP = "A member of your organization the channel reaches, by email (repeatable)."
_Kind = Literal["slack", "email", "phone"]
KINDS: tuple[_Kind, ...] = ("slack", "email", "phone")
CHANNEL = Annotated[str, typer.Argument(help="The channel's name (an id also works).")]


def _address(given: str | None) -> str | None:
    if given == "-":
        return sys.stdin.readline().strip()
    return given


def _shown(channel: Any) -> dict[str, Any]:
    shown: dict[str, Any] = channel.model_dump(mode="json", exclude_none=True)
    return shown


@app.command("create", help="Add a channel: slack, email or phone.")
def create_channel(
    kind: Annotated[
        str,
        typer.Argument(help="slack, email or phone. (A webhook: pictograph webhooks create.)"),
    ],
    name: Annotated[
        str | None, typer.Option("--name", help='What the channel is called, e.g. "#gate-alerts".')
    ] = None,
    address: Annotated[str | None, typer.Option("--address", help=ADDRESS_HELP)] = None,
    member: Annotated[list[str] | None, typer.Option("--member", "-m", help=MEMBER_HELP)] = None,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    what = cast("_Kind", choice("KIND", kind, KINDS))  # (an argument is always given)
    where = _address(address)
    if what == "slack" and where is None:
        where = typer.prompt("The Slack channel's address", hide_input=True).strip()
    try:
        created = get_client(api_key).alert_channels.create(
            what, name=name, address=where, members=member or None
        )
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None
    print_json(_shown(created))


@app.command("list", help="List the channels alerts can go to, webhooks among them.")
def list_channels(
    json_output: Annotated[bool, typer.Option("--json")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    channels = get_client(api_key).alert_channels.list()
    if json_output:
        print_json([_shown(c) for c in channels])
        return
    rows = [
        {
            "id": c.id,
            "name": c.name,
            "kind": c.kind,
            "reaches": ", ".join(m.email for m in c.members) if c.members else c.url or "",
            "on": "yes" if c.enabled else c.disabled_reason or "no",
        }
        for c in channels
    ]
    print_table(rows, title=f"Alert channels ({len(rows)})")


@app.command(
    "update", help="Change a channel's name, whom the channel reaches, or turn it on or off."
)
def update_channel(
    channel: CHANNEL,
    name: Annotated[str | None, typer.Option("--name", help="A new name.")] = None,
    address: Annotated[str | None, typer.Option("--address", help=ADDRESS_HELP)] = None,
    member: Annotated[
        list[str] | None,
        typer.Option("--member", "-m", help=MEMBER_HELP + " Replaces the whole list."),
    ] = None,
    enabled: Annotated[
        bool | None, typer.Option("--enabled/--disabled", help="Turn the channel on or off.")
    ] = None,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    try:
        changed = get_client(api_key).alert_channels.update(
            channel, name=name, address=_address(address), members=member or None, enabled=enabled
        )
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None
    print_json(_shown(changed))


@app.command("delete", help="Remove a channel. Alert blocks send to their other channels.")
def delete_channel(
    channel: CHANNEL,
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    if not yes and not typer.confirm(f"Remove alert channel {channel!r}?"):
        raise typer.Abort()
    get_client(api_key).alert_channels.delete(channel)
    print_json({"channel": channel, "deleted": True})


@app.command("test", help="Send a test alert now, and say whether the alert arrived.")
def send_test_alert(
    channel: CHANNEL,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    came = get_client(api_key).alert_channels.test(channel)
    print_json(came.model_dump(mode="json"))
    if not came.delivered:
        raise typer.Exit(1)


@app.command("deliveries", help="What was sent to a channel, newest first.")
def list_deliveries(
    channel: CHANNEL,
    limit: Annotated[
        int,
        typer.Option(
            "--limit", "-n", min=1, max=200, help="Page size (1-200); --offset reads further pages."
        ),
    ] = 50,
    offset: Annotated[int, typer.Option("--offset")] = 0,
    json_output: Annotated[bool, typer.Option("--json")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    sent = get_client(api_key).alert_channels.deliveries(channel, limit=limit, offset=offset)
    if json_output:
        print_json([d.model_dump(mode="json", exclude_none=True) for d in sent])
        return
    rows = [
        {
            "id": d.id,
            "alert": d.title,
            "workflow": d.workflow_name,
            "status": d.status,
            "why": d.last_error or "",
        }
        for d in sent
    ]
    print_table(rows, title=f"Sent to {channel} ({len(rows)})")


@app.command("replay", help="Send an alert again, by the id `deliveries` gives.")
def replay_delivery(
    delivery: Annotated[str, typer.Argument(help="Delivery UUID.")],
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    get_client(api_key).alert_channels.replay(delivery)
    print_json({"id": delivery, "replayed": True})
