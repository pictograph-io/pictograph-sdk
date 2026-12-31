"""Alert channels resource - where your workflows' alerts go.

An Alert block tells people what a workflow found, with the picture: in a Slack channel, by email,
on their phones, or to a webhook. Add the channel here, then name the channel's id in the block::

    gate = client.alert_channels.create("slack", address="https://hooks.slack.com/services/...")
    client.alert_channels.test(gate.name)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pictograph.models.alert_channel import AlertChannel, AlertDelivery, AlertTest
from pictograph.resources import _resolve
from pictograph.resources._base import Resource

if TYPE_CHECKING:
    from collections.abc import Sequence

_API = "/api/v1/developer/alert-channels"


def channel_body(
    kind: str,
    name: str | None,
    address: str | None,
    members: Sequence[str] | None,
) -> dict[str, Any]:
    """What a new channel is made of: a Slack channel's ``address``, or the ``members`` an email or a phone channel
    reaches - checked before any request."""
    if kind == "slack" and (address is None or members is not None):
        raise ValueError("A Slack channel takes address=, and no members=.")
    if kind != "slack" and (members is None or address is not None):
        raise ValueError(f"An alert channel of kind {kind!r} takes members=, and no address=.")
    said = {"name": name, "address": address, "members": list(members) if members else None}
    return {"kind": kind, **{k: v for k, v in said.items() if v is not None}}


def change_body(
    name: str | None,
    address: str | None,
    members: Sequence[str] | None,
    enabled: bool | None,
) -> dict[str, Any]:
    """The fields of a channel to change; at least one."""
    said = {
        "name": name,
        "address": address,
        "members": list(members) if members is not None else None,
        "enabled": enabled,
    }
    body = {k: v for k, v in said.items() if v is not None}
    if not body:
        raise ValueError("update() requires at least one field to change")
    return body


class AlertChannels(Resource):
    """Manage where your workflows' alerts go. Changing them takes an owner's or an admin's key."""

    def create(
        self,
        kind: Literal["slack", "email", "phone"],
        *,
        name: str | None = None,
        address: str | None = None,
        members: Sequence[str] | None = None,
    ) -> AlertChannel:
        """Add a channel.

        Args:
            kind: ``"slack"``, ``"email"`` or ``"phone"``. A webhook is added with
                :meth:`pictograph.resources.webhooks.Webhooks.create`, and an alert can go to a webhook too.
            name: What the channel is called, e.g. ``"#gate-alerts"``.
            address: ``slack``: the channel's address, from your Slack app's Incoming Webhooks page. The
                address is stored sealed and never returned.
            members: ``email``, ``phone``: the members of your organization the channel reaches, by email.
        """
        body = channel_body(kind, name, address, members)
        response = self._transport.request("POST", _API, json=body)
        return self._parse(AlertChannel, response["channel"])

    def list(self) -> Sequence[AlertChannel]:
        """List every channel an alert can go to, webhooks among them."""
        response = self._transport.request("GET", _API)
        return self._parse_list(AlertChannel, response.get("channels", []))

    def update(
        self,
        channel: str,
        *,
        name: str | None = None,
        address: str | None = None,
        members: Sequence[str] | None = None,
        enabled: bool | None = None,
    ) -> AlertChannel:
        """Change a channel, by name or id: only the fields you pass change. ``members`` replaces the whole list;
        ``enabled=True`` turns a channel on again that was turned off because nothing was reached."""
        body = change_body(name, address, members, enabled)
        channel_id = _resolve.alert_channel_id(self._transport, channel)
        response = self._transport.request("PATCH", f"{_API}/{channel_id}", json=body)
        return self._parse(AlertChannel, response["channel"])

    def delete(self, channel: str) -> None:
        """Remove a channel, by name or id. Alert blocks that name the channel send to their other channels."""
        channel_id = _resolve.alert_channel_id(self._transport, channel)
        self._transport.request("DELETE", f"{_API}/{channel_id}")

    def test(self, channel: str) -> AlertTest:
        """Send a test alert now, and say whether the alert arrived."""
        channel_id = _resolve.alert_channel_id(self._transport, channel)
        response = self._transport.request("POST", f"{_API}/{channel_id}/test")
        return self._parse(AlertTest, response)

    def deliveries(
        self, channel: str, *, limit: int = 50, offset: int = 0
    ) -> Sequence[AlertDelivery]:
        """What was sent to a channel, newest first."""
        channel_id = _resolve.alert_channel_id(self._transport, channel)
        params = {"limit": limit, "offset": offset}
        response = self._transport.request("GET", f"{_API}/{channel_id}/deliveries", params=params)
        return self._parse_list(AlertDelivery, response.get("deliveries", []))

    def replay(self, delivery: str) -> None:
        """Send an alert again, by the id :meth:`deliveries` gives."""
        self._transport.request("POST", f"{_API}/deliveries/{delivery}/replay")
