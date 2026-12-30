"""Async Alert channels resource - where your workflows' alerts go.

Async twin of :class:`pictograph.resources.alert_channels.AlertChannels`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pictograph.aio.resources import _resolve
from pictograph.models.alert_channel import AlertChannel, AlertDelivery, AlertTest
from pictograph.resources._base import AsyncResource
from pictograph.resources.alert_channels import change_body, channel_body

if TYPE_CHECKING:
    from collections.abc import Sequence

_API = "/api/v1/developer/alert-channels"


class AsyncAlertChannels(AsyncResource):
    """Manage where your workflows' alerts go. Changing them takes an owner's or an admin's key (async)."""

    async def create(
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
        response = await self._transport.request("POST", _API, json=body)
        return self._parse(AlertChannel, response["channel"])

    async def list(self) -> Sequence[AlertChannel]:
        """List every channel an alert can go to, webhooks among them."""
        response = await self._transport.request("GET", _API)
        return self._parse_list(AlertChannel, response.get("channels", []))

    async def update(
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
        channel_id = await _resolve.alert_channel_id(self._transport, channel)
        response = await self._transport.request("PATCH", f"{_API}/{channel_id}", json=body)
        return self._parse(AlertChannel, response["channel"])

    async def delete(self, channel: str) -> None:
        """Remove a channel, by name or id. Alert blocks that name the channel send to their other channels."""
        channel_id = await _resolve.alert_channel_id(self._transport, channel)
        await self._transport.request("DELETE", f"{_API}/{channel_id}")

    async def test(self, channel: str) -> AlertTest:
        """Send a test alert now, and say whether the alert arrived."""
        channel_id = await _resolve.alert_channel_id(self._transport, channel)
        response = await self._transport.request("POST", f"{_API}/{channel_id}/test")
        return self._parse(AlertTest, response)

    async def deliveries(
        self, channel: str, *, limit: int = 50, offset: int = 0
    ) -> Sequence[AlertDelivery]:
        """What was sent to a channel, newest first."""
        channel_id = await _resolve.alert_channel_id(self._transport, channel)
        params = {"limit": limit, "offset": offset}
        response = await self._transport.request(
            "GET", f"{_API}/{channel_id}/deliveries", params=params
        )
        return self._parse_list(AlertDelivery, response.get("deliveries", []))

    async def replay(self, delivery: str) -> None:
        """Send an alert again, by the id :meth:`deliveries` gives."""
        await self._transport.request("POST", f"{_API}/deliveries/{delivery}/replay")
