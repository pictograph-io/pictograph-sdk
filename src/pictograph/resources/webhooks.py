"""Webhooks resource - register outbound sinks + inspect / replay deliveries.

Register an https endpoint, then Pictograph POSTs signed events to it (e.g. when a
workflow run finishes). Deliveries are durable and retried; inspect them with
:meth:`Webhooks.deliveries` and re-queue a failed one with :meth:`Webhooks.replay`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pictograph.models.webhook import (
    CreatedWebhookEndpoint,
    WebhookDelivery,
    WebhookDeliveryStatus,
    WebhookEndpoint,
    WebhookFilters,
)
from pictograph.resources import _resolve
from pictograph.resources._base import Resource

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_ENDPOINTS = "/api/v1/developer/webhooks/endpoints"
_DELIVERIES = "/api/v1/developer/webhooks/deliveries"
_EVENT_TYPES = "/api/v1/developer/webhooks/event-types"

_FILTER_KEYS = frozenset(WebhookFilters.model_fields)


def filters_body(filters: Mapping[str, Any] | WebhookFilters) -> dict[str, Any]:
    """A Live log webhook's filters as the API takes them (``{}`` clears them): only the keys there are -
    ``deployments``, ``workflows``, ``classes``, ``min_confidence``, ``every`` - checked before any request."""
    if isinstance(filters, WebhookFilters):
        return filters.model_dump(exclude_none=True)
    unknown = sorted(set(filters) - _FILTER_KEYS)
    if unknown:
        raise ValueError(
            f"filters take {', '.join(sorted(_FILTER_KEYS))}; got {', '.join(unknown)}."
        )
    checked = WebhookFilters.model_validate(dict(filters))
    conf = checked.min_confidence
    if conf is not None and not 0 <= conf <= 1:
        raise ValueError(f"filters' min_confidence is from 0 to 1; got {conf}.")
    if checked.every is not None and checked.every < 1:
        raise ValueError(f"filters' every is 1 or more; got {checked.every}.")
    return checked.model_dump(exclude_none=True)


class Webhooks(Resource):
    """Manage outbound webhook endpoints and their delivery log."""

    def create(
        self,
        url: str,
        *,
        description: str | None = None,
        event_types: list[str] | None = None,
        auth_headers: dict[str, str] | None = None,
        filters: Mapping[str, Any] | WebhookFilters | None = None,
    ) -> CreatedWebhookEndpoint:
        """Register an endpoint. Returns the endpoint and its signing secret, which the app
        shows again under Settings → Webhooks.

        ``url`` must be https and publicly routable (private / loopback / cloud-metadata
        targets are rejected). Verify deliveries with the returned secret.

        ``auth_headers`` are optional custom request headers (e.g.
        ``{"Authorization": "Bearer …"}``) sent on every delivery, so the endpoint can
        sit behind your own gateway - complementary to the signature, not a replacement.
        They are stored encrypted and never returned by :meth:`list` / :meth:`get`
        (only their names are, as ``auth_header_names``).

        ``filters`` choose what the Live log's webhooks (``deployment.frames``, ``capture.saved``,
        ``session.status``) send - ``{"deployments": [...], "workflows": [...], "classes": [...],
        "min_confidence": 0.6, "every": 5}``, deployments and workflows by name (a ``session.status`` record
        carries no annotations: only those two choose it). Those event types go only to an endpoint that
        names them in ``event_types``.
        """
        body: dict[str, Any] = {"url": url}
        if description is not None:
            body["description"] = description
        if event_types is not None:
            body["event_types"] = event_types
        if auth_headers is not None:
            body["auth_headers"] = auth_headers
        if filters is not None:
            body["filters"] = filters_body(filters)
        response = self._transport.request("POST", _ENDPOINTS, json=body)
        return self._parse(CreatedWebhookEndpoint, response)

    def event_types(self) -> list[str]:
        """The canonical event types you can subscribe an endpoint to. An endpoint
        with an EMPTY subscription receives all of them (including ones added later) but the Live
        log's - ``deployment.frames``, ``capture.saved`` and ``session.status`` go only to an endpoint that names
        them."""
        response = self._transport.request("GET", _EVENT_TYPES)
        types: list[str] = response.get("event_types", [])
        return types

    def list(self) -> Sequence[WebhookEndpoint]:
        """List every webhook endpoint in your organization."""
        response = self._transport.request("GET", _ENDPOINTS)
        return self._parse_list(WebhookEndpoint, response.get("endpoints", []))

    def get(self, endpoint: str) -> WebhookEndpoint:
        """Fetch a single endpoint by its registered URL (an id also works)."""
        endpoint_id = _resolve.webhook_endpoint_id(self._transport, endpoint)
        response = self._transport.request("GET", f"{_ENDPOINTS}/{endpoint_id}")
        return self._parse(WebhookEndpoint, response["endpoint"])

    def update(
        self,
        endpoint: str,
        *,
        url: str | None = None,
        description: str | None = None,
        event_types: Sequence[str] | None = None,
        enabled: bool | None = None,
        auth_headers: dict[str, str] | None = None,
        filters: Mapping[str, Any] | WebhookFilters | None = None,
    ) -> WebhookEndpoint:
        """Update an endpoint's ``url`` / ``description`` / ``event_types`` /
        ``enabled`` state (only the fields you pass change). Re-enabling a
        disabled endpoint clears its failure health state.

        ``auth_headers`` replaces the endpoint's custom headers wholesale; pass ``{}``
        to clear them. Without the argument they are left unchanged. ``filters`` replace
        the Live log webhooks' filters the same way (``{}`` clears them).
        """
        body: dict[str, Any] = {}
        if url is not None:
            body["url"] = url
        if description is not None:
            body["description"] = description
        if event_types is not None:
            body["event_types"] = list(event_types)
        if enabled is not None:
            body["enabled"] = enabled
        if auth_headers is not None:
            body["auth_headers"] = auth_headers
        if filters is not None:
            body["filters"] = filters_body(filters)
        if not body:
            raise ValueError("update() requires at least one field to change")
        endpoint_id = _resolve.webhook_endpoint_id(self._transport, endpoint)
        response = self._transport.request("PATCH", f"{_ENDPOINTS}/{endpoint_id}", json=body)
        return self._parse(WebhookEndpoint, response["endpoint"])

    def delete(self, endpoint: str) -> None:
        """Delete an endpoint, by its registered URL, and its delivery history."""
        endpoint_id = _resolve.webhook_endpoint_id(self._transport, endpoint)
        self._transport.request("DELETE", f"{_ENDPOINTS}/{endpoint_id}")

    def test(self, endpoint: str) -> dict[str, Any]:
        """Send a synthetic signed test event; returns the immediate delivery result."""
        endpoint_id = _resolve.webhook_endpoint_id(self._transport, endpoint)
        result: dict[str, Any] = self._transport.request("POST", f"{_ENDPOINTS}/{endpoint_id}/test")
        return result

    def rotate_secret(self, endpoint: str) -> CreatedWebhookEndpoint:
        """Make a new signing secret for an endpoint (the app shows it again under
        Settings → Webhooks). The previous secret stays valid during a grace window
        (deliveries carry both signatures), so you can swap receivers with no downtime."""
        endpoint_id = _resolve.webhook_endpoint_id(self._transport, endpoint)
        response = self._transport.request("POST", f"{_ENDPOINTS}/{endpoint_id}/rotate-secret")
        return self._parse(CreatedWebhookEndpoint, response)

    def deliveries(
        self,
        *,
        endpoint: str | None = None,
        status: WebhookDeliveryStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Sequence[WebhookDelivery]:
        """List webhook deliveries, optionally filtered by endpoint and/or status."""
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if endpoint is not None:
            params["endpoint"] = _resolve.webhook_endpoint_id(self._transport, endpoint)
        if status is not None:
            params["status"] = status
        response = self._transport.request("GET", _DELIVERIES, params=params)
        return self._parse_list(WebhookDelivery, response.get("deliveries", []))

    def replay(self, delivery: str) -> None:
        """Re-queue a failed / dead-letter delivery with a fresh retry budget."""
        self._transport.request("POST", f"{_DELIVERIES}/{delivery}/replay")
