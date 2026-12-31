"""Alert channel models - where a workflow's alerts go, and what was sent there.

An Alert block of a workflow names its channels by id; :class:`~pictograph.resources.alert_channels.AlertChannels`
keeps them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AlertChannelKind = Literal["slack", "email", "phone", "webhook"]
AlertDeliveryStatus = Literal["pending", "delivered", "failed", "dead_letter"]


class AlertMember(BaseModel):
    """A member an email or a phone channel reaches."""

    model_config = ConfigDict(extra="ignore")

    id: str
    name: str | None = None
    email: str


class AlertChannel(BaseModel):
    """Somewhere alerts go: a Slack channel, members' emails, members' phones, or a webhook."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(description="What an Alert block's ``channels`` holds.")
    kind: AlertChannelKind | str
    name: str
    enabled: bool = Field(
        default=True,
        description="Whether alerts are sent there; turned off when nothing is reached.",
    )
    disabled_reason: str | None = Field(default=None, description="Why the channel was turned off.")
    url: str | None = Field(default=None, description="A webhook's address.")
    members: list[AlertMember] | None = Field(
        default=None, description="Whom an email or a phone channel reaches."
    )
    last_delivery_at: datetime | None = Field(
        default=None, description="When something was last sent there."
    )
    created_at: datetime | None = None


class AlertTest(BaseModel):
    """What came of a test alert."""

    model_config = ConfigDict(extra="ignore")

    delivered: bool
    error: str | None = Field(default=None, description="Why the test did not arrive.")


class AlertDelivery(BaseModel):
    """One alert sent to one channel, retries included."""

    model_config = ConfigDict(extra="ignore")

    id: str
    event_type: str = Field(description="workflow.alert, or workflow.alert.test for a test.")
    title: str | None = None
    workflow_name: str | None = None
    at: datetime | None = Field(default=None, description="When what the alert tells happened.")
    status: AlertDeliveryStatus | str = Field(
        description="pending (being tried), delivered, failed or dead_letter (out of retries)."
    )
    attempts: int = Field(default=0, description="Tries so far.")
    last_error: str | None = Field(default=None, description="Why the last try did not arrive.")
    created_at: datetime | None = None
    delivered_at: datetime | None = None
