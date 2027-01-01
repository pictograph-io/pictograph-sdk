"""``pictograph alert-channels``: what each command asks the SDK for, and that a Slack address is never shown."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from pictograph.cli._app import app as whole
from pictograph.cli.commands.alert_channels import app
from pictograph.models.alert_channel import AlertChannel, AlertDelivery, AlertTest

ADDRESS = "https://hooks.slack.com/services/T0/B0/xyz"
GATE = AlertChannel(id="c1", kind="slack", name="#gate")
NIGHT = AlertChannel(
    id="c2",
    kind="email",
    name="Night",
    enabled=False,
    disabled_reason="Nobody is left.",
    members=[{"id": "u1", "name": "Ana", "email": "ana@example.com"}],  # type: ignore[list-item]
)


@pytest.fixture
def channels() -> Any:
    client = MagicMock()
    client.alert_channels.create.return_value = GATE
    client.alert_channels.update.return_value = GATE
    client.alert_channels.list.return_value = [GATE, NIGHT]
    client.alert_channels.test.return_value = AlertTest(delivered=True)
    client.alert_channels.deliveries.return_value = [
        AlertDelivery(id="d1", event_type="workflow.alert", title="Queue", status="delivered")
    ]
    with patch("pictograph.cli.commands.alert_channels.get_client", return_value=client):
        yield client.alert_channels


def run(*args: str, typed: str | None = None) -> Any:
    return CliRunner().invoke(app, list(args), input=typed)


def test_a_slack_address_is_asked_for_and_never_shown(channels: Any) -> None:
    said = run("create", "slack", "--name", "#gate", typed=f"{ADDRESS}\n")
    assert said.exit_code == 0 and ADDRESS not in said.output
    channels.create.assert_called_once_with("slack", name="#gate", address=ADDRESS, members=None)
    channels.create.reset_mock()
    assert run("create", "SLACK", "--address", "-", typed=f"{ADDRESS}\n").exit_code == 0
    assert channels.create.call_args.kwargs["address"] == ADDRESS


def test_members_are_named_by_email(channels: Any) -> None:
    assert run("create", "email", "-m", "ana@example.com", "-m", "ben@example.com").exit_code == 0
    channels.create.assert_called_once_with(
        "email", name=None, address=None, members=["ana@example.com", "ben@example.com"]
    )


def test_a_kind_there_is_not_and_what_a_kind_does_not_take_are_said(channels: Any) -> None:
    assert run("create", "pager").exit_code == 6
    channels.create.assert_not_called()
    channels.create.side_effect = ValueError("takes members=, and no address=")
    assert run("create", "email").exit_code == 6


def test_the_list_says_whom_each_reaches_and_why_one_is_off(channels: Any) -> None:
    said = run("list").output
    for words in ("#gate", "ana@example.com", "Nobody is"):
        assert words in said
    assert [c["id"] for c in json.loads(run("list", "--json").output)] == ["c1", "c2"]


def test_a_channel_is_changed_turned_off_and_removed(channels: Any) -> None:
    assert run("update", "#gate", "--name", "#front", "--disabled").exit_code == 0
    channels.update.assert_called_once_with(
        "#gate", name="#front", address=None, members=None, enabled=False
    )
    assert run("delete", "#gate", typed="n\n").exit_code == 1
    channels.delete.assert_not_called()
    assert run("delete", "#gate", "--yes").exit_code == 0
    channels.delete.assert_called_once_with("#gate")


def test_a_test_that_did_not_arrive_fails_the_command(channels: Any) -> None:
    assert run("test", "#gate").exit_code == 0
    channels.test.return_value = AlertTest(delivered=False, error="Slack could not be reached.")
    said = run("test", "#gate")
    assert said.exit_code == 1 and "Slack could not be reached." in said.output


def test_what_was_sent_is_read_and_sent_again(channels: Any) -> None:
    assert "Queue" in run("deliveries", "#gate", "-n", "5").output
    channels.deliveries.assert_called_once_with("#gate", limit=5, offset=0)
    assert run("replay", "d1").exit_code == 0
    channels.replay.assert_called_once_with("d1")


def test_the_group_is_the_clis(channels: Any) -> None:
    assert "alert-channels" in CliRunner().invoke(whole, ["--help"]).output
