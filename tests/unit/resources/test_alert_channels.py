"""``client.alert_channels`` and its async twin: what each call sends, what a channel is named by, and what is refused
before any request."""

from __future__ import annotations

import inspect
import json
from typing import TYPE_CHECKING, Any

import pytest

from pictograph import AsyncClient, Client
from pictograph.exceptions import NotFoundError
from pictograph.models.alert_channel import AlertChannel, AlertDelivery, AlertTest

if TYPE_CHECKING:
    from pytest_httpx import HTTPXMock

pytestmark = pytest.mark.anyio
BASE = "https://api.test.local"
API = f"{BASE}/api/v1/developer/alert-channels"
SLACK_ID = "11111111-2222-4333-8444-555555555555"
ADDRESS = "https://hooks.slack.com/services/T0/B0/xyz"
SLACK = {"id": SLACK_ID, "kind": "slack", "name": "#gate", "enabled": True, "members": None}
NIGHT = {
    "id": "22222222-2222-4333-8444-555555555555",
    "kind": "email",
    "name": "Night shift",
    "enabled": False,
    "disabled_reason": "Nobody this channel reaches is a member any more.",
    "members": [{"id": "u1", "name": "Ana", "email": "ana@example.com"}],
    "something_new": 1,
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Either:
    """One of the two clients, called alike."""

    def __init__(self, asynchronous: bool) -> None:
        self.asynchronous = asynchronous

    async def __call__(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if not self.asynchronous:
            with Client(api_key="pk_live_x", base_url=BASE, max_retries=0) as client:
                return getattr(client.alert_channels, method)(*args, **kwargs)
        async with AsyncClient(api_key="pk_live_x", base_url=BASE, max_retries=0) as twin:
            answer = getattr(twin.alert_channels, method)(*args, **kwargs)
            assert inspect.isawaitable(answer)
            return await answer


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def call(request: pytest.FixtureRequest) -> Either:
    return Either(request.param)


def _sent(httpx_mock: HTTPXMock) -> list[tuple[str, str, Any]]:
    return [
        (r.method, str(r.url).removeprefix(API), json.loads(r.content) if r.content else None)
        for r in httpx_mock.get_requests()
    ]


async def test_a_channel_is_added_by_its_address_or_its_members(
    call: Either, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(json={"channel": SLACK})
    httpx_mock.add_response(json={"channel": NIGHT})
    gate = await call("create", "slack", address=ADDRESS, name="#gate")
    night = await call("create", "email", members=("ana@example.com",))
    assert isinstance(gate, AlertChannel) and (gate.id, gate.members) == (SLACK_ID, None)
    assert night.members[0].email == "ana@example.com" and not night.enabled
    assert _sent(httpx_mock) == [
        ("POST", "", {"kind": "slack", "name": "#gate", "address": ADDRESS}),
        ("POST", "", {"kind": "email", "members": ["ana@example.com"]}),
    ]


@pytest.mark.parametrize(
    ("args", "words"),
    [
        (("slack", {}), "address="),
        (("slack", {"address": ADDRESS, "members": ["a@b.c"]}), "no members="),
        (("email", {}), "members="),
        (("phone", {"members": ["a@b.c"], "address": ADDRESS}), "no address="),
    ],
)
async def test_what_a_kind_does_not_take_costs_no_request(
    call: Either, httpx_mock: HTTPXMock, args: tuple[str, dict[str, Any]], words: str
) -> None:
    with pytest.raises(ValueError, match=words):
        await call("create", args[0], **args[1])
    assert httpx_mock.get_requests() == []


async def test_a_channel_is_named_by_its_name_or_its_id(
    call: Either, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(method="GET", url=API, json={"channels": [NIGHT, SLACK]})
    httpx_mock.add_response(method="PATCH", json={"channel": {**SLACK, "name": "#front"}})
    httpx_mock.add_response(method="DELETE", json={"deleted": True})
    assert (await call("update", "#gate", name="#front", enabled=False)).name == "#front"
    assert await call("delete", SLACK_ID) is None
    assert _sent(httpx_mock) == [
        ("GET", "", None),
        ("PATCH", f"/{SLACK_ID}", {"name": "#front", "enabled": False}),
        ("DELETE", f"/{SLACK_ID}", None),
    ]


async def test_a_name_nobody_has_is_not_found_and_changes_nothing(
    call: Either, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(method="GET", url=API, json={"channels": [SLACK]})
    with pytest.raises(NotFoundError, match="No alert channel named '#yard'"):
        await call("delete", "#yard")
    assert len(httpx_mock.get_requests()) == 1


async def test_nothing_to_change_is_said_before_any_request(
    call: Either, httpx_mock: HTTPXMock
) -> None:
    with pytest.raises(ValueError, match="at least one field"):
        await call("update", "#gate")
    assert httpx_mock.get_requests() == []


async def test_a_test_and_what_was_sent_and_sending_again(
    call: Either, httpx_mock: HTTPXMock
) -> None:
    lost = {
        "id": "d1",
        "event_type": "workflow.alert",
        "title": "Long queue",
        "workflow_name": "Gate",
        "status": "dead_letter",
        "attempts": 3,
        "last_error": "Slack did not answer in time.",
        "created_at": "2026-12-30T14:03:05Z",
    }
    httpx_mock.add_response(method="POST", json={"delivered": False, "error": "Not there."})
    httpx_mock.add_response(method="GET", json={"deliveries": [lost], "pagination": {}})
    httpx_mock.add_response(method="POST", json={"replayed": True})
    came = await call("test", SLACK_ID)
    assert isinstance(came, AlertTest) and (came.delivered, came.error) == (False, "Not there.")
    [sent] = await call("deliveries", SLACK_ID, limit=5, offset=10)
    assert isinstance(sent, AlertDelivery)
    assert (sent.title, sent.workflow_name, sent.status) == ("Long queue", "Gate", "dead_letter")
    assert await call("replay", "d1") is None
    assert [(m, p) for m, p, _ in _sent(httpx_mock)] == [
        ("POST", f"/{SLACK_ID}/test"),
        ("GET", f"/{SLACK_ID}/deliveries?limit=5&offset=10"),
        ("POST", "/deliveries/d1/replay"),
    ]
