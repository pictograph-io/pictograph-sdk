"""A stream's news sent as it happens (``_events``), over a real MCP client: what one may subscribe to, what a message
says and when it comes, and where a subscription goes on from. The fields are the extension's (SEP-3415), word for word."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from mcp.client import Client
from mcp.client.extension import ClientExtension, NotificationBinding
from mcp.shared.exceptions import MCPError
from mcp_types import NotificationParams, Request
from pydantic import ConfigDict, TypeAdapter

from pictograph.mcp import _events
from pictograph.mcp._events import HAPPENED, IDENTIFIER
from pictograph.mcp._feed import Happening, Scene, Seen
from pictograph.mcp._scenes import Place, Places
from pictograph.mcp._server import build
from pictograph.mcp._watch import Watch

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from pictograph.mcp._desk import Desk

_ID = "io.modelcontextprotocol/subscriptionId"
KINDS = ("active", "event", "error", "heartbeat", "terminated")


@pytest.fixture(autouse=True)
def _quick(monkeypatch: pytest.MonkeyPatch) -> None:
    """The waits of a real stream, a hundredth as long."""
    monkeypatch.setattr(_events, "GATHER_S", 0.02)
    monkeypatch.setattr(_events, "TICK_S", 0.005)
    monkeypatch.setattr(_events, "GONE_S", 0.15)


class _Any(NotificationParams):
    model_config = ConfigDict(extra="allow")


class Heard(ClientExtension):
    """A client that takes the extension's messages: each as (what it is, its params as they came)."""

    identifier = IDENTIFIER

    def __init__(self) -> None:
        self.got: list[tuple[str, dict[str, Any]]] = []

    def notifications(self) -> list[NotificationBinding[Any]]:
        def hear(kind: str) -> Callable[[_Any], Awaitable[None]]:
            async def heard(p: _Any) -> None:
                self.got.append((kind, p.model_dump(by_alias=True, mode="json")))

            return heard

        return [
            NotificationBinding(
                method=f"notifications/events/{k}", params_type=_Any, handler=hear(k)
            )
            for k in KINDS
        ]

    def of(self, kind: str) -> list[dict[str, Any]]:
        return [p for k, p in self.got if k == kind]

    async def wait(self, kind: str, count: int = 1) -> list[dict[str, Any]]:
        with anyio.fail_after(5):
            while len(self.of(kind)) < count:
                await anyio.sleep(0.005)
        return self.of(kind)


def opened(desk: Desk, name: str = "door") -> Watch:
    """A stream the desk watches, whose feed the test writes."""
    watch = Watch(name, run="deployment", source="camera")
    watch.state = "running"
    watch.places = Places({"m0": Place("gate", "line"), "m1": Place("yard", "zone")})
    watch._wall = 1_790_000_000.0
    desk.keep(watch)
    return watch


def at(watch: Watch, seq: int | None = None) -> str:
    """The cursor of a client that has read a stream this far; None: all of it."""
    return _events._Place(watch, watch.feed.cursor if seq is None else seq).cursor


def crossed(watch: Watch, t: float, track: int = 1, name: str = "car") -> None:
    """Somebody over a line, at a time of the stream."""
    watch.feed.see(
        Scene(t=t, index=round(t * 10), seen=(Seen(name, 0.9, (0.4, 0.4, 0.1, 0.1), track),))
    )
    watch.feed.tell(Happening(t, "crossing", "line.gate", "out", name, track))


async def ask(client: Client, method: str, **params: Any) -> dict[str, Any]:
    request: Any = Request[dict[str, Any], str](method=f"events/{method}", params=params)
    return await client.session.send_request(request, TypeAdapter(dict[str, Any]))


def talk(desk: Desk, say: Callable[[Client, Heard], Awaitable[Any]]) -> Any:
    async def main() -> Any:
        heard = Heard()
        async with Client(build(desk), extensions=[heard]) as client:
            return await say(client, heard)

    return anyio.run(main)


def subscribed(desk: Desk, say: Callable[[Client, Heard], Awaitable[Any]], **params: Any) -> Any:
    """``say`` with one subscription open."""

    async def main(client: Client, heard: Heard) -> Any:
        async with anyio.create_task_group() as group:
            params.setdefault("arguments", {"every": 1})
            group.start_soon(lambda: ask(client, "stream", name=HAPPENED, **params))
            await heard.wait("active")
            out = await say(client, heard)
            group.cancel_scope.cancel()
        return out

    return talk(desk, main)


# ------------------------------------------------------------------------------------------------- what there is


def test_a_client_is_told_there_are_events_and_what_they_are(desk: Desk) -> None:
    async def say(client: Client, _heard: Heard) -> Any:
        assert (client.server_capabilities.extensions or {})[IDENTIFIER] == {}
        return await ask(client, "list")

    listed = talk(desk, say)
    assert listed["resultType"] == "complete" and "nextCursor" not in listed
    [event] = listed["events"]
    assert (event["name"], event["delivery"]) == ("stream.happened", ["push", "poll"])
    assert set(event["inputSchema"]["properties"]) == {
        "stream",
        "classes",
        "kinds",
        "places",
        "every",
    }
    assert event["inputSchema"]["additionalProperties"] is False
    assert not {"anyOf", "oneOf", "allOf"} & set(str(event["inputSchema"]).split("'"))
    assert event["payloadSchema"]["required"] == ["stream", "lines"]
    assert len(event["description"]) < 1000


@pytest.mark.parametrize(
    ("params", "code", "words"),
    [
        (
            {"name": "stream.seen"},
            -32023,
            "There is no event 'stream.seen'. There is stream.happened.",
        ),
        ({"arguments": {"stream": "yard"}}, -32602, "No stream is named 'yard'. Watching: door."),
        ({"arguments": {"class": "car"}}, -32602, "class: Extra inputs are not permitted"),
        ({"arguments": {"every": 0}}, -32602, "every: Input should be greater than or equal to 1"),
        ({"arguments": {"kinds": ["crossing"]}}, -32602, "kinds.0: Input should be"),
        (
            {"arguments": {"places": ["gaet"]}},
            -32602,
            "No line or zone is named 'gaet'. There is line.gate, zone.yard.",
        ),
    ],
)
@pytest.mark.parametrize("how", ["stream", "poll"])
def test_what_cannot_be_subscribed_to_is_refused_in_words(
    desk: Desk, how: str, params: dict[str, Any], code: int, words: str
) -> None:
    opened(desk)

    async def say(client: Client, heard: Heard) -> None:
        with pytest.raises(MCPError) as refused:
            await ask(client, how, **{"name": HAPPENED, **params})
        assert refused.value.error.code == code
        assert refused.value.error.message.startswith(words)
        assert heard.got == []  # no stream opened

    talk(desk, say)


# ------------------------------------------------------------------------------------------------- what is told, and when


def test_a_crossing_is_told_as_it_happens_and_what_was_there_before_is_not(desk: Desk) -> None:
    watch = opened(desk)
    crossed(watch, 1.0)

    async def say(_client: Client, heard: Heard) -> None:
        [active] = heard.of("active")
        assert (active["truncated"], active["heartbeatMs"]) == (False, 30_000)
        assert active["_meta"][_ID] is not None
        crossed(watch, 5.0, track=2, name="truck")
        [event] = await heard.wait("event")
        assert event["name"] == HAPPENED
        assert event["eventId"] == event["cursor"] != active["cursor"]
        assert event["_meta"][_ID] == active["_meta"][_ID]
        assert (
            event["timestamp"] == "2026-09-21T14:13:25.000Z"
        )  # when it happened, not when it was told
        assert event["data"]["stream"] == "door"
        lines = event["data"]["lines"].splitlines()
        assert "@5.0 > truck#2 line.gate out" in lines
        assert lines[-1].startswith("@5.0 S ")  # and what is in view now
        assert "car" not in event["data"]["lines"].replace("line.gate out", "")
        assert set(event) == {"eventId", "name", "timestamp", "data", "cursor", "_meta"}

    subscribed(desk, say)


def test_what_happens_soon_after_a_message_is_gathered_into_the_next(desk: Desk) -> None:
    watch = opened(desk)

    async def say(_client: Client, heard: Heard) -> None:
        crossed(watch, 1.0, track=1)
        await heard.wait("event")
        began = time.monotonic()
        for i in range(2, 6):
            crossed(watch, float(i), track=i)
            await anyio.sleep(0.05)
        _, second = await heard.wait("event", 2)
        assert time.monotonic() - began > 0.7  # one a second was asked for
        assert all(f"car#{i} line.gate" in second["data"]["lines"] for i in range(2, 6))
        await anyio.sleep(0.1)
        assert len(heard.of("event")) == 2

    subscribed(desk, say)


def test_a_filter_wakes_on_what_it_names_and_on_the_stream_itself(desk: Desk) -> None:
    watch = opened(desk)

    async def say(_client: Client, heard: Heard) -> None:
        crossed(watch, 1.0, name="car")
        await anyio.sleep(0.1)
        assert heard.of("event") == []
        crossed(watch, 2.0, track=2, name="truck")
        [event] = await heard.wait("event")
        assert "truck#2" in event["data"]["lines"] and "car#" not in event["data"]["lines"]
        await anyio.sleep(1.0)
        watch.feed.note(3.0, "the source ended")
        _, last = await heard.wait("event", 2)
        assert "@3.0 # the source ended" in last["data"]["lines"]

    subscribed(desk, say, arguments={"every": 1, "classes": ["truck"], "kinds": ["event"]})


def test_a_busy_message_stays_short_and_loses_no_count(desk: Desk) -> None:
    watch = opened(desk)

    async def say(_client: Client, heard: Heard) -> None:
        for i in range(400):
            crossed(watch, 1 + i / 10, track=i + 1)
        [event] = await heard.wait("event")
        assert len(event["data"]["lines"]) < 2_500
        assert "line.gate out car x" in event["data"]["lines"]

    subscribed(desk, say, arguments={"every": 1, "kinds": ["event"]})


def test_a_quiet_subscription_says_it_is_alive_and_reads_past_what_was_not_asked_for(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_events, "BEATS_S", (0.05, 60.0))
    watch = opened(desk)

    async def say(_client: Client, heard: Heard) -> None:
        assert (
            heard.of("active")[0]["heartbeatMs"] == 50
        )  # what it asked for was less than the least
        crossed(watch, 1.0, name="car")
        await anyio.sleep(0.1)
        beats = await heard.wait("heartbeat", 3)
        assert beats[-1]["cursor"] == at(watch)
        assert heard.of("event") == []

    subscribed(desk, say, arguments={"classes": ["truck"]}, heartbeatMs=1)


def test_two_subscriptions_are_told_apart_and_one_ended_is_told_no_more(desk: Desk) -> None:
    door, yard = opened(desk), opened(desk, "yard")

    async def say(client: Client, heard: Heard) -> None:
        async with anyio.create_task_group() as group:
            both = {}
            for name in ("door", "yard"):
                both[name] = await group.start(_subscribe, client, name)
            await heard.wait("active", 2)
            crossed(door, 1.0)
            crossed(yard, 1.0)
            told = {e["data"]["stream"]: e["_meta"][_ID] for e in await heard.wait("event", 2)}
            assert told["door"] != told["yard"]
            both["yard"].cancel()
            await anyio.sleep(1.1)
            crossed(yard, 2.0, track=2)
            crossed(door, 2.0, track=2)
            await heard.wait("event", 3)
            await anyio.sleep(0.1)
            assert [e["data"]["stream"] for e in heard.of("event")[2:]] == ["door"]
            group.cancel_scope.cancel()

    talk(desk, say)


async def _subscribe(client: Client, stream: str, *, task_status: Any) -> None:
    with anyio.CancelScope() as scope:
        task_status.started(scope)
        await ask(client, "stream", name=HAPPENED, arguments={"stream": stream, "every": 1})


# ------------------------------------------------------------------------------------------------- where it goes on from


def test_a_stream_started_over_is_the_same_subscription_and_one_stopped_ends_it(desk: Desk) -> None:
    first = opened(desk)

    async def say(client: Client, heard: Heard) -> None:
        ended: list[dict[str, Any]] = []

        async def subscribe() -> None:
            ended.append(await ask(client, "stream", name=HAPPENED, arguments={"every": 1}))

        async with anyio.create_task_group() as group:
            group.start_soon(subscribe)
            await heard.wait("active")
            crossed(first, 1.0)
            await heard.wait("event")
            crossed(first, 2.0, track=2)  # its last words, as its deployment's lines are moved
            again = opened(desk)
            crossed(again, 0.5, track=1, name="truck")
            await heard.wait("event", 3)
            assert "car#2 line.gate" in heard.of("event")[1]["data"]["lines"]
            assert "truck#1 line.gate" in heard.of("event")[2]["data"]["lines"]
            assert ended == []
            desk.drop("door")
            [gone] = await heard.wait("terminated")
            assert gone["error"] == {
                "code": -32023,
                "message": "door was stopped.",
                "data": {"kind": "stream"},
            }
        [last] = ended
        assert (last["resultType"], last["_meta"][_ID]) == ("complete", gone["_meta"][_ID])

    talk(desk, say)


def test_a_cursor_goes_on_where_it_left_off(desk: Desk) -> None:
    watch = opened(desk)
    crossed(watch, 1.0, track=1)
    had = at(watch)
    crossed(watch, 2.0, track=2)

    async def say(_client: Client, heard: Heard) -> None:
        assert heard.of("active")[0]["truncated"] is False
        [event] = await heard.wait("event")
        assert (
            "car#2 line.gate" in event["data"]["lines"]
            and "car#1 line" not in event["data"]["lines"]
        )

    subscribed(desk, say, cursor=had)


@pytest.mark.parametrize(
    ("cursor", "age", "told"),
    [
        (
            "0000abcd:3:door",
            None,
            ["car#1", "car#2"],
        ),  # of a stream before this one: from this one's beginning
        ("nothing of ours", None, ["car#1", "car#2"]),
        ("mine", 4000, ["car#2"]),  # no older than four seconds
    ],
)
def test_a_gap_is_said_and_not_hidden(
    desk: Desk, cursor: str, age: int | None, told: list[str]
) -> None:
    watch = opened(desk)
    watch._wall = time.time() - 9.0
    crossed(watch, 1.0, track=1)
    crossed(watch, 9.0, track=2)
    had = at(watch, 0) if cursor == "mine" else cursor

    async def say(_client: Client, heard: Heard) -> None:
        assert heard.of("active")[0]["truncated"] is True
        [event] = await heard.wait("event")
        found = [c for c in ("car#1", "car#2") if f"{c} line.gate" in event["data"]["lines"]]
        assert found == told

    subscribed(desk, say, cursor=had, **({} if age is None else {"maxAgeMs": age}))


@pytest.mark.parametrize("asked", ["line.gate", "Gate"])
def test_only_what_happens_at_a_line_wakes_who_asked_for_it(desk: Desk, asked: str) -> None:
    watch = opened(desk)

    async def say(_client: Client, heard: Heard) -> None:
        for i in range(5):
            watch.feed.tell(Happening(1 + i / 10, "entry", "zone.yard", "enter", "car", i))
        await anyio.sleep(0.1)
        assert heard.of("event") == []
        crossed(watch, 2.0, track=9)
        [event] = await heard.wait("event")
        assert event["data"]["lines"].splitlines()[0] == "@2.0 > car#9 line.gate out"
        assert "zone.yard" not in event["data"]["lines"]

    subscribed(desk, say, arguments={"every": 1, "places": [asked]})


def test_what_is_let_go_unread_between_two_messages_is_said(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_events, "GATHER_S", 0.2)
    watch = opened(desk)
    watch.feed._keep = 50  # a stream that writes more than is kept before the next message

    async def say(_client: Client, heard: Heard) -> None:
        for i in range(200):
            crossed(watch, 1 + i / 10, track=i + 1)
        [event] = await heard.wait("event")
        _, gap = heard.of("active")
        assert (gap["truncated"], gap["heartbeatMs"]) == (True, 30_000)
        assert gap["cursor"] == at(watch, watch.feed.cursor - 50)  # where its telling goes on from
        assert event["cursor"] == at(watch)
        assert [k for k, _ in heard.got] == ["active", "active", "event"]

    subscribed(desk, say)


def test_what_was_asked_for_and_let_go_while_a_message_waits_is_said(desk: Desk) -> None:
    watch = opened(desk)
    watch.feed._keep = 50

    async def say(_client: Client, heard: Heard) -> None:
        crossed(watch, 1.0, name="person")
        await heard.wait("event")
        crossed(watch, 1.2, track=2, name="person")  # held back a second; and by then it is gone
        for i in range(200):
            crossed(watch, 1.3 + i / 100, track=i + 3)
        _, gap = await heard.wait("active", 2)
        assert gap["truncated"] is True
        assert len(heard.of("event")) == 1

    subscribed(desk, say, arguments={"every": 1, "classes": ["person"]})


def test_old_is_old_by_the_clock_though_the_stream_has_stopped(desk: Desk) -> None:
    watch = opened(desk)
    # a crossing an hour ago, and nothing since: its camera is down
    watch._wall = time.time() - 3700
    crossed(watch, 1.0)

    async def say(client: Client, _heard: Heard) -> None:
        told = await ask(client, "poll", name=HAPPENED, cursor=at(watch, 0), maxAgeMs=300_000)
        assert (told["events"], told["truncated"]) == ([], True)

    talk(desk, say)


def test_a_cursor_knows_its_stream_when_another_is_opened(desk: Desk) -> None:
    door = opened(desk)
    crossed(door, 1.0)
    had = at(door)
    opened(desk, "yard")
    crossed(door, 2.0, track=2)

    async def say(client: Client, _heard: Heard) -> None:
        told = await ask(client, "poll", name=HAPPENED, cursor=had)
        assert (told["events"][0]["data"]["stream"], told["truncated"]) == ("door", False)
        door_again = opened(desk)  # its lines moved: the same stream, started over
        crossed(door_again, 1.0, track=3)
        told = await ask(client, "poll", name=HAPPENED, cursor=told["cursor"])
        assert (told["events"][0]["data"]["stream"], told["truncated"]) == ("door", True)

    talk(desk, say)


def test_a_client_may_ask_instead_each_time_from_where_it_was(desk: Desk) -> None:
    watch = opened(desk)
    crossed(watch, 1.0)

    async def say(client: Client, heard: Heard) -> None:
        async def poll(cursor: str | None) -> dict[str, Any]:
            return await ask(client, "poll", name=HAPPENED, arguments={"every": 5}, cursor=cursor)

        first = await poll(None)
        assert (first["events"], first["nextPollMs"], first["hasMore"]) == ([], 5000, False)
        crossed(watch, 2.0, track=2)
        second = await poll(first["cursor"])
        [event] = second["events"]
        assert "car#2 line.gate" in event["data"]["lines"] and "cursor" not in event
        assert (await poll(second["cursor"]))["events"] == []
        assert (await poll(first["cursor"]))["events"][0]["eventId"] == event["eventId"]
        assert heard.got == []

    talk(desk, say)
