"""A stream's news sent to the agent as it happens (the ``io.modelcontextprotocol/events`` extension, SEP-3415; Claude
Code has it in beta): the agent subscribes once and ends its turn, and each message wakes it with the feed's own lines.
A client without events asks with the ``events`` tool.

A message is a digest, never one line: what happens within ``every`` seconds of the last is gathered into the next, so
a busy street wakes an agent every ten seconds and not at every car. A subscription is to a stream's name, and goes on
when that stream is started over.
"""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import anyio
from mcp.server.extension import Extension, MethodBinding
from mcp.shared.exceptions import MCPError
from mcp_types import Notification, RequestParams
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pictograph.mcp._desk import ToldError
from pictograph.mcp._feed import Asked
from pictograph.mcp._live import GATHER_S, Kind

if TYPE_CHECKING:
    from pictograph.mcp._desk import Desk
    from pictograph.mcp._watch import Watch

IDENTIFIER = "io.modelcontextprotocol/events"
HAPPENED = "stream.happened"
#: What ties a message to its subscription: the id of the request that opened it.
_SUBSCRIPTION = "io.modelcontextprotocol/subscriptionId"
#: The most one message says, in tokens.
SAID = 300
#: A subscription with nothing to say shows it is alive this often: the extension's default, and what one may ask for.
BEAT_S = 30.0
BEATS_S = (5.0, 60.0)
#: A stream started over (its lines moved, a deployment's new version) is away for a moment; one stopped is gone.
GONE_S = 30.0
TICK_S = 0.1
INVALID, NOT_FOUND = -32602, -32023


class Which(BaseModel):
    """What a subscription is to."""

    model_config = ConfigDict(extra="forbid")

    stream: str = Field(
        "", description="A stream, by its deployment's name. Default: the only one open."
    )
    classes: list[str] = Field(default=[], description="Only these classes. Default: all.")
    kinds: list[Kind] = Field(
        default=[],
        description="Only these kinds of line: ['event'] for a line crossed or a zone entered or left. Default: all "
        "but moved.",
    )
    places: list[str] = Field(
        default=[],
        description="Only what happens at these lines and zones: ['line.gate']. Default: everywhere.",
    )
    every: float = Field(
        10,
        ge=1,
        le=3600,
        description="At most one message in this many seconds; what happens meanwhile is in the next.",
    )

    @property
    def asked(self) -> Asked:
        return Asked(classes=self.classes, kinds=self.kinds, places=self.places)


class ListParams(RequestParams):
    """``events/list``: one page holds them all."""

    cursor: str | None = None


class SubscriptionParams(RequestParams):
    """``events/stream`` and ``events/poll``."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    cursor: str | None = None
    max_age_ms: int | None = Field(default=None, alias="maxAgeMs", ge=0)
    heartbeat_ms: int | None = Field(default=None, alias="heartbeatMs", gt=0)


class _Message(Notification[dict[str, Any], str]):
    """One ``notifications/events/*``."""


@dataclass
class _Place:
    """Where a subscription has read to: a stream, and how far into its feed."""

    watch: Watch
    seq: int
    #: Where it goes on from, when what came before that will not be told: until the client has heard so.
    gap: int | None = None

    @property
    def cursor(self) -> str:
        return self.at(self.seq)

    def at(self, seq: int) -> str:
        # (nothing is kept here between two polls: a cursor says which stream it is of, whatever is opened since)
        return f"{self.watch.mark}:{seq}:{self.watch.name}"

    def skip(self, lines: int) -> None:
        if lines > 0:
            self.seq += lines
            self.gap = self.seq


class Events(Extension):
    """Over a desk's streams."""

    identifier = IDENTIFIER

    def __init__(self, desk: Desk) -> None:
        self._desk = desk

    def methods(self) -> list[MethodBinding]:
        return [
            MethodBinding("events/list", ListParams, self._list),
            MethodBinding("events/poll", SubscriptionParams, self._poll),
            MethodBinding("events/stream", SubscriptionParams, self._stream),
        ]

    async def _list(self, _ctx: Any, _p: ListParams) -> dict[str, Any]:
        lines = "What happened, a short line each, then what is in view now, as the events tool writes them."
        return {
            "resultType": "complete",
            "events": [
                {
                    "name": HAPPENED,
                    "title": "Something happened on a stream",
                    "description": "Live video: an object appears or leaves, crosses a line, enters or leaves a zone, "
                    "or the stream itself drops or ends. The stream must be open: stream(name, source) opens one.",
                    "delivery": ["push", "poll"],
                    "inputSchema": _schema(Which),
                    "payloadSchema": {
                        "type": "object",
                        "properties": {
                            "stream": {"type": "string", "description": "Which stream."},
                            "lines": {"type": "string", "description": lines},
                        },
                        "required": ["stream", "lines"],
                    },
                }
            ],
        }

    async def _poll(self, _ctx: Any, p: SubscriptionParams) -> dict[str, Any]:
        which, place = self._open(p)
        told = self._tell(which, place)
        return {
            "resultType": "complete",
            "events": [] if told is None else [told],
            "cursor": place.cursor,
            "truncated": place.gap is not None,
            "hasMore": False,
            "nextPollMs": round(which.every * 1000),
        }

    async def _stream(self, ctx: Any, p: SubscriptionParams) -> dict[str, Any]:
        """Until the client cancels it, or its stream is stopped."""
        which, place = self._open(p)
        name, least, most = place.watch.name, *BEATS_S
        beat = min(max((p.heartbeat_ms or BEAT_S * 1000) / 1000, least), most)
        mine = {_SUBSCRIPTION: ctx.request_id}

        async def send(kind: str, **params: Any) -> None:
            message = _Message(
                method=f"notifications/events/{kind}", params={**params, "_meta": mine}
            )
            await ctx.session.send_notification(message, related_request_id=ctx.request_id)

        async def active() -> None:
            """Where telling begins; said again where something went by untold."""
            gap, place.gap = place.gap, None
            at = place.cursor if gap is None else place.at(gap)
            await send(
                "active", cursor=at, truncated=gap is not None, heartbeatMs=round(beat * 1000)
            )

        await active()
        spoke = here = anyio.current_time()
        free = 0.0  # when the next message may go
        while True:
            now, current = anyio.current_time(), self._desk.watches.get(name)
            if current is not None:
                here = now
            elif now - here > GONE_S:
                error = {
                    "code": NOT_FOUND,
                    "message": f"{name} was stopped.",
                    "data": {"kind": "stream"},
                }
                await send("terminated", error=error)
                return {"resultType": "complete", "_meta": mine}
            over = current is not place.watch  # its last lines wait for nothing more
            told = None
            if (over or now >= free) and self._news(which, place):
                if not over:
                    await anyio.sleep(GATHER_S)
                told = self._tell(which, place)
            if place.gap is not None:
                await active()
            if told is not None:
                await send("event", **told, cursor=place.cursor)
                spoke = anyio.current_time()
                free = spoke + which.every
            elif over and current is not None:
                place = _Place(current, 0)
            elif now - spoke >= beat:
                await send("heartbeat", cursor=place.cursor)
                spoke = now
            await anyio.sleep(TICK_S)

    def _open(self, p: SubscriptionParams) -> tuple[Which, _Place]:
        """What was asked for, and where its news begins: now, or where a cursor of ours left off."""
        if p.name != HAPPENED:
            said = f"There is no event {p.name!r}. There is {HAPPENED}."
            raise MCPError(code=NOT_FOUND, message=said, data={"kind": "event"})
        mark, seq, name = [*(p.cursor or "").split(":", 2), "", ""][:3]
        try:
            which = Which.model_validate(p.arguments)
            watch = self._desk.watch(which.stream or name or None)
            which.places = self._desk.places(watch, which.places)
        except (ValidationError, ToldError) as e:
            raise MCPError(code=INVALID, message=_why(e)) from e
        if p.cursor is None:
            return which, _Place(watch, watch.feed.cursor)
        if mark != watch.mark or not seq.isdecimal():
            place = _Place(watch, 0, gap=0)  # a stream started over since: from its beginning
        else:
            place = _Place(watch, min(int(seq), watch.feed.cursor))
        place.skip(watch.feed.lost(place.seq))
        if p.max_age_ms is not None:
            floor = time.time() - p.max_age_ms / 1000  # the clock's: its feed may have stopped
            old = [x.seq for x in watch.feed.lines_after(place.seq) if watch.wall(x.t) < floor]
            place.skip(max(old, default=0) - place.seq)
        return which, place

    @staticmethod
    def _news(which: Which, place: _Place) -> bool:
        """Whether there is something to tell. What was not asked for is read past, so a cursor never falls behind."""
        feed = place.watch.feed
        upto = feed.cursor
        if feed.first_after(place.seq, **which.asked) is not None:
            return True
        # (let go while a message was held back: it may have been asked for)
        place.skip(feed.lost(place.seq))
        place.seq = max(place.seq, upto)
        return False

    @staticmethod
    def _tell(which: Which, place: _Place) -> dict[str, Any] | None:
        """What happened past a place, as one occurrence; the place moves past it."""
        watch = place.watch
        first = watch.feed.first_after(place.seq, **which.asked)
        if first is None:
            Events._news(which, place)
            return None
        digest = watch.feed.read(place.seq, max_tokens=SAID, **which.asked)
        place.skip(digest.missed)
        place.seq = digest.cursor
        at = dt.datetime.fromtimestamp(watch.wall(first.t), dt.timezone.utc)
        return {
            "eventId": place.cursor,
            "name": HAPPENED,
            "timestamp": at.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "data": {"stream": watch.name, "lines": digest.text},
        }


def _schema(model: type[BaseModel]) -> dict[str, Any]:
    """A model's JSON Schema without the titles pydantic makes of its names."""
    schema = model.model_json_schema()
    for prop in schema["properties"].values():
        prop.pop("title", None)
    return {k: v for k, v in schema.items() if k not in ("title", "description")}


def _why(e: ValidationError | ToldError) -> str:
    if isinstance(e, ToldError):
        return str(e)
    first = e.errors(include_url=False, include_input=False)[0]
    return f"{'.'.join(str(x) for x in first['loc'])}: {first['msg']}"


__all__ = ["HAPPENED", "IDENTIFIER", "Events", "ListParams", "SubscriptionParams", "Which"]
