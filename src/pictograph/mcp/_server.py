"""``pictograph mcp``: eyes for agents. An MCP server on the user's own device, over stdio.

The tools are methods of ``_data``, ``_models`` and ``_live``. Here each becomes an MCP tool: its answer words and
pictures, its errors words an agent can act on, and a paid step priced before it starts, then started inside the
budget or with the person's yes.
"""

from __future__ import annotations

import inspect
import json
import sys
import traceback
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any

import anyio
from mcp.server import MCPServer
from mcp.server.elicitation import AcceptedElicitation, DeclinedElicitation, ElicitationResult
from mcp.server.mcpserver import Context, Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resolve import Elicit, Resolve
from mcp_types import Tool, ToolAnnotations
from PIL.Image import Image as PILImage
from pydantic import Field

from pictograph._version import __version__
from pictograph.exceptions import PictographError
from pictograph.mcp import _draw
from pictograph.mcp._data import DataTools
from pictograph.mcp._desk import Desk, GoingError, ToldError, words_of
from pictograph.mcp._events import Events
from pictograph.mcp._live import LiveTools
from pictograph.mcp._models import ModelTools
from pictograph.mcp._money import Approval, Plan
from pictograph.mcp._say import listed
from pictograph.mcp._tasks import Long, Tasks

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

INSTRUCTIONS = """\
Pictograph gives you eyes: you can watch live video on this device, look at any moment of it, and make models that \
see what matters here. Everything is named by its name; overview() lists the names.

Watching: stream(name, source) runs a model on a camera, a video file or an rtsp:// stream, on this device, free. \
events() then says what happened since you last asked, one line each, and what is in view now:
@12.0 S car:3[C4,E5,F5] person:1[B2] zone.door:0   in view at 12.0 s (seen within the last second), each class with its cells
@12.4 + person#41 B3 .9   it appeared, .9 sure
@13.1 > person#41 zone.door enter   a line or zone the deployment watches: enter, stayed 5s, exit; in or out
@16.0 ! flicker car#17 car|truck x4/2s   one object taken for two: the model is unsure
@18.2 - person#41 B3->F4 dwell=5.1s   it left
@20.0 # the source ended   the stream itself
@0.0-60.0 = car +31 -28 max9 | > line.gate out car x14   a busy minute, counted
The picture is 8 by 8 cells, A1 the top left, H8 the bottom right. An object keeps its number while it is in view.

Look before you conclude: look(at=12.4) shows that moment, look(track=41) one object up close. A model is wrong \
sometimes; you can see it.

To wait for something, use events(wait=300, kinds=["event"]) instead of asking again and again; for one line or zone, \
places=["line.gate"]. If you can subscribe to this server's events, subscribe to stream.happened instead and end your \
turn: it wakes you. To be told who crosses a line or enters an area, deploy with lines or zones, placed by what \
look(grid=true) shows.

Making a model: label drafts a dataset's labels, dataset_look shows them, fix and review correct them, train makes \
the model, evaluate shows what it gets wrong, deploy puts it to work, capture collects what it is unsure of for the \
next one. Labels are drafts until someone has looked at them.

Long steps answer with a name such as train-1a2b3c4d; wait(name) answers when it is done. Steps that cost money say \
the price first: dry_run=true only asks it. They start inside the budget the person set, or with their yes."""

#: What each tool does to the world, for a client that shows it: reads; writes; writes what cannot be taken back.
READS = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
REMOVES = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)
#: Kept in front of an agent that finds its tools by searching.
_ALWAYS = frozenset({"overview", "stream", "events", "look"})


@dataclass(frozen=True)
class _Priced:
    """What came of asking a paid step's price, when no question is put to the person."""

    answer: Any = None  # it needed no payment, and is done
    words: str | None = None  # not started, and why; or only its price
    error: str | None = None


class _Server(MCPServer):
    """A tool takes the arguments it has and no other. The library drops one it does not know, and the agent then
    believes its filter was applied, or a paid step does more than was asked."""

    _takes: dict[str, list[str]] | None = None

    async def list_tools(self) -> list[Tool]:
        return [
            t.model_copy(update={"input_schema": {**t.input_schema, "additionalProperties": False}})
            for t in await super().list_tools()
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        if self._takes is None:
            tools = await super().list_tools()
            self._takes = {t.name: list(t.input_schema.get("properties", {})) for t in tools}
        takes = self._takes.get(name)
        if takes is not None and (other := [a for a in arguments if a not in takes]):
            raise ToolError(
                f"{name} has no {listed(other)}. It takes: {', '.join(takes) or 'nothing'}."
            )
        return await super().call_tool(name, arguments, context)


def build(desk: Desk) -> MCPServer:
    """The server over a desk. One that only reads has only the tools that do, and the streams."""
    models = ModelTools(desk)
    data, live = DataTools(desk), LiveTools(desk, models)
    models.watch_again = live.again
    server: MCPServer

    async def call(name: str, arguments: dict[str, Any]) -> Any:
        return await server.call_tool(name, arguments)

    tasks = Tasks(
        call,
        {
            "wait": lambda _a: Long(poll_ms=5_000),
            "events": lambda a: Long(poll_ms=1_000) if float(a.get("wait") or 0) > 5 else None,
            # A model new to this device is built for it first: a minute or two, once. A cloud one asks the person.
            "deploy": lambda a: Long(1_000, soon_s=20) if a.get("where") != "cloud" else None,
            "stream": lambda _a: Long(1_000, soon_s=20),
        },
    )
    server = _Server(
        name="pictograph",
        title="Pictograph",
        description="Eyes for agents: live vision on your own device, and the models behind it.",
        instructions=INSTRUCTIONS,
        website_url="https://pictograph.io",
        version=__version__,
        extensions=[tasks, Events(desk)],
        log_level="WARNING",
    )
    tools: list[tuple[Callable[..., Any], ToolAnnotations]] = [
        (data.overview, READS),
        (live.stream, WRITES),
        (live.events, READS),
        (live.look, READS),
        (live.capture, WRITES),
        (live.stop, REMOVES),
        (data.explore, READS),
        (data.dataset_overview, READS),
        (data.dataset_look, READS),
        (data.dataset_create, WRITES),
        (data.dataset_import, WRITES),
        (data.upload, WRITES),
        (data.label, WRITES),
        (data.review, WRITES),
        (data.fix, REMOVES),
        (models.train, WRITES),
        (models.evaluate, WRITES),
        (models.deploy, WRITES),
        (models.wait, READS),
        (models.jobs, READS),
        (models.budget, READS),
    ]
    paid = {"label", "train", "evaluate", "deploy"}
    for method, hints in tools:
        name = method.__name__
        if desk.read_only and hints is not READS and name not in ("stream", "stop"):
            continue
        server.add_tool(
            _paid(desk, name, method) if name in paid else _plain(name, method),
            name=name,
            title=name.replace("_", " ").capitalize(),
            description=inspect.cleandoc(method.__doc__ or ""),
            annotations=hints,
            meta={"anthropic/alwaysLoad": True} if name in _ALWAYS else None,
            structured_output=False,
        )
    _prompts(server)
    return server


def _prompts(server: MCPServer) -> None:
    @server.prompt(name="watch", title="Watch a camera", description="Watch live video and report.")
    def watch(what: str = "anything unusual", source: str = "camera") -> str:
        return (
            f"Watch {source} with Pictograph and tell me about {what}. Pick a model that can see it (overview, then "
            "explore), start the stream, look at the first picture to check the view, then wait for events. Before "
            "you report something, look at the moment it happened."
        )

    @server.prompt(
        name="teach", title="Teach a model", description="From images to a running model."
    )
    def teach(what: str, images: str = "") -> str:
        where = (
            f"the images in {images}" if images else "images you ask me for, or a public dataset"
        )
        return (
            f"Make a Pictograph model that finds {what}, from {where}. Draft labels on a few images first and look at "
            "them; when they are right, label the rest, look again, fix what is wrong. Then train it, show me what it "
            "gets wrong and run it."
        )

    @server.prompt(
        name="improve", title="Improve a model", description="Collect its mistakes, retrain."
    )
    def improve(model: str, dataset: str, source: str = "") -> str:
        return (
            f"Improve the Pictograph model {model}. Watch {source or 'what it already watches'} with it, collect what "
            f"it is unsure of into {dataset} with capture, look at the drafts, fix them, send me the ones you cannot "
            "judge, then train again and compare the two with evaluate on the same images."
        )


# ------------------------------------------------------------------------------------------------------ as MCP tools


def _signature(method: Callable[..., Any]) -> tuple[list[inspect.Parameter], dict[str, Any]]:
    """A method's parameters with their annotations as types: what a client is told, and what is checked. Never through
    ``typing.get_type_hints``: on Python 3.10 it wraps one that defaults to None in a second Optional."""
    params = [
        p.replace(kind=inspect.Parameter.KEYWORD_ONLY)
        for p in inspect.signature(method, eval_str=True).parameters.values()
    ]
    return params, {p.name: p.annotation for p in params}


def _dress(
    call: Callable[..., Any], name: str, params: list[inspect.Parameter], hints: Mapping[str, Any]
) -> Callable[..., Any]:
    call.__name__ = call.__qualname__ = name
    call.__signature__ = inspect.Signature(params)  # type: ignore[attr-defined]
    call.__annotations__ = dict(hints)
    return call


def _plain(name: str, method: Callable[..., Any]) -> Callable[..., Any]:
    """A tool that costs nothing."""
    params, hints = _signature(method)
    if inspect.iscoroutinefunction(method):

        async def later(**kw: Any) -> Any:
            try:
                return _content(await method(**kw))
            except GoingError as e:
                return str(e)
            except Exception as e:
                raise _error(name, e) from e

        return _dress(later, name, params, hints)

    def now(**kw: Any) -> Any:
        try:
            return _content(method(**kw))
        except GoingError as e:
            return str(e)
        except Exception as e:
            raise _error(name, e) from e

    return _dress(now, name, params, hints)


def _paid(desk: Desk, name: str, method: Callable[..., Any]) -> Callable[..., Any]:
    """A tool that may cost: priced first; started inside the budget, or once the person has said yes. One that turns
    out to cost nothing just answers."""
    own, hints = _signature(method)
    dry = inspect.Parameter(
        "dry_run",
        inspect.Parameter.KEYWORD_ONLY,
        default=False,
        annotation=Annotated[bool, Field(description="Only say what it costs.")],
    )
    params = [*own, dry]

    def key(kw: Mapping[str, Any]) -> str:
        return f"{name}:{json.dumps(kw, sort_keys=True, default=lambda v: v.model_dump())}"

    def price(ctx: Context[Any, Any], **kw: Any) -> Any:
        only = kw.pop("dry_run")
        try:
            plan = desk.purse.plan(key(kw), lambda: method(**kw))
            if not isinstance(plan, Plan):
                return _Priced(answer=plan)
            if desk.purse.budget is not None:
                desk.settle()
            verdict = desk.purse.judge(desk.org.id, plan, can_ask=_can_ask(ctx))
        except GoingError as e:
            return _Priced(words=str(e))
        except Exception as e:
            return _Priced(error=str(_error(name, e)))
        if only:
            blocked = f" It cannot start: {plan.blocked}" if plan.blocked else ""
            return _Priced(
                words=f"{plan.what}. It costs {plan.price}.{blocked} Nothing was started."
            )
        if verdict.go:
            return _Priced()
        if verdict.ask is not None:
            return Elicit(verdict.ask, Approval)
        return _Priced(words=verdict.words)

    _dress(
        price,
        f"{name}_price",
        [inspect.Parameter("ctx", inspect.Parameter.KEYWORD_ONLY, annotation=Context), *params],
        {"ctx": Context, **hints, "dry_run": dry.annotation, "return": Elicit[Approval] | _Priced},
    )
    asked = Annotated[ElicitationResult[Approval], Resolve(price)]

    def call(approval: Any, **kw: Any) -> Any:
        kw.pop("dry_run")
        if not isinstance(approval, AcceptedElicitation):
            desk.purse.forget(key(kw))
            said = "said no" if isinstance(approval, DeclinedElicitation) else "did not answer"
            return (
                f"Not started: the person {said}. A budget lets paid steps start without asking: "
                "pictograph mcp --budget 5."
            )
        given = approval.data
        if isinstance(given, _Priced):
            if given.error is not None:
                raise ToolError(given.error)
            if given.answer is not None:
                return _content(given.answer)
            if given.words is not None:
                return given.words
        try:
            plan = desk.purse.plan(key(kw), lambda: method(**kw))
            if not isinstance(plan, Plan):
                return _content(plan)
            return desk.purse.start(desk.org.id, key(kw), plan)
        except GoingError as e:
            return str(e)
        except Exception as e:
            raise _error(name, e) from e

    last = inspect.Parameter("approval", inspect.Parameter.KEYWORD_ONLY, annotation=asked)
    return _dress(
        call, name, [*params, last], {**hints, "dry_run": dry.annotation, "approval": asked}
    )


def _can_ask(ctx: Context[Any, Any]) -> bool:
    """Whether this client can put a question to its person."""
    if ctx.protocol_version is None:
        return False
    capabilities = ctx.client_capabilities
    asks = capabilities.elicitation if capabilities is not None else None
    return asks is not None and (asks.form is not None or asks.url is None)


def _content(answer: Any) -> Any:
    """A tool's answer as MCP content: words as text, pictures as JPEG."""
    if isinstance(answer, str):
        return answer
    return [
        Image(data=_draw.as_jpeg(part), format="jpeg") if isinstance(part, PILImage) else part
        for part in answer
    ]


def _error(name: str, e: Exception) -> ToolError:
    """An error in words an agent can act on; a fault of ours is said to be one, and written out whole for its log."""
    if isinstance(e, ToolError):
        return e
    if isinstance(e, ToldError):
        return ToolError(str(e))
    if isinstance(e, PictographError):
        return ToolError(words_of(e))
    if isinstance(e, ValueError | OSError):
        return ToolError(str(e))
    traceback.print_exception(e, file=sys.stderr)
    return ToolError(f"{name} failed inside Pictograph ({type(e).__name__}: {e}).")


def run(desk: Desk) -> None:
    """Serve over stdio until the client hangs up; every engine ends with it."""
    server = build(desk)
    try:
        anyio.run(server.run_stdio_async)
    finally:
        desk.close()


__all__ = ["INSTRUCTIONS", "build", "run"]
