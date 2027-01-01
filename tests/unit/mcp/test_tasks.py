"""Long waits as MCP tasks (``_tasks``): what a client with tasks is answered, and when."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from mcp.client import Client
from mcp.client.extension import ClientExtension
from mcp.server.extension import Extension
from mcp.shared.exceptions import MCPError
from mcp_types import Implementation, Request
from pydantic import TypeAdapter

from pictograph.mcp import _patience, _server, _tasks
from pictograph.mcp._data import DataTools
from pictograph.mcp._history import Happening
from pictograph.mcp._patience import longest, patient, say
from pictograph.mcp._scenes import Place, Places
from pictograph.mcp._server import build
from pictograph.mcp._tasks import IDENTIFIER, Long, TaskParams, Tasks
from pictograph.mcp._watch import Watch
from tests.unit.mcp.live_engine import until

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from pictograph.mcp._desk import Desk

WITH_TASKS = {_tasks._CAPABILITIES: {"extensions": {IDENTIFIER: {}}}}


def _answer(words: str) -> Any:
    out = {"content": [{"type": "text", "text": words}]}
    return SimpleNamespace(model_dump=lambda **_kw: out)


def _run(
    tool: Callable[[], Awaitable[Any]],
    talk: Callable[[Tasks, Callable[..., Any]], Awaitable[Any]],
    soon_s: float = _tasks.SOON_S,
) -> Any:
    """``talk`` with the extension over one tool; its second argument calls that tool as a client does."""

    async def call(_name: str, _arguments: dict[str, Any]) -> Any:
        return await tool()

    async def main() -> Any:
        long = Long(5000, soon_s)
        tasks = Tasks(call, {"wait": lambda a: long if a.get("job") else None})

        async def ask(meta: Any = WITH_TASKS, name: str = "wait", **arguments: Any) -> Any:
            params = SimpleNamespace(name=name, arguments=arguments or {"job": "x"}, meta=meta)

            async def plain(_ctx: Any) -> Any:
                return "the plain way"

            return await tasks.intercept_tool_call(params, None, plain)

        async with tasks.extension_lifespan():
            return await talk(tasks, ask)

    return anyio.run(main)


async def _get(tasks: Tasks, task_id: str) -> Any:
    return await tasks._get(None, TaskParams(taskId=task_id))


async def _until(tasks: Tasks, task_id: str, status: str) -> Any:
    with anyio.fail_after(5):
        while True:
            found = await _get(tasks, task_id)
            if found["status"] == status:
                return found
            await anyio.sleep(0.01)


def test_what_ends_soon_is_answered_without_a_task() -> None:
    async def tool() -> Any:
        return _answer("done")

    async def talk(tasks: Tasks, ask: Any) -> None:
        with anyio.fail_after(
            _tasks.SOON_S / 2
        ):  # as soon as it is there, not when a task would begin
            answer = await ask()
        assert answer == {"resultType": "complete", "content": [{"type": "text", "text": "done"}]}
        assert tasks._tasks == {}

    _run(tool, talk)


def test_what_lasts_is_a_task_that_says_how_far_it_is_and_then_its_answer() -> None:
    go_on = anyio.Event()

    async def tool() -> Any:
        assert patient.get()  # it may last
        say("epoch 3 of 60")
        await go_on.wait()
        return _answer("trained")

    async def talk(tasks: Tasks, ask: Any) -> None:
        task = await ask()
        assert (task["resultType"], task["status"], task["pollIntervalMs"]) == (
            "task",
            "working",
            5000,
        )
        assert task["statusMessage"] == "epoch 3 of 60"
        assert "result" not in await _get(tasks, task["taskId"])
        go_on.set()
        done = await _until(tasks, task["taskId"], "completed")
        assert done["result"] == {
            "resultType": "complete",
            "content": [{"type": "text", "text": "trained"}],
        }
        assert done["statusMessage"] == "completed"
        # it can be asked for again
        assert (await _get(tasks, task["taskId"]))["result"] == done["result"]

    _run(tool, talk, soon_s=0.01)


def test_a_wait_that_fails_answers_with_its_error() -> None:
    async def tool() -> Any:
        await anyio.sleep(0.05)
        raise ValueError("no such job")

    async def talk(tasks: Tasks, ask: Any) -> None:
        task = await ask()
        done = await _until(tasks, task["taskId"], "completed")
        assert done["result"]["isError"] is True
        assert done["result"]["content"][0]["text"] == "no such job"

    _run(tool, talk, soon_s=0.01)


def test_a_task_can_be_ended() -> None:
    async def tool() -> Any:
        await anyio.sleep_forever()

    async def talk(tasks: Tasks, ask: Any) -> None:
        task = await ask()
        await tasks._cancel(None, TaskParams(taskId=task["taskId"]))
        assert "result" not in await _until(tasks, task["taskId"], "cancelled")
        with pytest.raises(MCPError, match="There is no task"):
            await _get(tasks, "wait-unknown")

    _run(tool, talk, soon_s=0.01)


@pytest.mark.parametrize(
    "asked",
    [
        {"meta": None},
        {"meta": {_tasks._CAPABILITIES: {"extensions": {}}}},
        {"name": "look"},
        {"seconds": 3},
    ],
)
def test_every_other_call_goes_the_plain_way(asked: dict[str, Any]) -> None:
    async def tool() -> Any:
        raise AssertionError("not as a task")

    async def talk(_tasks: Tasks, ask: Any) -> None:
        assert await ask(**asked) == "the plain way"

    _run(tool, talk, soon_s=0.01)


def test_an_answer_nobody_came_for_is_forgotten_in_time(monkeypatch: pytest.MonkeyPatch) -> None:
    async def tool() -> Any:
        await anyio.sleep(0.03)
        return _answer("late")

    async def talk(tasks: Tasks, ask: Any) -> None:
        first = (await ask())["taskId"]
        await _until(tasks, first, "completed")
        monkeypatch.setattr(_tasks, "KEPT_S", -1.0)  # Windows' clock moves in steps of 16 ms
        await ask()
        with pytest.raises(MCPError):
            await _get(tasks, first)

    _run(tool, talk, soon_s=0.01)


# ------------------------------------------------------------------------------------------------- through the library


class _HasTasks(ClientExtension):
    """A client that has tasks, as Claude Code does."""

    identifier = IDENTIFIER


async def _asked(client: Client, method: str, **params: Any) -> dict[str, Any]:
    request: Any = Request[dict[str, Any], str](method=method, params=params)
    return await client.session.send_request(request, TypeAdapter(dict[str, Any]))


@pytest.mark.parametrize("soon", [True, False])
@pytest.mark.parametrize(
    ("tool", "arguments", "failed", "words"),
    [
        ("stream", {"name": "door", "source": "gone.mp4"}, True, "There is no file at gone.mp4"),
        ("monitor", {"events": [{"event": "line_crossing"}]}, False, "car #1 crossed Gate, in."),
    ],
)
def test_a_long_calls_answer_reaches_the_client(
    desk: Desk,
    monkeypatch: pytest.MonkeyPatch,
    soon: bool,
    tool: str,
    arguments: dict[str, Any],
    failed: bool,
    words: str,
) -> None:
    # the library holds an answer to the protocol before it sends it: one that lacked a field was "Handler returned an
    # invalid result" to the agent, which never heard what was wrong
    if not soon:
        work = Tasks._work

        async def slowly(*args: Any) -> None:
            await anyio.sleep(0.2)
            await work(*args)

        monkeypatch.setattr(Tasks, "_work", slowly)
        monkeypatch.setattr(_server, "Long", lambda poll_ms, **_kw: Long(poll_ms, soon_s=0.01))
    watch = Watch("door", run="deployment", source="camera")
    watch.state = "running"
    watch.places = Places({"m0": Place("Gate", "line")})
    desk.keep(watch)

    def crosses() -> None:
        """Somebody, once the monitor listens."""
        until(lambda: watch.on_happening, "a monitor")
        watch.history.tell(Happening(1.0, "crossing", "Gate", way="in", name="car", track=1))
        watch._told_of()

    if tool == "monitor":
        threading.Thread(target=crosses, daemon=True).start()

    async def main() -> dict[str, Any]:
        async with Client(build(desk), extensions=[_HasTasks()]) as client:
            got = await _asked(client, "tools/call", name=tool, arguments=arguments)
            tasked = not soon and hasattr(
                Extension, "extension_lifespan"
            )  # (MCP 2.3 has none: Python 3.10's newest)
            assert got["resultType"] == ("task" if tasked else "complete")
            with anyio.fail_after(5):
                while tasked and "result" not in got:
                    got = await _asked(client, "tasks/get", taskId=got["taskId"])
            return got["result"] if tasked else got

    got = anyio.run(main)
    assert (got["resultType"], got.get("isError", False)) == ("complete", failed)
    assert words in got["content"][0]["text"]


@pytest.mark.parametrize(
    ("client", "told", "allowed"),
    [
        (
            "codex-mcp-client",
            None,
            50,
        ),  # Codex ends a call after a minute, unless its person says otherwise
        ("codex-mcp-client", 3600.0, 3600),
        ("antigravity-client", None, 170),
        ("antigravity-client", 3600.0, 3600),  # the plugin raises its limit, and says so
        ("claude-code", None, 1500),
        ("somebody-else", None, 50),
    ],
)
def test_a_plain_call_waits_as_long_as_its_client_lets_it(
    desk: Desk, monkeypatch: pytest.MonkeyPatch, client: str, told: float | None, allowed: int
) -> None:
    def overview(_self: Any) -> str:
        """How long this call may wait."""
        return f"{longest():g}"

    monkeypatch.setattr(DataTools, "overview", overview)

    async def main() -> str:
        _patience.told.set(told)
        info = Implementation(name=client, version="1")
        async with Client(build(desk), client_info=info) as one:
            return str((await one.call_tool("overview", {})).content[0].text)  # type: ignore[union-attr]

    assert anyio.run(main) == str(allowed)
