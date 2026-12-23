"""Long waits as MCP tasks (``_tasks``): what a client with tasks is answered, and when."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from mcp.shared.exceptions import MCPError

from pictograph.mcp import _tasks
from pictograph.mcp._patience import patient, say
from pictograph.mcp._tasks import IDENTIFIER, Long, TaskParams, Tasks

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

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
            assert await ask() == {"content": [{"type": "text", "text": "done"}]}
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
        assert done["result"] == {"content": [{"type": "text", "text": "trained"}]}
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
