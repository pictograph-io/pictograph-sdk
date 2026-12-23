"""Waits that last, for a client that has MCP's tasks (the ``io.modelcontextprotocol/tasks`` extension; Claude Code
does): the call is answered at once with a task, the agent goes on or ends its turn, and it is woken with the answer
when the job ends or something happens on the stream. A client without tasks is served the plain way: a wait of up to
some 50 seconds, which it repeats.
"""

from __future__ import annotations

import datetime as dt
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import anyio
from mcp.server.extension import Extension, MethodBinding
from mcp_types import RequestParams
from pydantic import Field

from pictograph.mcp._patience import patient, telling

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

    from anyio.abc import TaskGroup

IDENTIFIER = "io.modelcontextprotocol/tasks"
#: Where a request names what its client can do.
_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
#: An answer that comes this soon needs no task.
SOON_S = 2.0
#: A task's answer is kept this long.
KEPT_S = 2 * 3600.0
UNKNOWN_TASK = -32602
#: What an answer must say of itself: the library sends none without it ("Handler returned an invalid result").
_COMPLETE = {"resultType": "complete"}


class TaskParams(RequestParams):
    """``tasks/get`` and ``tasks/cancel``: which task."""

    task_id: str = Field(alias="taskId")


@dataclass(frozen=True)
class Long:
    """A call that may last: how often a client asks after it, and how soon an answer still needs no task."""

    poll_ms: int
    soon_s: float = SOON_S


@dataclass
class _Task:
    id: str
    poll_ms: int
    created: str
    doing: str
    status: str = "working"
    result: dict[str, Any] | None = None
    error: str | None = None
    updated: str = ""
    ended: float | None = None
    done: anyio.Event = field(default_factory=anyio.Event)
    scope: anyio.CancelScope = field(default_factory=anyio.CancelScope)

    def wire(self) -> dict[str, Any]:
        return {
            "taskId": self.id,
            "status": self.status,
            "statusMessage": self.doing,
            "createdAt": self.created,
            "lastUpdatedAt": self.updated or self.created,
            "ttlMs": round(KEPT_S * 1000),
            "pollIntervalMs": self.poll_ms,
        }


class Tasks(Extension):
    """``call``: runs a tool by its name; ``long``: which calls may last."""

    identifier = IDENTIFIER

    def __init__(
        self,
        call: Callable[[str, dict[str, Any]], Awaitable[Any]],
        long: Mapping[str, Callable[[Mapping[str, Any]], Long | None]],
    ) -> None:
        self._call = call
        self._long = long
        self._tasks: dict[str, _Task] = {}
        self._group: TaskGroup | None = None

    def methods(self) -> list[MethodBinding]:
        return [
            MethodBinding("tasks/get", TaskParams, self._get),
            MethodBinding("tasks/cancel", TaskParams, self._cancel),
        ]

    @asynccontextmanager
    async def extension_lifespan(self) -> AsyncIterator[None]:
        async with anyio.create_task_group() as group:
            self._group = group
            try:
                yield
            finally:
                self._group = None
                group.cancel_scope.cancel()

    async def intercept_tool_call(self, params: Any, ctx: Any, call_next: Any) -> Any:
        rule = self._long.get(params.name)
        long = rule(params.arguments or {}) if rule is not None else None
        if long is None or self._group is None or not _has_tasks(params.meta):
            return await call_next(ctx)
        task = self._begin(params.name, dict(params.arguments or {}), long.poll_ms)
        with anyio.move_on_after(long.soon_s):
            await task.done.wait()
        if task.result is not None:
            self._tasks.pop(task.id, None)
            return task.result
        return {"resultType": "task", **task.wire()}

    def _begin(self, name: str, arguments: dict[str, Any], poll_ms: int) -> _Task:
        now = time.monotonic()
        for old in [t for t in self._tasks.values() if t.ended and now - t.ended > KEPT_S]:
            del self._tasks[old.id]
        task = _Task(f"{name}-{secrets.token_hex(8)}", poll_ms, _now(), "waiting")
        self._tasks[task.id] = task
        assert self._group is not None  # noqa: S101 - asked before this
        self._group.start_soon(self._work, task, name, arguments)
        return task

    async def _work(self, task: _Task, name: str, arguments: dict[str, Any]) -> None:
        def tell(words: str) -> None:
            if words != task.doing:
                task.doing, task.updated = words, _now()

        patient.set(True)
        telling.set(tell)
        with task.scope:
            try:
                answer = await self._call(name, arguments)
                task.result = _COMPLETE | answer.model_dump(
                    by_alias=True, mode="json", exclude_none=True
                )
            except Exception as e:
                said = [{"type": "text", "text": str(e)}]
                task.result = {**_COMPLETE, "content": said, "isError": True}
            task.status = "completed"
        if task.scope.cancelled_caught:
            task.status = "cancelled"
        task.doing = task.status
        task.updated, task.ended = _now(), time.monotonic()
        task.done.set()

    async def _get(self, _ctx: Any, p: TaskParams) -> dict[str, Any]:
        task = self._find(p.task_id)
        out = {"resultType": "complete", **task.wire()}
        if task.result is not None:
            out["result"] = task.result
        return out

    async def _cancel(self, _ctx: Any, p: TaskParams) -> dict[str, Any]:
        self._find(p.task_id).scope.cancel()
        return {"resultType": "complete"}

    def _find(self, task_id: str) -> _Task:
        from mcp.shared.exceptions import MCPError

        task = self._tasks.get(task_id)
        if task is None:
            raise MCPError(code=UNKNOWN_TASK, message=f"There is no task {task_id}.")
        return task


def _has_tasks(meta: Any) -> bool:
    capabilities = meta.get(_CAPABILITIES) if isinstance(meta, dict) else None
    extensions = capabilities.get("extensions") if isinstance(capabilities, dict) else None
    return isinstance(extensions, dict) and IDENTIFIER in extensions


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


__all__ = ["IDENTIFIER", "Long", "TaskParams", "Tasks"]
