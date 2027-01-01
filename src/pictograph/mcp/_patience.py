"""How long one answer may be waited for. A plain call has its client's clock on it: Codex ends one after a minute,
Antigravity CLI after three. One that runs as a task (``_tasks``; Claude Code has them) may last hours, and says meanwhile how far it
is."""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

#: The most a plain call waits, in seconds.
WAIT_S = 50.0
#: The most a task waits.
LONGEST_S = 24 * 3600.0

#: How long a client that lets a call last longer waits for one, by the name it gives itself: a little under its own
#: limit. Claude Code ends one that has been silent for 30 minutes (without tasks), Antigravity CLI any after 3, unless its
#: settings say longer, as our plugin's do (then ``--wait`` says so here).
ALLOWED_S = {"antigravity-client": 170.0, "claude-code": 1_500.0}
#: What the person who started this server said its agent allows (``pictograph mcp --wait``); None: nothing.
told: ContextVar[float | None] = ContextVar("told", default=None)
#: The client the call under way is from, by its name.
client: ContextVar[str | None] = ContextVar("client", default=None)
#: Whether the call under way may last.
patient: ContextVar[bool] = ContextVar("patient", default=False)
#: Told how far the call under way is, when somebody is.
telling: ContextVar[Callable[[str], None] | None] = ContextVar("telling", default=None)


def longest() -> float:
    """The most the call under way may wait, in seconds."""
    if patient.get():
        return LONGEST_S
    said = told.get()
    return said if said is not None else ALLOWED_S.get(client.get() or "", WAIT_S)


def say(words: str) -> None:
    """How far the call under way is."""
    tell = telling.get()
    if tell is not None:
        tell(words)


__all__ = [
    "ALLOWED_S",
    "LONGEST_S",
    "WAIT_S",
    "client",
    "longest",
    "patient",
    "say",
    "telling",
    "told",
]
