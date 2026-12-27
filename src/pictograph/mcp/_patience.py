"""How long one answer may be waited for. A plain call has its client's clock on it (many give it a minute); one that
runs as a task (``_tasks``) may last hours, and says meanwhile how far it is."""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

#: The most a plain call waits, in seconds.
WAIT_S = 50.0
#: The most a task waits.
LONGEST_S = 24 * 3600.0

#: Whether the call under way may last.
patient: ContextVar[bool] = ContextVar("patient", default=False)
#: Told how far the call under way is, when somebody is.
telling: ContextVar[Callable[[str], None] | None] = ContextVar("telling", default=None)


def say(words: str) -> None:
    """How far the call under way is."""
    tell = telling.get()
    if tell is not None:
        tell(words)


__all__ = ["LONGEST_S", "WAIT_S", "patient", "say", "telling"]
