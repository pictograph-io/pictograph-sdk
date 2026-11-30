"""How Pictograph local fails: the SDK's own exception classes, so the CLI maps each to its exit code (and the hub
to its HTTP status) the way every other failure is mapped.

- :class:`LocalNotFoundError` (404, exit 4): no local bundle, run or record by that name.
- :class:`LocalInputError` (400, exit 6): a name, a setting, a source or a query Pictograph local cannot take.
- :class:`LocalConflictError` (409, exit 5): the machine cannot do it now - its accelerator is not here, a name is taken.
- :class:`EngineNotFoundError` (exit 6): the engine is not installed (or ``PICTOGRAPH_LOCAL_ENGINE`` names nothing).
- :class:`EngineError` (exit 1): the engine failed - it could not start, or its run failed.
"""

from __future__ import annotations

from typing import Any

from pictograph.exceptions import (
    ConfigurationError,
    ConflictError,
    NotFoundError,
    PictographError,
    ValidationError,
)


class LocalNotFoundError(NotFoundError):
    """No local bundle, run or record by that name (404)."""

    def __init__(self, message: str, *, fix: str | None = None) -> None:
        super().__init__(message, status_code=404, code="not_found", fix=fix)


class LocalInputError(ValidationError):
    """Something Pictograph local cannot take: a name, a setting, a source, a query (400)."""

    def __init__(self, message: str, *, code: str = "invalid", fix: str | None = None) -> None:
        super().__init__(message, status_code=400, code=code, fix=fix)


class LocalConflictError(ConflictError):
    """What this machine cannot do now: its accelerator is not here, a name is taken (409)."""

    def __init__(self, message: str, *, code: str = "conflict", fix: str | None = None) -> None:
        super().__init__(message, status_code=409, code=code, fix=fix)


class EngineNotFoundError(ConfigurationError):
    """The engine is not installed: ``PICTOGRAPH_LOCAL_ENGINE`` names no program, and no companion package has one."""


class EngineError(PictographError):
    """The engine failed: it could not start, or the run it began failed. ``details`` holds what it said."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


__all__ = [
    "EngineError",
    "EngineNotFoundError",
    "LocalConflictError",
    "LocalInputError",
    "LocalNotFoundError",
]
