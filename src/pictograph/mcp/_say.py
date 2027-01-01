"""How an answer is worded: money, time, counts. Short and plain; an agent pays for every word."""

from __future__ import annotations

import datetime as dt
from pathlib import PurePath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

MICRO = 1_000_000


def usd(micro: float) -> str:
    """``$0.36``; a part of a cent is said to be one."""
    value = micro / MICRO
    if 0 < value < 0.005:
        return "under $0.01"
    return f"${value:,.2f}"


def lasting(seconds: float) -> str:
    """``1.5 s``, ``45 s``, ``18 min``, ``2.5 h``."""
    if seconds < 9.95:
        return f"{seconds:.1f}".removesuffix(".0") + " s"
    if seconds < 90:
        return f"{round(seconds)} s"
    if seconds < 90 * 60:
        return f"{round(seconds / 60)} min"
    hours = f"{seconds / 3600:.1f}".removesuffix(".0")
    return f"{hours} h"


def count(n: int, thing: str, things: str | None = None) -> str:
    """``1 image``, ``1,200 images``."""
    return f"{n:,} {thing if n == 1 else things or thing + 's'}"


def listed(names: Iterable[str], most: int = 12) -> str:
    """Names in a row, the rest counted."""
    names = list(names)
    more = len(names) - most
    return ", ".join(names[:most]) + (f" and {more} more" if more > 0 else "")


def clock(at: float) -> str:
    """A Unix time as the clock on this device's wall."""
    return dt.datetime.fromtimestamp(at).strftime("%H:%M:%S")


def source_words(source: str) -> str:
    """A source as an answer names it: a file by its name, an address without the password in it."""
    scheme, there, rest = source.partition("://")
    if there:
        host, slash, path = rest.partition("/")
        return f"{scheme}://{host.rpartition('@')[2]}{slash}{path}"
    return PurePath(source).name or source


def score(value: object) -> str | None:
    """A model's score as models are talked of: ``.71``. One that is not perfect never reads 1.00."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    return f"{min(value, 0.99):.2f}".removeprefix("0") if value < 1 else f"{value:.2f}"


def letters(text: str) -> str:
    """A text as two readings of it compare: letters and digits alone."""
    return "".join(c for c in text.casefold() if c.isalnum())


def table(rows: Iterable[tuple[str, str]]) -> str:
    return "\n".join(f"  {name}: {words}" if words else f"  {name}" for name, words in rows)


__all__ = [
    "MICRO",
    "clock",
    "count",
    "lasting",
    "letters",
    "listed",
    "score",
    "source_words",
    "table",
    "usd",
]
