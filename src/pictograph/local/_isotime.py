"""ISO 8601 times as Pictograph local reads them, the same on every Python the SDK supports (B659).

Python 3.11's ``datetime.fromisoformat`` reads any ISO 8601 time; 3.10's (Ubuntu 22.04's default) takes a fraction of
exactly 3 or 6 digits and no ``Z``, so on 3.10 a record stamped ``...T16:00:00.25Z`` had no time of its own (it fell to
its arrival) and a cursor built on one was refused. :func:`fromisoformat` is the one reader every time in
``pictograph.local`` goes through: a trailing ``Z`` read as UTC, a ``,`` or ``.`` fraction of any length cut or padded to
the microseconds 3.11 keeps (more than six digits are cut, as 3.11 cuts them), then the standard library's own reader.
"""

from __future__ import annotations

import datetime as _dt
import re

#: A time of day's seconds and their fraction (``16:00:00.25``, ``16:00:00,123456789``): the first in the text, which is
#: the time's (an offset comes after it).
_FRACTION = re.compile(r"(\d{2}:\d{2}:\d{2})[.,](\d+)")
#: A fraction's mark with no digit after it (``16:00:00.Z``): no time to 3.11, though 3.10's reader takes it.
_NO_DIGITS = re.compile(r"\d{2}:\d{2}:\d{2}[.,](?!\d)")


def fromisoformat(text: str) -> _dt.datetime:
    """``text`` as a datetime, as Python 3.11's ``datetime.fromisoformat`` reads it, on any Python from 3.10;
    :class:`ValueError` when it is no ISO 8601 time. A trailing ``Z`` (or ``z``) is UTC."""
    s = text.strip()
    if _NO_DIGITS.search(s):
        raise ValueError(f"Invalid isoformat string: {text!r}")
    if s[-1:] in ("Z", "z"):
        s = s[:-1] + "+00:00"
    s = _FRACTION.sub(lambda m: f"{m.group(1)}.{m.group(2)[:6].ljust(6, '0')}", s, count=1)
    return _dt.datetime.fromisoformat(s)


__all__ = ["fromisoformat"]
