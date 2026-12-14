"""B659: every time ``pictograph.local`` reads is read as Python 3.11 reads it, on 3.10 too (Ubuntu 22.04's default).

Python 3.10's ``datetime.fromisoformat`` takes a fraction of exactly 3 or 6 digits and no ``Z``: a record stamped
``...T16:00:00.25Z`` had no time of its own there (it fell to its arrival) and a cursor built on one was refused. Each
site is read here with a fraction of 1, 2, 4 and 9 digits (and with a ``,``), so the suite run on 3.10 holds them all.
"""

from __future__ import annotations

import base64
import datetime as _dt
import json

import pytest

from pictograph.local import _analytics, _records, _rows, _runlog
from pictograph.local._isotime import fromisoformat

UTC = _dt.timezone.utc
#: (the text, the microseconds 3.11 reads it to): fewer than six digits padded, more cut (never rounded)
FRACTIONS = [
    ("2026-11-29T16:00:00.2Z", 200_000),
    ("2026-11-29T16:00:00.25Z", 250_000),
    ("2026-11-29T16:00:00.2500+00:00", 250_000),
    ("2026-11-29T16:00:00.123456789Z", 123_456),
    ("2026-11-29T16:00:00,5+00:00", 500_000),
    ("2026-11-29T18:30:00.25+02:30", 250_000),
]


@pytest.mark.parametrize(("text", "micro"), FRACTIONS)
def test_the_reader_takes_any_fraction_as_311_does(text: str, micro: int) -> None:
    t = fromisoformat(text)
    assert t.microsecond == micro
    assert t.astimezone(UTC) == _dt.datetime(2026, 11, 29, 16, 0, 0, micro, tzinfo=UTC)


def test_the_reader_keeps_what_it_took_and_refuses_what_is_no_time() -> None:
    assert fromisoformat("2026-11-29T16:00:00Z") == _dt.datetime(2026, 11, 29, 16, tzinfo=UTC)
    assert fromisoformat("2026-11-29T16:00:00.123456+00:00").microsecond == 123_456
    assert fromisoformat("2026-11-29 16:00:00.5").microsecond == 500_000
    assert fromisoformat("2026-11-29T16:00:00.5z").tzinfo is not None
    for wrong in ("", "yesterday", "2026-13-01T00:00:00Z", "2026-11-29T16:00:00.Z"):
        with pytest.raises(ValueError):
            fromisoformat(wrong)


@pytest.mark.parametrize(("text", "micro"), FRACTIONS)
def test_a_records_time_is_read_at_every_site(text: str, micro: int) -> None:
    want = _dt.datetime(2026, 11, 29, 16, 0, 0, micro, tzinfo=UTC)
    # the ingest's rows (each record's partition time)
    assert _rows.parse_iso(text) == want
    # a window bound a person names, and a row's own time
    now = _dt.datetime(2026, 12, 1, tzinfo=UTC)
    assert _records.parse_time(text, now=now, what="since") == want
    assert _records.as_time(text) == want
    # the analytics' seconds
    assert _analytics._seconds(text) == pytest.approx(want.timestamp())


@pytest.mark.parametrize(("text", "micro"), FRACTIONS)
def test_a_cursor_built_on_any_fraction_is_read_back(text: str, micro: int) -> None:
    key = [text, "run-1", 4, 2, "asc"]
    cursor = base64.urlsafe_b64encode(json.dumps(key).encode()).decode().rstrip("=")
    assert _runlog.decode_cursor(cursor, "asc") == (text, "run-1", 4, 2)


def test_a_record_stamped_with_two_digits_keeps_its_own_time() -> None:
    """The failure the public repo's CI met on 3.10: a record's ``ts`` with a 2-digit fraction fell to its arrival."""
    ts, flagged = _rows.ts_iso({"ts": "2026-11-29T16:00:00.25Z"}, "2026-11-29T16:00:01Z")
    assert ts.startswith("2026-11-29T16:00:00.25") and not flagged
