"""A local run's log in the cloud log's ONE record shape - what ``pictograph deployments logs`` and the SDK's
:class:`~pictograph.models.live_log.LogRecord` read from the cloud - so ``pictograph local deployments logs`` reads the same.

A port of core's ``utils/live_log.py`` (its module docstring defines the shape): one log row - the ingest's, built here
by :mod:`pictograph.local._rows` - turned into its records (a frame, an event and one capture per image it took, a
source's end, one stats record per source it counts), each with its cursor; pages oldest first, keyset-paged on
(ts, session_id, run_id, stream, seq, record_index, part), filtered as the cloud's page is: first as its SQL selects
rows (:func:`selects`), then as its records are made (each record trimmed to exactly its matching annotations).

What differs from a cloud page, by necessity: a capture's ``url`` is None (a local capture is a file, not a signed
object); a record's ``source.device`` is ``local``; and a page's window is the whole run unless ``since`` / ``until``
name one (the cloud's defaults to the last hour of a deployment's every session). ``tests/unit/local/test_log_golden.py``
holds the records to what core's own ``read_page`` makes of the ingest's own rows.
"""

from __future__ import annotations

import base64
import binascii
import datetime as _dt
import heapq
import json
import math
import os
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from pictograph.local._errors import LocalInputError
from pictograph.local._isotime import fromisoformat
from pictograph.local._names import (
    GraphNames,
    LogNames,
    event_name,
    news_of,
    no_graph,
    said_of,
    text_read,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from pictograph.local._logfiles import RunBatches, RunFolder, StreamBatches

KINDS = ("frame", "event", "capture", "stats", "status")
STATUS_STATES = ("running", "paused", "stalled", "ended")
STREAMS = ("frames", "events", "stats")
DEFAULT_PAGE = 100
MAX_PAGE = 1000
#: A cursor at the end of every part of its row: the next page starts at the row after it.
LAST_PART = 1_000_000
#: The samplers' trigger kinds - Passive capture's and a deployment's Active capture's: their firings are captures alone.
SAMPLER_KINDS = ("passive", "active")
#: The device a local run's records name.
LOCAL_DEVICE = "local"
#: A batch is written after its records were made: its ``at`` (to the millisecond) bounds their time from above, so
#: a page that starts at T skips every batch written more than this before T.
_BATCH_SLACK = _dt.timedelta(seconds=2)


# ------------------------------------------------------------------------------------------------------- the window

_DURATION = re.compile(
    r"(\d+(?:\.\d+)?)\s*(ms|secs|sec|s|mins|min|m|hrs|hr|h|days|day|d|wks|wk|w)", re.IGNORECASE
)
_UNIT = {
    "ms": 0.001,
    "s": 1,
    "sec": 1,
    "secs": 1,
    "m": 60,
    "min": 60,
    "mins": 60,
    "h": 3600,
    "hr": 3600,
    "hrs": 3600,
    "d": 86400,
    "day": 86400,
    "days": 86400,
    "w": 604800,
    "wk": 604800,
    "wks": 604800,
}


def parse_duration(text: str) -> _dt.timedelta | None:
    """``10m``, ``1h30m``, ``90s``, ``2d``, ``1w`` as a timedelta; None when it is not a duration."""
    s = text.strip().lower().replace(" ", "")
    if not s:
        return None
    pos, total = 0, 0.0
    for m in _DURATION.finditer(s):
        if m.start() != pos:
            return None
        total += float(m.group(1)) * _UNIT[m.group(2).lower()]
        pos = m.end()
    if pos != len(s) or pos == 0:
        return None
    return _dt.timedelta(seconds=total)


def _aware(t: _dt.datetime) -> _dt.datetime:
    return (t if t.tzinfo else t.replace(tzinfo=_dt.timezone.utc)).astimezone(_dt.timezone.utc)


def parse_time(text: str | None, *, now: _dt.datetime, what: str) -> _dt.datetime | None:
    """A window bound as a person writes it: ``now``, a duration ago (``10m``, ``1h30m``, ``2d``) or an ISO 8601 time
    (``Z``, an offset, or none: UTC). None when not given."""
    if text is None or str(text).strip() == "":
        return None
    s = str(text).strip()
    if s.lower() == "now":
        return now
    ago = parse_duration(s)
    if ago is not None:
        return now - ago
    try:
        return _aware(fromisoformat(s))
    except ValueError:
        raise LocalInputError(
            f"`{what}` is `now`, a duration ago (`30s`, `10m`, `1h30m`, `2d`) or an ISO 8601 time "
            f"(`2026-11-20T18:00:00Z`); got {s!r}.",
            code=f"invalid_{what}",
        ) from None


def ts_text(v: Any) -> str | None:
    """A time as RFC 3339 UTC, to the microsecond (``Z``)."""
    t = as_time(v)
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ") if t is not None else None


def as_time(v: Any) -> _dt.datetime | None:
    """A row's time - a datetime or its ISO text - aware, UTC."""
    if v is None:
        return None
    if isinstance(v, _dt.datetime):
        return _aware(v)
    try:
        return _aware(fromisoformat(str(v)))
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------------- the query


def list_of(values: Iterable[str] | None) -> list[str]:
    """A query's list - repeated, comma-separated or both - each value once, in order."""
    out: list[str] = []
    for v in values or ():
        for part in str(v).split(","):
            p = part.strip()
            if p and p not in out:
                out.append(p)
    return out


def kinds_of(values: Iterable[str] | None) -> tuple[str, ...]:
    """The kinds asked for, in the log's order - every kind when none are named."""
    named = list_of(values)
    if not named:
        return KINDS
    unknown = [k for k in named if k not in KINDS]
    if unknown:
        raise LocalInputError(
            f"Unknown kind(s) {', '.join(map(repr, unknown))}: a record's kind is one of {', '.join(KINDS)}.",
            code="invalid_kinds",
        )
    return tuple(k for k in KINDS if k in named)


def classes_of(values: Iterable[str] | None) -> tuple[str, ...] | None:
    named = list_of(values)
    if any(len(c) > 200 for c in named):
        raise LocalInputError("A class name is at most 200 characters.", code="invalid_classes")
    if len(named) > 100:
        raise LocalInputError("At most 100 classes at once.", code="invalid_classes")
    return tuple(named) or None


@dataclass(frozen=True)
class Query:
    """What one page reads: its kinds, the filters, its window (None: unbounded) and where it resumes."""

    kinds: tuple[str, ...] = KINDS
    since: _dt.datetime | None = None
    until: _dt.datetime | None = None
    classes: tuple[str, ...] | None = None
    min_confidence: float | None = None
    every: int | None = None
    source: str | None = None  # one source's records (a stats record: its counts of that source)
    limit: int = DEFAULT_PAGE
    cursor: tuple[Any, ...] | None = None  # decode_cursor's key

    @property
    def filters_annotations(self) -> bool:
        return self.classes is not None or self.min_confidence is not None


def query_of(
    *,
    kinds: Iterable[str] | None = None,
    classes: Iterable[str] | None = None,
    min_confidence: float | None = None,
    every: int | None = None,
    source: str | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int = DEFAULT_PAGE,
    cursor: str | None = None,
    now: _dt.datetime | None = None,
) -> Query:
    """A page as a person asks for it, checked: every refusal a :class:`LocalInputError` naming what to change."""
    now = now or _dt.datetime.now(_dt.timezone.utc)
    start = parse_time(since, now=now, what="since")
    end = parse_time(until, now=now, what="until")
    if start is not None and end is not None and start > end:
        raise LocalInputError(
            f"`since` ({ts_text(start)}) is after `until` ({ts_text(end)}).", code="invalid_window"
        )
    if min_confidence is not None and not 0 <= min_confidence <= 1:
        raise LocalInputError("`min_confidence` is between 0 and 1.", code="invalid_min_confidence")
    if every is not None and every < 1:
        raise LocalInputError("`every` is 1 or more.", code="invalid_every")
    if not 1 <= limit <= MAX_PAGE:
        raise LocalInputError(f"`limit` is between 1 and {MAX_PAGE}.", code="invalid_limit")
    return Query(
        kinds=kinds_of(kinds),
        since=start,
        until=end,
        classes=classes_of(classes),
        min_confidence=min_confidence,
        every=every,
        source=source or None,
        limit=limit,
        cursor=decode_cursor(cursor),
    )


# ------------------------------------------------------------------------------------------------------- the cursor


def encode_cursor(row: Mapping[str, Any], part: int) -> str:
    """A record's cursor: its row's identity, in the page order, and its part of the row."""
    key: list[Any] = [
        ts_text(row.get("ts")),
        str(row.get("session_id") or ""),
        str(row.get("run_id") or ""),
        str(row.get("stream") or ""),
        int(row.get("seq") or 0),
        int(row.get("record_index") or 0),
        int(part),
    ]
    return (
        base64.urlsafe_b64encode(json.dumps(key, separators=(",", ":")).encode())
        .decode()
        .rstrip("=")
    )


_POSITION = re.compile(r"^\d{1,20}-\d{1,20}$")


def decode_cursor(cursor: str | None) -> tuple[Any, ...] | None:
    """``(ts, session_id, run_id, stream, seq, record_index, part, position)`` - or None for no cursor."""
    if not cursor:
        return None
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        key = json.loads(raw)
        if not isinstance(key, list) or len(key) not in (7, 8):
            raise ValueError("not a log position")
        ts, session_id, run_id, stream, seq, index, part = key[:7]
        position = str(key[7]) if len(key) == 8 else None
        if (
            as_time(ts) is None
            or stream not in STREAMS
            or (position is not None and not _POSITION.match(position))
        ):
            raise ValueError("not a log position")
        return (
            str(ts),
            str(session_id),
            str(run_id),
            str(stream),
            int(seq),
            int(index),
            int(part),
            position,
        )
    except (ValueError, TypeError, binascii.Error):
        raise LocalInputError(
            "This cursor was not made by this log: start again without one.", code="invalid_cursor"
        ) from None


def row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        ts_text(row.get("ts")),
        str(row.get("session_id") or ""),
        str(row.get("run_id") or ""),
        str(row.get("stream") or ""),
        int(row.get("seq") or 0),
        int(row.get("record_index") or 0),
    )


def order_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """A row's place in a page: (ts, session_id, run_id, stream, seq, record_index), ``stream`` its table's."""
    return (
        as_time(row.get("ts")) or _dt.datetime.min.replace(tzinfo=_dt.timezone.utc),
        str(row.get("session_id") or ""),
        str(row.get("run_id") or ""),
        str(row.get("stream") or ""),
        int(row.get("seq") or 0),
        int(row.get("record_index") or 0),
    )


# ------------------------------------------------------------------------------------------------------- rows


def table_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """A row as a page reads it back: its ``stream`` its table's (a page selects each table as its own stream)."""
    return {**row, "stream": row.get("table") or row.get("stream")}


def _annotation_selects(row: Mapping[str, Any], q: Query) -> bool:
    """The cloud SQL's class and confidence filter on a frame's / an event's derived columns - a superset: each
    record is trimmed to exactly its matching annotations as it is made (``_trimmed``)."""
    if q.classes is not None:
        classes = row.get("classes") or []
        if not any(c in q.classes for c in classes):
            return False
    if q.min_confidence is not None:
        best = row.get("max_confidence")
        count = row.get("annotation_count")
        # An annotation without a confidence (a semantic region) is never below one.
        if best is None:
            if not (isinstance(count, int) and count > 0):
                return False
        elif not best >= q.min_confidence:
            return False
    return True


def _an_image(row: Mapping[str, Any]) -> bool:
    caps = row.get("captures")
    snaps = caps.get("snapshots") if isinstance(caps, dict) else None
    return isinstance(snaps, list) and len(snaps) > 0


def _an_event(row: Mapping[str, Any]) -> bool:
    return not str(row.get("trigger") or "").startswith(tuple(f"{kind}-" for kind in SAMPLER_KINDS))


def _events_types(row: Mapping[str, Any], kinds: Sequence[str]) -> bool | None:
    """Which events rows a page reads (the cloud SQL's): a trigger's ``event`` (an event's record, a capture's) and a
    source's ``end`` / an edge stream's ``status``; None when it reads no events rows at all."""
    typ = row.get("type")
    event, capture, status = "event" in kinds, "capture" in kinds, "status" in kinds
    if not (event or capture or status):
        return None
    keep = False
    if event and capture:
        keep = typ == "event" and (_an_event(row) or _an_image(row))
    elif event:
        keep = typ == "event" and _an_event(row)
    elif capture:
        keep = typ == "event" and _an_image(row)
    if status and typ in ("end", "status"):
        keep = True
    return keep


def selects(row: Mapping[str, Any], q: Query) -> bool:
    """Whether the cloud's page SQL selects this row (its table's WHERE, before any cursor): its table, its kinds,
    one source, the annotation filter's superset and every Nth frame. ``row`` is a :func:`table_row`."""
    stream = row.get("stream")
    if stream == "frames":
        if "frame" not in q.kinds or row.get("type") != "frame":
            return False
        if q.source is not None and row.get("source") != q.source:
            return False
        if (q.classes is not None or q.min_confidence is not None) and not _annotation_selects(
            row, q
        ):
            return False
        if q.every is not None:
            frame = row.get("frame")
            if (frame if isinstance(frame, int) else 0) % q.every != 0:
                return False
        return True
    if stream == "events":
        kept = _events_types(row, q.kinds)
        if not kept:
            return False
        if q.source is not None and row.get("source") != q.source:
            return False
        if (q.classes is not None or q.min_confidence is not None) and row.get("type") not in (
            "end",
            "status",
        ):
            return _annotation_selects(row, q)
        return True
    if stream == "stats":
        if "stats" not in q.kinds or row.get("type") != "stats":
            return False
        if q.source is not None:
            sources = row.get("sources") or []
            return any(
                isinstance(s, dict) and _json_value(s.get("id")) == q.source for s in sources
            )
        return True
    return False


def _json_value(v: Any) -> str | None:
    """BigQuery's JSON_VALUE of a scalar: its text (a number's as written), None for an object, array or null."""
    if v is None or isinstance(v, dict | list):
        return None
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return v
    return json.dumps(v)


# ------------------------------------------------------------------------------------------------------- one row -> records


@dataclass
class Context:
    """What a record says beyond its row: whose log it is (a deployment's or a workflow's local name), the model's
    version and precision, and the workflow's names for its events and measures. Pure data, from the bundle."""

    deployment: str | None = None
    workflow: str | None = None
    environment: str | None = LOCAL_DEVICE
    model_version: int | None = None
    model_precision: str | None = None
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    event_names: dict[str, dict[str, str]] = field(default_factory=dict)
    measure_names: dict[str, str] = field(default_factory=dict)
    own_measure: dict[str, str] = field(default_factory=dict)
    graph: GraphNames = field(default_factory=no_graph)
    stream_kinds: dict[str, str] = field(default_factory=dict)
    file_runs: dict[str, dict[str, Any]] = field(default_factory=dict)
    stream_devices: dict[str, str] = field(default_factory=dict)


def _json(v: Any) -> Any:
    """A JSON column's value (already parsed here; text as the cloud reads it is parsed the same way)."""
    if isinstance(v, dict | list):
        return v
    if v is None or v == "null":
        return None
    try:
        return json.loads(v, parse_constant=lambda _token: None)
    except (TypeError, ValueError):
        return None


def _int(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    try:
        return None if v is None else int(v)
    except (TypeError, ValueError):
        return None


def _float(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _numbers(v: Any) -> dict[str, float | int]:
    """A dict's finite numbers alone (an event's rule values, a latency's percentiles)."""
    if not isinstance(v, dict):
        return {}
    out: dict[str, float | int] = {}
    for k, x in v.items():
        if (
            isinstance(x, bool)
            or not isinstance(x, int | float)
            or (isinstance(x, float) and not math.isfinite(x))
        ):
            continue
        out[str(k)] = x
    return out


def _kind_of(trigger: str) -> str:
    """A trigger's event kind: PRT's trigger ids are ``<kind>-<8 hex>``."""
    return trigger.rsplit("-", 1)[0] if "-" in trigger else trigger


_STREAM_PIPE = "session-"


def _is_stream(row: Mapping[str, Any]) -> bool:
    return str(row.get("pipeline") or "").startswith(_STREAM_PIPE)


def device_of(row: Mapping[str, Any], ctx: Context) -> str | None:
    """Where the engine that wrote it ran - a local run's pipeline is its own, so its device is ``ctx.environment``
    (``local``); the cloud's pipelines (``serve``, ``workflow``, ``edge``, ``session-...``) as the cloud names them."""
    pipe = str(row.get("pipeline") or "")
    if pipe in ("serve", "workflow"):
        return "cloud"
    if pipe == "edge":
        return "edge"
    if pipe.startswith(_STREAM_PIPE):
        stream = pipe[len(_STREAM_PIPE) :]
        if str(row.get("run_id") or "") != stream:
            return "cloud"
        return ctx.stream_devices.get(stream) or "edge"
    return ctx.environment


def session_of(row: Mapping[str, Any], ctx: Context) -> str | None:
    if _is_stream(row):
        return str(row.get("source") or "") or None
    run = ctx.file_runs.get(str(row.get("session_id") or ""))
    return str(run["id"]) if run else None


def source_kind(row: Mapping[str, Any], ctx: Context) -> str | None:
    pipe = str(row.get("pipeline") or "")
    if pipe.startswith(_STREAM_PIPE):
        return ctx.stream_kinds.get(str(row.get("source") or ""), "stream")
    if pipe in ("serve", "edge"):
        return "image"
    if pipe == "workflow":
        run = ctx.file_runs.get(str(row.get("session_id") or ""))
        return str(run.get("kind")) if run and run.get("kind") else None
    return None


def _model(row: Mapping[str, Any], ctx: Context) -> dict[str, Any] | None:
    name, task = row.get("model_name"), row.get("model_task")
    if not name and not task:
        return None
    if ctx.deployment is not None:
        version, precision = ctx.model_version, ctx.model_precision
    else:
        known = ctx.models.get(str(name)) or {}
        version, precision = known.get("version"), known.get("precision")
    return {"name": name, "task": task, "version": version, "precision": precision}


def _frame(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "number": _int(row.get("frame")),
        "width": _int(row.get("image_width")),
        "height": _int(row.get("image_height")),
        "media_time": _float(row.get("pts")),
        "latency_ms": _float(row.get("latency_total_ms")),
    }


def _time(row: Mapping[str, Any]) -> str | None:
    """The frame's capture time when its source has a clock (``capture_ns``), else the record's own time."""
    ns = _int(row.get("capture_ns"))
    if ns is not None and ns > 0:
        seconds, nanos = divmod(ns, 1_000_000_000)
        try:
            return ts_text(
                _dt.datetime.fromtimestamp(seconds, tz=_dt.timezone.utc).replace(
                    microsecond=nanos // 1000
                )
            )
        except (OverflowError, OSError, ValueError):
            pass
    return ts_text(row.get("ts"))


def _annotations(row: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A frame's annotations (its Pictograph JSON record's, as PRT wrote them) and a classifier's tags with their
    confidences."""
    rec = _json(row.get("pictograph")) or {}
    anns = (
        [a for a in (rec.get("annotations") or []) if isinstance(a, dict)]
        if isinstance(rec, dict)
        else []
    )
    conf = _json(row.get("tag_confidences")) or {}
    tags = []
    for t in (rec.get("image_tags") or []) if isinstance(rec, dict) else []:
        if isinstance(t, str):
            tags.append(
                {"name": t, "confidence": _float(conf.get(t)) if isinstance(conf, dict) else None}
            )
    return anns, tags


def _keeps(name: Any, confidence: Any, q: Query) -> bool:
    if q.classes is not None and name not in q.classes:
        return False
    c = _float(confidence)
    return q.min_confidence is None or c is None or c >= q.min_confidence


def _trimmed(
    row: Mapping[str, Any], q: Query
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """The annotations and tags a record carries under the page's filters: exactly the matching ones - None when the
    filters keep none. Without filters, all of them."""
    anns, tags = _annotations(row)
    if not q.filters_annotations:
        return anns, tags
    anns = [a for a in anns if _keeps(a.get("name"), a.get("confidence"), q)]
    tags = [t for t in tags if _keeps(t["name"], t["confidence"], q)]
    return (anns, tags) if anns or tags else None


def _base(row: Mapping[str, Any], ctx: Context, kind: str) -> dict[str, Any]:
    return {
        "cursor": None,
        "kind": kind,
        "time": _time(row),
        "logged_at": ts_text(row.get("ingested_at")),
        "deployment": ctx.deployment,
        "workflow": ctx.workflow,
        "session": session_of(row, ctx),
        "run": row.get("run_id"),
        "seq": _int(row.get("seq")),
        "index": _int(row.get("record_index")),
        "source": {
            "device": device_of(row, ctx),
            "kind": source_kind(row, ctx),
            "name": row.get("source"),
        },
        "model": None,
        "frame": None,
        "annotations": [],
        "tags": [],
        "event": None,
        "capture": None,
        "stats": None,
        "status": None,
        "gap": None,
    }


def _latency(v: Any) -> dict[str, Any] | None:
    if not isinstance(v, dict):
        return None
    out: dict[str, Any] = {}
    for part in ("total", "engine", "inference"):
        d = v.get(part)
        if isinstance(d, dict):
            out[part] = {
                k: f for k, f in _numbers(d).items() if k in ("p50", "p90", "p99", "max", "n")
            }
    return out or None


def _event_name(kind: str) -> str:
    if kind in ("appearance", "condition", "read", *SAMPLER_KINDS):
        return event_name(kind)
    return kind.replace("_", " ").capitalize()


def _object(annotation: Mapping[str, Any]) -> dict[str, Any]:
    """An object an event is about: its class, its track and, once it was read, its text."""
    said = annotation.get("attributes")
    attrs: dict[str, Any] = said if isinstance(said, dict) else {}
    return {
        "name": annotation.get("name"),
        "track_id": attrs.get("track_id"),
        "text": attrs.get("text"),
    }


def records_of_row(
    row: Mapping[str, Any], ctx: Context, q: Query
) -> list[tuple[int, dict[str, Any]]]:
    """THE turning of one log row into its records: ``(part, record)`` in the row's order, each with its cursor - a
    frame, an event and its captures, a source's end, each source of a stats row. A row the page's kinds or filters
    leave out is none."""
    stream, typ = str(row.get("stream") or ""), str(row.get("type") or "")
    out: list[tuple[int, dict[str, Any]]] = []
    if stream == "frames" and typ == "frame" and "frame" in q.kinds:
        kept = _trimmed(row, q)
        if kept is None or (q.every is not None and (_int(row.get("frame")) or 0) % q.every != 0):
            return []
        rec = _base(row, ctx, "frame")
        rec.update(model=_model(row, ctx), frame=_frame(row), annotations=kept[0], tags=kept[1])
        rec.update(said_of(row, ctx.graph))
        out.append((0, rec))
    elif stream == "events" and typ in ("end", "status") and "status" in q.kinds:
        message = _json(row.get("message"))
        message = message if isinstance(message, dict) else {}
        state = str(message.get("state") or "") if typ == "status" else "ended"
        reason = message.get("reason") if isinstance(message.get("reason"), str) else None
        rec = _base(row, ctx, "status")
        rec.update(
            frame=_frame(row) if typ == "end" else None,
            status={"state": state if state in STATUS_STATES else "ended", "reason": reason},
        )
        out.append((0, rec))
    elif stream == "events" and typ == "event":
        kept = _trimmed(row, q)
        if kept is None:
            return []
        trigger = str(row.get("trigger") or "")
        kind = (ctx.event_names.get(trigger) or {}).get("kind") or _kind_of(trigger)
        caps = _json(row.get("captures")) or {}
        snapshots = (
            [str(s) for s in (caps.get("snapshots") or []) if isinstance(s, str)]
            if isinstance(caps, dict)
            else []
        )
        values = _json(row.get("rule_values"))
        if kind not in SAMPLER_KINDS and "event" in q.kinds:
            rec = _base(row, ctx, "event")
            said = _json(row.get("message"))
            whole: dict[str, Any] = said if isinstance(said, dict) else {}
            names = LogNames(ctx.event_names, ctx.measure_names, ctx.own_measure, ctx.graph)
            rec.update(said_of(row, ctx.graph))
            rec.update(
                model=_model(row, ctx),
                frame=_frame(row),
                annotations=kept[0],
                tags=kept[1],
                event={
                    "id": row.get("event_id"),
                    "trigger": trigger,
                    "kind": kind,
                    "name": (ctx.event_names.get(trigger) or {}).get("name") or _event_name(kind),
                    "values": _numbers(values),
                    # (what a Read block read is what a person wants of its event, not that a text is new)
                    "text": (text_read(whole) if kind == "read" else None)
                    or names.words({"trigger": trigger, "rule_values": values}),
                    "captured": bool(snapshots),
                },
            )
            news = news_of(whole)
            if news:
                rec["event"]["objects"] = [_object(a) for a in news]
            out.append((0, rec))
        if "capture" in q.kinds:
            for k, snap in enumerate(snapshots):
                rec = _base(row, ctx, "capture")
                rec.update(
                    model=_model(row, ctx),
                    frame=_frame(row),
                    annotations=kept[0],
                    tags=kept[1],
                    capture={
                        "file": os.path.basename(snap),  # noqa: PTH119 - core's own reading of a path
                        "url": None,
                        "trigger": trigger,
                        "event": row.get("event_id"),
                        "image": None,
                        "dataset": None,
                        "directory": None,
                    },
                )
                out.append((k + 1, rec))
    elif stream == "stats" and typ == "stats" and "stats" in q.kinds:
        sources = _json(row.get("sources")) or []
        for i, src in enumerate(s for s in sources if isinstance(s, dict)):
            sid = str(src.get("id") or "") or None
            if q.source is not None and sid != q.source:
                continue
            rec = _base({**row, "source": sid}, ctx, "stats")
            rec["stats"] = {
                "frames": _int(src.get("frames")),
                "inferred": _int(src.get("inferred")),
                "detections": _int(src.get("detections")),
                "events": _int(src.get("events")),
                "fps": _float(src.get("track_fps")),
                "media_time": _float(src.get("pts")),
                "latency_ms": _latency(src.get("latency_ms")),
                "measures": src.get("measures") if isinstance(src.get("measures"), dict) else None,
            }
            out.append((i, rec))
    for part, rec in out:
        rec["cursor"] = encode_cursor(row, part)
    return out


# ------------------------------------------------------------------------------------------------------- a page


def page_of(
    rows: Sequence[Mapping[str, Any]], q: Query, ctx: Context
) -> tuple[list[dict[str, Any]], str | None]:
    """A page's records from its rows (at most ``limit + 1``, in the page order) and the next page's cursor (None on
    the last page). A row the cursor's record sits in gives only its parts after it; a row whose parts outrun the
    page is resumed at its next part."""
    limit = int(q.limit)
    more_rows = len(rows) > limit
    cursor_key = tuple(q.cursor[:6]) if q.cursor is not None else None
    cursor_part = int(q.cursor[6]) if q.cursor is not None else -1
    records: list[dict[str, Any]] = []
    last_kept: Mapping[str, Any] | None = None
    done: Mapping[str, Any] | None = None
    for row in rows[:limit] if more_rows else rows:
        for part, rec in records_of_row(row, ctx, q):
            if cursor_key is not None and row_key(row) == cursor_key and part <= cursor_part:
                continue
            if len(records) == limit:
                if last_kept is row:
                    return records, records[-1]["cursor"]
                if (
                    done is None
                ):  # pragma: no cover - a full page always read a row whole before this one
                    return records, records[-1]["cursor"]
                return records, encode_cursor(done, LAST_PART)
            records.append(rec)
            last_kept = row
        done = row
    if not more_rows:
        return records, None
    if done is None:  # pragma: no cover - more rows than the limit means at least one was read
        return records, None
    return records, encode_cursor(done, LAST_PART)


def _after(key: tuple[Any, ...], cursor: tuple[Any, ...]) -> bool:
    """The cloud SQL's keyset: the rows after (``>``) the cursor's row - or from (``>=``) it, when the cursor sits
    inside it (its parts after the cursor's still to come)."""
    c_key = (
        as_time(cursor[0]),
        str(cursor[1]),
        str(cursor[2]),
        str(cursor[3]),
        int(cursor[4]),
        int(cursor[5]),
    )
    return key > c_key if int(cursor[6]) >= LAST_PART else key >= c_key


def _from(batches: StreamBatches, lower: _dt.datetime | None) -> StreamBatches:
    """A stream's batches from the first that may hold a record at or after ``lower`` (each batch is written after
    its records were made, in order): every one before it ended earlier. Found by bisecting their times; a stream
    with a batch whose time is none is read whole."""
    if lower is None or not batches.timed:
        return batches
    return batches[batches.bisect_left(lower - _BATCH_SLACK) :]


def ordered_rows(
    folder: RunFolder,
    lower: _dt.datetime | None = None,
    batches: RunBatches | None = None,
) -> Iterator[dict[str, Any]]:
    """The run's rows in the page order - (ts, session_id, run_id, stream, seq, record_index), ``stream`` each row's
    table - from the first batch that may hold one at or after ``lower``. Each stream's batches are read in the order
    they were written (their records' times only grow), merged. ``batches``: these alone (a snapshot)."""
    if batches is None:
        batches = folder.snapshot()

    def stream_rows(stream_batches: StreamBatches) -> Iterator[dict[str, Any]]:
        for entry in stream_batches:
            rows = [table_row(r) for r in folder.rows(entry)]
            rows.sort(key=order_key)
            yield from rows

    parts = [stream_rows(_from(batches.stream(s), lower)) for s in STREAMS]
    yield from heapq.merge(*parts, key=order_key)


def page_rows(
    folder: RunFolder, q: Query, batches: RunBatches | None = None
) -> list[dict[str, Any]]:
    """The rows one page reads: the first ``limit + 1`` the cloud SQL would select after the cursor, in the window,
    in the page order."""
    lower = q.since
    if q.cursor is not None:
        c_ts = as_time(q.cursor[0])
        if c_ts is not None and (lower is None or c_ts > lower):
            lower = c_ts
    out: list[dict[str, Any]] = []
    for row in ordered_rows(folder, lower, batches):
        key = order_key(row)
        t = key[0]
        if q.until is not None and t > q.until:
            break
        if q.since is not None and t < q.since:
            continue
        if q.cursor is not None and not _after(key, q.cursor):
            continue
        if not selects(row, q):
            continue
        out.append(row)
        if len(out) > q.limit:
            break
    return out


def read_page(
    folder: RunFolder, q: Query, ctx: Context, batches: RunBatches | None = None
) -> dict[str, Any]:
    """One page of a run's log in the ONE record shape: ``{records, next_cursor}``."""
    records, next_cursor = page_of(page_rows(folder, q, batches), q, ctx)
    return {"records": records, "next_cursor": next_cursor}


def page_answer(subject: str, name: str, q: Query, page: Mapping[str, Any]) -> dict[str, Any]:
    """A page as the cloud's log route answers it: ``{deployment|workflow, records, next_cursor, since, until,
    frames_logged}`` (a local run logs every frame)."""
    return {
        subject: name,
        "records": page["records"],
        "next_cursor": page["next_cursor"],
        "since": ts_text(q.since),
        "until": ts_text(q.until),
        "frames_logged": True,
    }


def iter_records(
    folder: RunFolder, q: Query, ctx: Context, batches: RunBatches | None = None
) -> Iterator[dict[str, Any]]:
    """Every record of the run the query reads, oldest first, page after page (``q.limit`` is the page size)."""
    query = q
    while True:
        page = read_page(folder, query, ctx, batches)
        yield from page["records"]
        if page["next_cursor"] is None:
            return
        query = replace(query, cursor=decode_cursor(page["next_cursor"]))


def follow_records(
    folder: RunFolder,
    q: Query,
    ctx: Context,
    *,
    sleep: Callable[[float], None],
    poll: float = 0.5,
    from_start: bool = False,
    stop: Callable[[], bool] | None = None,
) -> Iterator[dict[str, Any]]:
    """The run's records as the engine writes them - each batch's, in the order batches are written - until the run
    ends (its ``run.json`` is written; what it wrote before is read first) or ``stop()`` says so. ``from_start``: the
    records already written first (oldest first), else only what comes next."""
    written = folder.snapshot()
    seen = len(written)
    if from_start:
        # What was written before this call, oldest first; every batch after it, as it comes.
        yield from iter_records(folder, replace(q, cursor=None), ctx, written)
    while True:
        ended = folder.ended
        batches = folder.snapshot()
        for entry in batches.since(seen):
            for row in (table_row(r) for r in folder.rows(entry)):
                t = as_time(row.get("ts"))
                if q.since is not None and t is not None and t < q.since:
                    continue
                if not selects(row, q):
                    continue
                for _part, rec in records_of_row(row, ctx, q):
                    yield rec
        seen = len(batches)
        if ended or (stop is not None and stop()):
            return
        sleep(poll)


__all__ = [
    "DEFAULT_PAGE",
    "KINDS",
    "LAST_PART",
    "LOCAL_DEVICE",
    "MAX_PAGE",
    "Context",
    "Query",
    "as_time",
    "classes_of",
    "decode_cursor",
    "encode_cursor",
    "follow_records",
    "iter_records",
    "kinds_of",
    "list_of",
    "ordered_rows",
    "page_answer",
    "page_of",
    "page_rows",
    "parse_duration",
    "parse_time",
    "query_of",
    "read_page",
    "records_of_row",
    "selects",
    "table_row",
    "ts_text",
]
