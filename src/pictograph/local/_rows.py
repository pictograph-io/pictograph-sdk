"""A run's log batches as the cloud log's rows: what the platform's ingest stores for each of PRT's records.

A local run's log holds PRT's records sealed into the cloud log's own envelopes (``{"schema": 1, "engine",
"version", "session", "run", "stream", "seq", "sent_ns", "records": [...]}``). The cloud's log readers - the Live
log's ONE record shape and a run's log pages - read rows the ingest built from exactly those envelopes, so the local
readers build the very same rows first, here, and read them the same way (:mod:`pictograph.local._records`,
:mod:`pictograph.local._runlog`).

This is a port of the ingest's ``rows_for_batch`` (its ``records.py``), column for column: the identity, the
envelope columns, the columns derived from a frame's ``pictograph`` record (classes, tracks, the confidence range),
an event's and a stats record's own columns, and the whole message where the ingest keeps it. The one difference is
the form of the JSON columns: the ingest stores JSON text, and every reader parses it straight back; here they stay
the parsed values (the same values). ``tests/unit/local/test_log_golden.py`` holds the rows' records to what core's
own code makes of the ingest's own rows (core's ``tests/unit/test_local_log_golden.py`` keeps that golden current).
"""

from __future__ import annotations

import datetime as _dt
import math
from typing import Any

from pictograph.local._isotime import fromisoformat

STREAMS = ("frames", "events", "stats")

#: Where each record type is stored (the ingest's TABLE_OF_TYPE); a type it does not know goes to the events table.
TABLE_OF_TYPE = {
    "frame": "frames",
    "event": "events",
    "capture": "events",
    "capture_uploaded": "events",
    "stats": "stats",
}

#: A record dated further ahead of its arrival than this is a wrong clock: stored at its arrival, flagged.
MAX_CLOCK_LEAD = _dt.timedelta(hours=1)

#: The most records the ingest takes in one batch.
MAX_RECORDS = 10_000


class BatchRefusedError(ValueError):
    """A batch the cloud log would refuse whole (the ingest's 400): it is not read, as it would never be stored."""


def parse_iso(ts: str) -> _dt.datetime | None:
    """An ISO 8601 time as an aware UTC datetime (``Z`` read as UTC, no zone as UTC); None when it is not one."""
    try:
        t = fromisoformat(ts)
    except ValueError:
        return None
    return (t if t.tzinfo else t.replace(tzinfo=_dt.timezone.utc)).astimezone(_dt.timezone.utc)


def ts_iso(record: dict[str, Any], ingested_at: str) -> tuple[str, bool | None]:
    """The record's own time - its partition - as an RFC 3339 UTC timestamp: ``ts`` (frames, events), else ``ts_ns``
    (capture, capture_uploaded, stats), else its arrival. A time more than MAX_CLOCK_LEAD ahead of its arrival, or
    none at all, is its arrival, flagged (True)."""
    arrived = parse_iso(ingested_at)
    t: _dt.datetime | None = None
    raw = record.get("ts")
    if isinstance(raw, str) and raw:
        t = parse_iso(raw)
    if t is None:
        ns = record.get("ts_ns")
        if isinstance(ns, int) and not isinstance(ns, bool) and ns > 0:
            t = _dt.datetime.fromtimestamp(ns / 1e9, tz=_dt.timezone.utc)
    if t is None or arrived is None:
        return ingested_at, True
    if t - arrived > MAX_CLOCK_LEAD:
        return ingested_at, True
    return t.isoformat(), None


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _float(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _str(v: Any) -> str | None:
    return v if isinstance(v, str) else None


def _bool(v: Any) -> bool | None:
    return v if isinstance(v, bool) else None


def record_columns(record: dict[str, Any]) -> dict[str, Any]:
    """The columns a query filters on, derived from a message's ``pictograph`` record: the image, its tags, the
    annotation count, every class named (annotations and tags), every track, the confidence range; and the record
    itself beside them, whole."""
    rec = record.get("pictograph")
    if not isinstance(rec, dict):
        return {
            "image": None,
            "image_width": None,
            "image_height": None,
            "image_tags": [],
            "annotation_count": None,
            "classes": [],
            "track_ids": [],
            "min_confidence": None,
            "max_confidence": None,
            "pictograph": None,
            "tag_confidences": None,
        }
    raw_annotations = rec.get("annotations")
    anns = raw_annotations if isinstance(raw_annotations, list) else []
    tags = [t for t in (rec.get("image_tags") or []) if isinstance(t, str)]
    classes: list[str] = []
    tracks: list[str] = []
    confidences: list[float] = []
    for a in anns:
        if not isinstance(a, dict):
            continue
        name = a.get("name")
        if isinstance(name, str) and name not in classes:
            classes.append(name)
        attrs = a.get("attributes")
        if (
            isinstance(attrs, dict)
            and isinstance(attrs.get("track_id"), str)
            and attrs["track_id"] not in tracks
        ):
            tracks.append(attrs["track_id"])
        c = _float(a.get("confidence"))
        if c is not None:
            confidences.append(c)
    for t in tags:
        if t not in classes:
            classes.append(t)
    tag_conf = record.get("tag_confidences")
    for v in tag_conf.values() if isinstance(tag_conf, dict) else ():
        c = _float(v)
        if c is not None:
            confidences.append(c)
    return {
        "image": _str(rec.get("image")),
        "image_width": _int(rec.get("image_width")),
        "image_height": _int(rec.get("image_height")),
        "image_tags": tags,
        "annotation_count": _int(rec.get("annotation_count")),
        "classes": classes,
        "track_ids": tracks,
        "min_confidence": min(confidences) if confidences else None,
        "max_confidence": max(confidences) if confidences else None,
        "pictograph": rec,
        "tag_confidences": tag_conf if isinstance(tag_conf, dict) else None,
    }


def _cases(v: Any) -> dict[str, int] | None:
    """The message's ``conditions`` when it is the shape PRT writes - each Condition's case, a whole number from 0."""
    if not isinstance(v, dict) or not v:
        return None
    return v if all(_int(c) is not None and c >= 0 for c in v.values()) else None


def _calculated(v: Any) -> dict[str, float] | None:
    return v if isinstance(v, dict) and all(_number(x) for x in v.values()) else None


def graph_columns(record: dict[str, Any]) -> dict[str, Any]:
    """What a workflow's graph said of a frame: each Condition's case, each Calculate block's number and every text read on
    the frame - and the branch its one Condition sent it down (``condition``: the first format's own word, else whether
    the frame was that Condition's first case)."""
    cases = _cases(record.get("conditions"))
    branch = _bool(record.get("condition"))
    if branch is None and cases is not None and len(cases) == 1:
        branch = next(iter(cases.values())) == 1
    return {
        "condition": branch,
        "conditions": cases,
        "calculated": _calculated(record.get("calculated")),
        "texts": _texts(record),
    }


def _texts(record: dict[str, Any]) -> list[str]:
    """What was read on a frame, each text once: its objects', then the whole picture's. An event about some of its
    objects (``objects``: their places in the record) is about their texts alone."""
    pictograph = record.get("pictograph")
    rec: dict[str, Any] = pictograph if isinstance(pictograph, dict) else {}
    held = rec.get("annotations")
    anns: list[Any] = held if isinstance(held, list) else []
    whole = rec.get("caption")
    about = record.get("objects")
    if isinstance(about, list) and about:
        anns = [anns[i] for i in about if _int(i) is not None and 0 <= i < len(anns)]
        whole = None
    texts = [
        a["attributes"].get("text")
        for a in anns
        if isinstance(a, dict) and isinstance(a.get("attributes"), dict)
    ]
    return list(dict.fromkeys(t for t in [*texts, whole] if isinstance(t, str) and t))


def _envelope(
    record: dict[str, Any], ts: str, clock_suspect: bool | None, engine_version: str | None
) -> dict[str, Any]:
    raw_latency = record.get("latency_ms")
    latency = raw_latency if isinstance(raw_latency, dict) else {}
    raw_model = record.get("model")
    model = raw_model if isinstance(raw_model, dict) else {}
    return {
        "type": record["type"],
        "message_schema": _int(record.get("schema")),
        "pipeline": _str(record.get("pipeline")),
        "source": _str(record.get("source")),
        "frame": _int(record.get("frame")),
        "pts": _float(record.get("pts")),
        "ts": ts,
        "clock_suspect": clock_suspect,
        "capture_ns": _int(record.get("capture_ns")),
        "latency_total_ms": _float(latency.get("total")),
        "latency_engine_ms": _float(latency.get("engine")),
        "latency_inference_ms": _float(latency.get("inference")),
        "image_id": _str(record.get("image_id")),
        "image_index": _int(record.get("image_index")),
        "model_name": _str(model.get("name")),
        "model_task": _str(model.get("task")),
        "engine_version": _str(record.get("version")) or engine_version,
    }


def _number(v: Any) -> bool:
    return _float(v) is not None


def _anomaly_answers(v: Any) -> list[Any] | None:
    """The message's ``anomaly`` when it is the shape PRT writes - a list of {model, score, is_anomalous} - else None
    (then kept as sent, in ``extra``, and the column stays null)."""
    if not isinstance(v, list) or not v:
        return None
    for a in v:
        if not (
            isinstance(a, dict)
            and isinstance(a.get("model"), str)
            and _number(a.get("score"))
            and isinstance(a.get("is_anomalous"), bool)
        ):
            return None
    return v


def _latency_exact(v: Any) -> bool:
    return (
        isinstance(v, dict)
        and set(v) <= {"total", "engine", "inference"}
        and all(_number(x) for x in v.values())
    )


def _model_exact(v: Any) -> bool:
    return (
        isinstance(v, dict)
        and set(v) <= {"name", "task"}
        and all(isinstance(x, str) for x in v.values())
    )


#: Each frame field a column holds, and when it holds it EXACTLY (the ingest's frame_extra).
_FRAME_FIELDS: dict[str, Any] = {
    "type": lambda v: isinstance(v, str),
    "schema": lambda v: _int(v) is not None,
    "engine": lambda v: v == "pictograph-prt",
    "version": lambda v: isinstance(v, str),
    "pipeline": lambda v: isinstance(v, str),
    "source": lambda v: isinstance(v, str),
    "frame": lambda v: _int(v) is not None,
    "pts": _number,
    "capture_ns": lambda v: _int(v) is not None,
    "latency_ms": _latency_exact,
    "model": _model_exact,
    "image_id": lambda v: isinstance(v, str),
    "image_index": lambda v: _int(v) is not None,
    "pictograph": lambda v: isinstance(v, dict),
    "tag_confidences": lambda v: isinstance(v, dict),
    "measures": lambda v: isinstance(v, dict),
    "condition": lambda v: isinstance(v, bool),
    "anomaly": lambda v: _anomaly_answers(v) is not None,
    "conditions": lambda v: _cases(v) is not None,
    "calculated": lambda v: _calculated(v) is not None,
}


def frame_extra(record: dict[str, Any], clock_suspect: bool | None) -> dict[str, Any]:
    """The frame fields no column holds exactly - a field a newer PRT added, a value of a type its column cannot hold,
    a ``ts`` re-dated (clock_suspect) - kept as sent. Empty for every frame PRT writes today."""
    out = {
        k: v
        for k, v in record.items()
        if k != "ts" and not (k in _FRAME_FIELDS and _FRAME_FIELDS[k](v))
    }
    if "ts" in record and (clock_suspect or not isinstance(record["ts"], str)):
        out["ts"] = record["ts"]
    return out


def check_envelope(batch: Any) -> str | None:
    """Why the cloud log would refuse this envelope whole (the ingest's validation), or None."""
    if not isinstance(batch, dict):
        return "the batch is not a JSON object"
    if batch.get("schema") != 1:
        return f"schema {batch.get('schema')!r} is not 1"
    for k in ("session", "run", "stream"):
        if not isinstance(batch.get(k), str) or not batch[k] or len(batch[k]) > 128:
            return f"`{k}` must be a non-empty string"
    if batch["stream"] not in STREAMS:
        return f"stream {batch['stream']!r} is not one of {', '.join(STREAMS)}"
    seq = batch.get("seq")
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 1:
        return "`seq` must be an integer >= 1"
    recs = batch.get("records")
    if not isinstance(recs, list) or not recs:
        return "`records` must be a non-empty array"
    if len(recs) > MAX_RECORDS:
        return f"{len(recs)} records is more than {MAX_RECORDS}"
    return None


def rows_of_batch(batch: dict[str, Any], ingested_at: str) -> list[dict[str, Any]]:
    """Every record of an envelope as the row the ingest stores, in the batch's order; each row's ``table`` says
    which table it is in (frames, events or stats). ``ingested_at`` is when the log stored it (a local batch's
    ``at``). Raises :class:`BatchRefusedError` for a batch the ingest refuses whole."""
    problem = check_envelope(batch)
    if problem:
        raise BatchRefusedError(problem)
    raw_version = batch.get("version")
    engine_version = raw_version if isinstance(raw_version, str) else None
    out: list[dict[str, Any]] = []
    for i, record in enumerate(batch["records"]):
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("type"), str)
            or not record["type"]
        ):
            raise BatchRefusedError(f"record {i} is not a message (a JSON object with a type)")
        identity = {
            "session_id": batch["session"],
            "run_id": batch["run"],
            "stream": batch["stream"],
            "seq": batch["seq"],
            "record_index": i,
        }
        ts, clock_suspect = ts_iso(record, ingested_at)
        table = TABLE_OF_TYPE.get(record["type"], "events")
        if table == "frames":
            extra = frame_extra(record, clock_suspect)
            measures = record.get("measures")
            row = {
                **identity,
                **_envelope(record, ts, clock_suspect, engine_version),
                **record_columns(record),
                "measures": measures if isinstance(measures, dict) else None,
                "extra": extra if extra else None,
                "anomaly": _anomaly_answers(record.get("anomaly")),
                **graph_columns(record),
                "ingested_at": ingested_at,
            }
        elif table == "stats":
            sources = record.get("sources")
            row = {
                **identity,
                "type": record["type"],
                "pipeline": _str(record.get("pipeline")),
                "ts": ts,
                "clock_suspect": clock_suspect,
                "engine_version": _str(record.get("version")) or engine_version,
                "sources": sources if isinstance(sources, list) else None,
                "message": record,
                "ingested_at": ingested_at,
            }
        else:
            caps = record.get("captures")
            values = record.get("values")
            ok = record.get("ok")
            row = {
                **identity,
                **_envelope(record, ts, clock_suspect, engine_version),
                **record_columns(record),
                "event_id": _str(record.get("event_id")),
                "trigger": _str(record.get("trigger")),
                "sequence": _int(record.get("sequence")),
                "rule_values": values if isinstance(values, dict) else None,
                "captures": caps if isinstance(caps, dict) else None,
                "capture_kind": _str(record.get("kind")),
                "capture_ok": ok if isinstance(ok, bool) else None,
                "capture_detail": _str(record.get("detail")),
                "capture_name": _str(record.get("name")),
                "capture_uri": _str(record.get("uri")),
                "capture_bytes": _int(record.get("bytes")),
                "capture_sha256": _str(record.get("sha256")),
                "anomaly": _anomaly_answers(record.get("anomaly")),
                **graph_columns(record),
                "message": record,
                "ingested_at": ingested_at,
            }
        row["table"] = table
        out.append(row)
    return out


__all__ = [
    "MAX_CLOCK_LEAD",
    "STREAMS",
    "TABLE_OF_TYPE",
    "BatchRefusedError",
    "check_envelope",
    "frame_extra",
    "parse_iso",
    "record_columns",
    "rows_of_batch",
    "ts_iso",
]
