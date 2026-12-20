"""A run's log written the way Pictograph local's engine writes it (its ``LocalLogStore``): each batch's envelope one
gzip member, followed by a member of ``"\\n"``, appended to its stream's segment; one ``batches.jsonl`` line a batch
(its own member's offset and length); ``index.json`` and ``run.json`` as the run ends.

Shared by the SDK's tests and the fake engine (``fake_engine.py``), so both write the format the real engine does -
which ``test_real_engine.py`` reads from the real engine itself.
"""

from __future__ import annotations

import datetime as _dt
import gzip
import json
from pathlib import Path
from typing import Any

NEWLINE = gzip.compress(b"\n", mtime=0)


def member(data: bytes) -> bytes:
    """One gzip member of ``data``."""
    return gzip.compress(data, mtime=0)


def now_iso() -> str:
    """A time as the engine writes one: ISO 8601, UTC, to the millisecond."""
    t = _dt.datetime.now(_dt.timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


class RunWriter:
    """One run's log folder, written batch by batch."""

    def __init__(self, folder: Path, *, segment_bytes: int = 64 << 20) -> None:
        self.folder = folder
        self.segment_bytes = segment_bytes
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "batches.jsonl").write_bytes(b"")
        self.open: dict[str, tuple[str, int, int]] = {}  # stream -> (segment, index, bytes)
        self.written: dict[str, Any] = {
            "batches": {},
            "records": {},
            "bytes": 0,
            "segments": [],
            "pruned": [],
        }

    def append(
        self, envelope: dict[str, Any], at: str | None = None, *, raw: bytes | None = None
    ) -> None:
        """Append one batch: ``envelope`` (or ``raw``, its JSON text as given) sealed into its stream's segment."""
        stream = str(envelope["stream"])
        body = member(
            raw if raw is not None else json.dumps(envelope, separators=(",", ":")).encode()
        )
        segment, index, size = self.open.get(stream, ("", 0, 0))
        if not segment or (size and size + len(body) + len(NEWLINE) > self.segment_bytes):
            index += 1
            segment = f"{stream}-{index:06d}.json.gz"
            (self.folder / segment).write_bytes(b"")
            self.written["segments"].append(segment)
            size = 0
        with (self.folder / segment).open("ab") as fh:
            fh.write(body + NEWLINE)
        entry = {
            "at": at or now_iso(),
            "bytes": len(body),
            "offset": size,
            "records": len(envelope.get("records") or []),
            "segment": segment,
            "seq": envelope["seq"],
            "stream": stream,
        }
        with (self.folder / "batches.jsonl").open("a") as fh:
            fh.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
        self.open[stream] = (segment, index, size + len(body) + len(NEWLINE))
        self.written["batches"][stream] = self.written["batches"].get(stream, 0) + 1
        self.written["records"][stream] = self.written["records"].get(stream, 0) + entry["records"]
        self.written["bytes"] += len(body) + len(NEWLINE)

    def close(self, summary: dict[str, Any] | None = None) -> None:
        """``index.json`` written, and ``run.json`` when the run ended with a summary."""
        (self.folder / "index.json").write_text(json.dumps(self.written, indent=2, sort_keys=True))
        if summary is not None:
            (self.folder / "run.json").write_text(
                json.dumps({**summary, "log": self.written}, indent=2)
            )


def envelope(
    stream: str,
    seq: int,
    records: list[dict[str, Any]],
    *,
    session: str = "local-deployment-street",
    run: str = "run-1",
    version: str | None = "0.1.0",
) -> dict[str, Any]:
    """A batch's envelope, as the engine's LogBatcher seals one."""
    out: dict[str, Any] = {
        "schema": 1,
        "engine": "pictograph-prt",
        "session": session,
        "run": run,
        "stream": stream,
        "seq": seq,
        "sent_ns": 1,
        "records": records,
    }
    if version is not None:
        out["version"] = version
    return out
