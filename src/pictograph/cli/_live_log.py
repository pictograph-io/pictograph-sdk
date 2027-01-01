"""The Live log in the CLI: ``pictograph deployments logs <name>`` and ``pictograph workflows logs <name>``.

A table by default, as the CLI's other lists print (its first ``--limit`` records, 100 unless given); ``--json`` prints
one record a line, as it comes (JSON Lines, for ``jq``; every record unless ``--limit``); ``--download DIR`` saves
each capture's image there as it is read. ``--live`` (``-f`` / ``--follow`` its aliases) is a live connection: each
record printed as it arrives - a row, or a JSON line - until Ctrl-C (or ``--limit``), the connection opened again
from where it stood whenever it drops.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import typer
from rich.markup import escape

from pictograph.cli._errors import CliError, ExitCode
from pictograph.cli._format import console, err_console, print_json_line, print_table

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from datetime import datetime
    from pathlib import Path

    from pictograph.models.live_log import LogRecord, LogSummary

#: The table's records when ``--limit`` is not given (``--json`` prints every record).
TABLE_LIMIT = 100

LIVE_HELP = (
    "A live connection: each record as it arrives, until Ctrl-C (with --since, the history from then first). "
    "-f and --follow are aliases."
)
SINCE_HELP = (
    "Where the history starts: now, a duration ago (30s, 10m, 1h30m, 2d), an ISO 8601 time or date, or a Unix "
    "time. Default: 1h."
)
UNTIL_HELP = "Where the history ends (--since's forms). Default: now."
KIND_HELP = (
    "Only this kind: frame, event, capture, stats or status (repeatable, or comma-separated)."
)
CLASS_HELP = "Only records with an annotation of this class, carrying those alone (repeatable, or comma-separated)."
CONFIDENCE_HELP = "Only annotations at least this confident (0 to 1)."
EVERY_HELP = "Every Nth frame of each stream."
CURSOR_HELP = (
    "Resume after a record's cursor, or from a gap's backfill (with --until, the gap's time: the records "
    "the gap stood for)."
)
LIMIT_HELP = (
    "Stop after N records (0: every one). Default: 100 in the table; every record with --json."
)
JSON_HELP = "One record a line, as JSON (JSON Lines, for jq)."
ORDER_HELP = "oldest first (the default) or newest: the latest records at once (not with --live)."
ANNOTATIONS_HELP = (
    "--no-annotations reads records without annotations (lighter, faster pages): each says how many "
    "annotations and which classes instead."
)
TRIGGER_HELP = "Only this trigger's events and captures (repeatable, or comma-separated)."
TEXT_HELP = "Only frames this text was read on: part of the text is enough; case, spaces and marks do not count."
CASE_HELP = (
    "Only frames one of the workflow's Conditions found to be this case: 'Condition:True', "
    "'Condition 2:Long queue'."
)
INTERVAL_HELP = "Each bucket's length (1m, 15m, 1h, 1d). Default: the window in about 200 buckets."
SUMMARY_KIND_HELP = (
    "Only this kind counted: frame, event, capture or status (repeatable, or comma-separated)."
)
SUMMARY_CLASS_HELP = (
    "Only records with an annotation of this class - and only these classes counted (repeatable, or "
    "comma-separated)."
)
SUMMARY_JSON_HELP = "The summary as JSON: every bucket and the totals."
DOWNLOAD_HELP = "Save each capture's image into this directory."


def _list(values: list[str] | None) -> list[str] | None:
    out = [p.strip() for v in values or [] for p in v.split(",") if p.strip()]
    return out or None


def records(
    read: Callable[..., Iterator[LogRecord]], name: str, **kwargs: Any
) -> Iterator[LogRecord]:
    """The SDK's ``logs()`` with the CLI's lists split; an argument it refuses is the CLI's own error."""
    kwargs["kinds"] = _list(kwargs.get("kinds"))
    kwargs["classes"] = _list(kwargs.get("classes"))
    if "triggers" in kwargs:
        kwargs["triggers"] = _list(kwargs.get("triggers"))
    try:
        return read(name, **kwargs)
    except (ValueError, TypeError) as e:
        message = str(e).replace("until=", "--until").replace("since=", "--since")
        raise CliError(message, exit_code=ExitCode.INVALID, code="invalid_argument") from None


def summary(record: LogRecord) -> str:
    """One line of what a record holds."""
    if record.kind == "event" and record.event is not None:
        words = record.event.name or record.event.kind or "event"
        return f"{words}: {record.event.text}" if record.event.text else words
    if record.kind == "stats" and record.stats is not None:
        s = record.stats
        fps = f"{s.fps:g} fps" if s.fps is not None else "- fps"
        return f"{fps}, {s.frames or 0} frames, {s.detections or 0} detections"
    if record.kind == "status" and record.status is not None:
        return record.status.state + (f" ({record.status.reason})" if record.status.reason else "")
    if record.summary is not None:
        # Read without its annotations: what they hold, in the log's own figures.
        n = record.summary.annotations or 0
        held = ", ".join(record.summary.classes) or "nothing found"
        found = f"{held} ({n} annotation{'' if n == 1 else 's'})" if n else held
        if record.kind == "capture" and record.capture is not None:
            return f"{record.capture.file or 'image'} ({found})"
        return found
    counts: dict[str, int] = {}
    for a in record.annotations:
        counts[a.name] = counts.get(a.name, 0) + 1
    for t in record.tags:
        counts[t.name] = counts.get(t.name, 0) + 1
    found = ", ".join(f"{n} x{c}" if c > 1 else n for n, c in counts.items()) or "nothing found"
    if record.kind == "capture" and record.capture is not None:
        return f"{record.capture.file or 'image'} ({found})"
    return found


def _time(record: LogRecord) -> str:
    return record.time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] if record.time is not None else ""


def _save(record: LogRecord, download: Path | None) -> Path | None:
    if download is None or record.kind != "capture" or record.capture is None:
        return None
    try:
        return record.capture.download(download)
    except Exception as e:
        err_console.print(
            f"[yellow]capture {escape(str(record.capture.file))} not saved:[/yellow] {escape(str(e))}"
        )
        return None


#: A live row's columns: its time to the millisecond, its kind, its session (a stream's 16 hex).
_LIVE_ROW = "{time:<23}  {kind:<7}  {session:<16}  {record}"


def show_live(
    stream: Iterator[LogRecord],
    *,
    json_output: bool,
    limit: int | None,
    download: Path | None,
) -> None:
    """Print a live connection's records as they arrive - a row each (its header first), or a JSON line - and save
    captures when asked; Ctrl-C (or ``limit`` records) ends it, the connection closed."""
    if download is not None:
        download.mkdir(parents=True, exist_ok=True)
    if not json_output:
        console.print(
            _LIVE_ROW.format(time="time", kind="kind", session="session", record="record"),
            style="bold",
            highlight=False,
        )
    shown = 0
    try:
        for record in stream:
            saved = _save(record, download)
            if json_output:
                print_json_line(record.model_dump(mode="json"))
                if saved is not None:
                    err_console.print(f"saved {escape(str(saved))}")
            else:
                text = summary(record) + (f" -> {saved}" if saved is not None else "")
                console.print(
                    _LIVE_ROW.format(
                        time=_time(record),
                        kind=record.kind,
                        session=record.session or "",
                        record=text,
                    ),
                    # a record's words are text: a class named `car [parked]` is printed as it is, never as markup
                    markup=False,
                    highlight=False,
                    soft_wrap=True,
                )
            shown += 1
            if limit and shown >= limit:
                break
    except KeyboardInterrupt:
        err_console.print("[dim]live connection closed[/dim]")
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                close()


def show(
    stream: Iterator[LogRecord],
    *,
    title: str,
    json_output: bool,
    limit: int | None,
    download: Path | None,
    live: bool = False,
) -> None:
    """Print the records - a table, or a JSON line each as it comes - and save captures when asked. ``live``: each
    record printed as it arrives (:func:`show_live`)."""
    if live:
        show_live(stream, json_output=json_output, limit=limit, download=download)
        return
    cap = limit if limit is not None else (0 if json_output else TABLE_LIMIT)
    if download is not None:
        download.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    stopped = False
    for shown, record in enumerate(stream, start=1):
        # At the limit, stop with this record: reading the next would fetch a page only to say there is one.
        stopped = bool(cap) and shown >= cap
        saved = _save(record, download)
        if json_output:
            print_json_line(record.model_dump(mode="json"))
            if saved is not None:
                err_console.print(f"saved {escape(str(saved))}")
        else:
            rows.append(
                {
                    "time": _time(record),
                    "kind": record.kind,
                    "session": record.session or "",
                    "record": summary(record) + (f" -> {saved}" if saved is not None else ""),
                }
            )
        if stopped:
            break
    if json_output:
        return
    print_table(rows, columns=["time", "kind", "session", "record"], title=title, no_wrap=("time",))
    if stopped:
        console.print(
            f"[dim]The first {cap} records: --limit 0 for every one, or narrow --since.[/dim]"
        )


def live_option() -> Any:
    return typer.Option("--live", "--follow", "-f", help=LIVE_HELP)


def summary_of(read: Callable[..., LogSummary], name: str, **kwargs: Any) -> LogSummary:
    """The SDK's ``logs_summary()`` with the CLI's lists split; an argument it refuses is the CLI's own error."""
    for key in ("kinds", "classes", "triggers"):
        kwargs[key] = _list(kwargs.get(key))
    try:
        return read(name, **kwargs)
    except (ValueError, TypeError) as e:
        message = str(e).replace("until=", "--until").replace("since=", "--since")
        raise CliError(message, exit_code=ExitCode.INVALID, code="invalid_argument") from None


def _when(at: datetime | None) -> str:
    return at.strftime("%Y-%m-%d %H:%M UTC") if at is not None else "-"


def _top(counts: dict[str, int], n: int = 3) -> str:
    """A bucket's most frequent names, most first (``car 12, bus 3``)."""
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
    more = len(counts) - len(ranked)
    return ", ".join(f"{k} {v}" for k, v in ranked) + (f" +{more}" if more > 0 else "")


def show_summary(summary: LogSummary, *, title: str, json_output: bool) -> None:
    """Print a summary: a row a bucket (its start, every count, its top classes and triggers) and the totals - or
    the whole summary as JSON."""
    if json_output:
        print_json_line(summary.model_dump(mode="json"))
        return
    t = summary.totals
    if not any((t.frames, t.annotations, t.events, t.captures, t.status, t.classes, t.triggers)):
        console.print(
            f"[dim]Nothing logged from {_when(summary.since)} to {_when(summary.until)}.[/dim]"
        )
        if not summary.frames_logged:
            console.print(
                "[dim]This organization's plan logs no frames: frames are logged on paid plans.[/dim]"
            )
        return
    rows = [
        {
            "start": b.start.strftime("%Y-%m-%d %H:%M"),
            "frames": b.frames,
            "annotations": b.annotations,
            "events": b.events,
            "captures": b.captures,
            "status": b.status,
            "classes": _top(b.classes),
            "triggers": _top(b.triggers),
        }
        for b in summary.buckets
    ]
    # A column empty in every bucket says nothing: only what the window holds is shown.
    held = {
        "frames": t.frames,
        "annotations": t.annotations,
        "events": t.events,
        "captures": t.captures,
        "status": t.status,
        "classes": t.classes,
        "triggers": t.triggers,
    }
    print_table(
        rows,
        columns=["start", *(name for name, value in held.items() if value)],
        title=f"{title} - every {summary.interval}",
        no_wrap=("start",),
    )
    console.print(
        f"[bold]Totals[/bold]: {t.frames} frames, {t.annotations} annotations, {t.events} events, "
        f"{t.captures} captures, {t.status} status"
        + (f"; classes {escape(_top(t.classes, 8))}" if t.classes else "")
        + (f"; triggers {escape(_top(t.triggers, 8))}" if t.triggers else "")
    )
    if not summary.frames_logged:
        console.print(
            "[dim]This organization's plan logs no frames: frames are logged on paid plans.[/dim]"
        )
