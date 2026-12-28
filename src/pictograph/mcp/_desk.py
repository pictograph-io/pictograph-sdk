"""What one server holds between calls: the organization's client, this device's engine hub, the streams being watched,
the budget, and what the numbers and handles in its last answers stood for.

The tools (``_data``, ``_models``, ``_live``) are methods over a desk and know nothing of MCP: each answers words, or
words and pictures; a paid one answers a :class:`~pictograph.mcp._money.Plan`; one that cannot raises :class:`ToldError`.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from pictograph.exceptions import (
    AuthError,
    ConflictError,
    NetworkError,
    NotFoundError,
    PaymentRequiredError,
    PictographError,
    PollTimeoutError,
    ValidationError,
)
from pictograph.mcp._feed import word
from pictograph.mcp._money import Ledger, Purse
from pictograph.mcp._patience import LONGEST_S, patient, say
from pictograph.mcp._say import MICRO, listed

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from pictograph import Client
    from pictograph.local import Hub, LocalHome
    from pictograph.mcp._watch import Watch
    from pictograph.models.deployment import Deployment
    from pictograph.models.job import Job
    from pictograph.models.organization import Organization

#: Where an agent's ledger is kept, beside the SDK's own files.
HOME = Path("~/.pictograph/mcp").expanduser()
#: A job's kind, as its handle says it.
_HANDLES = {
    "training": "train",
    "auto_annotate": "label",
    "evaluation": "evaluate",
    "public_dataset_import": "import",
    "connector_import": "import",
    "video_extract": "video",
    "workflow_run": "run",
}
#: The states of a deployment that is no more.
GONE = frozenset({"terminated", "deleted"})
#: An endpoint that is not up: nothing of it runs, and nothing is charged. A status that came after this release is not
#: one of these: the endpoint may well be running, so it is never deleted for another, nor taken for stopped.
DOWN = GONE | {"draft", "failed", "paused"}
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
#: The end of a job's handle: its id's first eight characters.
_SHORT = re.compile(r"[0-9a-f]{8}")
#: How long one answer waits for work that takes a while (many clients give a call a minute).
PATIENCE_S = 40.0
#: How long after a deployment has stopped its last minutes are charged, at the latest.
CHARGED_S = 600.0
#: How long a snapshot of a dataset serves what is priced and made from it.
SNAPSHOT_S = 900.0
#: How far back a charge is looked for, in pages of a hundred.
PAGES = 5

T = TypeVar("T")


class ToldError(Exception):
    """Why something could not be done, in words an agent can act on."""


class GoingError(ToldError):
    """Something under way that one call did not see the end of: no fault, only not done yet."""


#: What an agent can do about an SDK error that brings no fix of its own: its class's is written for Python.
_FIXES: tuple[tuple[type[PictographError], str | None], ...] = (
    (
        NotFoundError,
        "overview() lists the names there are, exactly as they are written. dataset_create makes a new dataset.",
    ),
    (PaymentRequiredError, "The person can add credit in Pictograph: Settings, Usage."),
    (
        AuthError,
        "The person signs in again with `pictograph login`, then starts this server again.",
    ),
    (NetworkError, "Check the connection, then make the same call again."),
    (ValidationError, None),
    (ConflictError, None),
    (PollTimeoutError, None),
)


def words_of(e: PictographError) -> str:
    """An SDK error as one line or two: what went wrong, and what an agent can do about it."""
    fix = e.__dict__.get("fix") or next((f for kind, f in _FIXES if isinstance(e, kind)), e.fix)
    details = [
        f"{'.'.join(str(p) for p in d.get('loc', ()) if p != 'body')}: {d.get('msg')}"
        for d in getattr(e, "field_errors", ())[:3]
    ]
    said = [e.message, *(d for d in details if d not in e.message)]
    return "\n".join([*said, f"Fix: {fix}"] if fix and fix not in e.message else said)


class _Work:
    """Something that takes a while, on its own thread; ``doing`` says how far it is."""

    def __init__(self, work: Callable[[Callable[[str], None]], Any], doing: str) -> None:
        self.doing = doing
        self.done = threading.Event()
        self._answer: Any = None
        self._raised: BaseException | None = None
        self._work = work
        threading.Thread(target=self._run, name="pictograph-mcp-work", daemon=True).start()

    def _run(self) -> None:
        try:
            self._answer = self._work(self._say)
        except BaseException as e:
            self._raised = e
        finally:
            self.done.set()

    def _say(self, doing: str) -> None:
        self.doing = doing

    def answer(self) -> Any:
        if self._raised is not None:
            raise self._raised
        return self._answer


@dataclass
class _Snapshot:
    """An export made here: something can be priced on it, and made from it."""

    name: str
    at: float
    used: bool = False
    stale: bool = False
    reviewed: bool = False  # of the accepted images only


class Desk:
    """One server's state. ``client``: makes the platform's client, asked for only when a tool first needs it, so a
    server starts with no key and says how to sign in when one is needed. ``read_only``: nothing in the organization
    changes and nothing is spent."""

    def __init__(
        self,
        *,
        client: Callable[[], Client],
        home: LocalHome | None = None,
        budget_usd: float | None = None,
        ledger: Path | None = None,
        read_only: bool = False,
    ) -> None:
        self.read_only = read_only
        self._make_client = client
        self._client: Client | None = None
        self._org: Organization | None = None
        self._home = home
        self._hub: Hub | None = None
        self._lock = threading.RLock()
        self.watches: dict[str, Watch] = {}
        budget = None if budget_usd is None else round(budget_usd * MICRO)
        self.purse = Purse(Ledger(ledger or HOME / "spend.jsonl"), budget_micro_usd=budget)
        self._numbers: dict[tuple[str, ...], dict[str, int]] = {}
        self._locks: dict[tuple[str, ...], threading.Lock] = {}
        self._jobs: dict[str, str] = {}  # a handle's eight characters: the job's id
        self._datasets: dict[str, str] = {}  # a dataset's id: its name
        self._works: dict[str, _Work] = {}
        self._snapshots: dict[str, list[_Snapshot]] = {}
        self.patience = PATIENCE_S

    # ------------------------------------------------------------------------------------------------ the platform

    @property
    def client(self) -> Client:
        with self._lock:
            if self._client is None:
                self._client = self._make_client()
            return self._client

    @property
    def org(self) -> Organization:
        with self._lock:
            if self._org is None:
                self._org = self.client.organizations.me()
            return self._org

    def deployment(self, name: str) -> Deployment:
        """What is deployed by that name now. One that was deleted gave its name up: it is none, and so are several."""
        for found in self.client.deployments.list(name=name, limit=100):
            if found.name == name and found.status not in GONE:
                return found
        raise NotFoundError(f"Nothing is deployed as {name!r}.", status_code=404)

    def may_write(self, what: str) -> None:
        """Before anything a server that only reads must not do."""
        if self.read_only:
            raise ToldError(
                f"This server only reads: {what} changes the organization. The person can start it without --read-only."
            )

    # ------------------------------------------------------------------------------------------------- this device

    @property
    def home(self) -> LocalHome:
        with self._lock:
            if self._home is None:
                from pictograph.local import LocalHome

                self._home = LocalHome()
            return self._home

    @property
    def hub(self) -> Hub:
        """This server's own hub: the engines it starts are its children, and end with it."""
        with self._lock:
            if self._hub is None:
                from pictograph.local import Hub

                self._hub = Hub(self.home, client=lambda: self.client).start()
            return self._hub

    # ------------------------------------------------------------------------------------------------- the streams

    def watch(self, stream: str | None) -> Watch:
        """A stream by its name; with no name, the only one there is."""
        with self._lock:
            watches = dict(self.watches)
        if stream is not None:
            found = watches.get(stream) or next(
                (w for n, w in watches.items() if n.lower() == stream.lower()), None
            )
            if found is not None:
                return found
            known = f" Watching: {listed(watches)}." if watches else ""
            raise ToldError(
                f"No stream is named {stream!r}.{known} Start one with stream(name, source)."
            )
        going = [w for w in watches.values() if not w.over] or list(watches.values())
        if len(going) == 1:
            return going[0]
        if not going:
            raise ToldError("Nothing is being watched. Start with stream(name, source).")
        raise ToldError(f"Several streams are open; say which: {listed(w.name for w in going)}.")

    @staticmethod
    def places(watch: Watch, names: Iterable[str]) -> list[str]:
        """The lines and zones somebody names, as a feed writes them: ``line.gate``, or ``gate`` alone."""
        known = [word(p.label) for p in watch.places.by_id.values()]
        out: list[str] = []
        for name in names:
            asked = word(name).lower()
            found = [k for k in known if asked in (k.lower(), k.lower().partition(".")[2])]
            if not found:
                there = f"There is {listed(known)}." if known else f"{watch.name} counts none."
                raise ToldError(f"No line or zone is named {name!r}. {there}")
            out += found
        return out

    def keep(self, watch: Watch) -> None:
        with self._lock:
            old, self.watches[watch.name] = self.watches.get(watch.name), watch
        if old is not None and old is not watch:
            old.close()

    def drop(self, name: str) -> Watch | None:
        with self._lock:
            watch = self.watches.pop(name, None)
        if watch is not None:
            watch.close()
        return watch

    # --------------------------------------------------------------------------------------------------- the jobs

    def handle(self, kind: str, job_id: str) -> str:
        """A job as an agent names it: ``train-1a2b3c4d``. Any later server finds it by those eight."""
        self._jobs[job_id[:8]] = job_id
        return f"{_HANDLES.get(kind, kind.replace('_', '-'))}-{job_id[:8]}"

    def job(self, handle: str) -> Job:
        """A job by its handle (or its whole id)."""
        text = handle.strip()
        if _UUID.fullmatch(text):
            return self.client.jobs.get(text)
        short = text.rpartition("-")[2]
        if short not in self._jobs:
            rows = (
                self.client.jobs.list(status="all", page_size=100, max_total=1000)
                if _SHORT.fullmatch(short)
                else ()
            )
            for job in rows:
                if job.id.startswith(short):
                    self._jobs[short] = job.id
                    break
            else:
                raise ToldError(f"No job is named {handle!r}. jobs() lists them.")
        return self.client.jobs.get(self._jobs[short])

    def dataset_name(self, dataset_id: str | None) -> str | None:
        """The dataset a job works on, by name; None when it has none, or is gone."""
        if dataset_id and dataset_id not in self._datasets:
            with contextlib.suppress(PictographError):
                self._datasets[dataset_id] = self.client.datasets.get(dataset_id).name
        return self._datasets.get(dataset_id or "")

    def within(self, key: str, doing: str, work: Callable[[Callable[[str], None]], T]) -> T:
        """``work``'s answer. What takes longer than one call may goes on by itself: the agent is told how far it is,
        and the same call again goes on waiting for it. A call that may last (``_patience``) waits for it all."""
        with self._lock:
            going = self._works.get(key)
            if going is None:
                going = self._works[key] = _Work(work, doing)
        until = time.monotonic() + (LONGEST_S if patient.get() else self.patience)
        while not going.done.wait(max(0.0, min(0.5, until - time.monotonic()))):
            say(going.doing)
            if time.monotonic() >= until:
                raise GoingError(
                    f"{going.doing}. It goes on by itself: make the same call again to wait for it."
                )
        with self._lock:
            self._works.pop(key, None)
        answer: T = going.answer()
        return answer

    def is_doing(self, key: str) -> bool:
        """Whether :meth:`within` goes on with it, or has an answer nobody took yet."""
        with self._lock:
            return key in self._works

    def settle(self) -> None:
        """The ledger's steps that have ended, at what the platform charged for them. A charge names its job; a
        labeling job's true-up says the whole of it."""
        org, ledger = self.org.id, self.purse.ledger
        held = {k: r for k, r in ledger.rows(org).items() if r["state"] in ("held", "ending")}
        if not held:
            return
        oldest = dt.datetime.fromtimestamp(min(r["since"] for r in held.values()), dt.timezone.utc)
        charges: list[Any] = []
        for page in range(PAGES):
            entries = self.client.credits.history(limit=100, offset=100 * page)
            charges += entries
            if len(entries) < 100 or entries[-1].created_at < oldest - dt.timedelta(minutes=5):
                break
        for key, row in held.items():
            since = dt.datetime.fromtimestamp(row["since"] - 60, dt.timezone.utc)
            mine = [
                c for c in charges if key in (c.metadata or {}).values() and c.created_at >= since
            ]
            whole = next(
                (c.metadata["actual_micro_usd"] for c in mine if "actual_micro_usd" in c.metadata),
                None,
            )
            charged = int(whole) if whole is not None else -sum(c.amount for c in mine)
            if row.get("kind") == "deployment":
                last = max((c.created_at.timestamp() for c in mine), default=0.0)
                self._settle_deployment(org, key, row, charged, last)
            else:
                self._settle_job(org, key, row, charged if mine else None)

    def _settle_deployment(
        self, org: str, key: str, row: dict[str, Any], charged: int, last: float
    ) -> None:
        """What runs until it is stopped: held at what it has cost once that passes what was held. Once stopped, its
        last minutes are charged some minutes later: until then it is at most the time since its ``last`` charge."""
        ledger, held, an_hour = self.purse.ledger, int(row["micro_usd"]), int(row["likely"])
        try:
            status = self.client.deployments.get(key).status
        except NotFoundError:  # a workflow's endpoint is its workflow's
            ends = [w.endpoint for w in self.client.workflows.list() if w.endpoint is not None]
            status = next((e.status for e in ends if e.id == key), "terminated")
        ending = row["state"] == "ending"
        if status not in DOWN:
            if ending or charged > held:  # ending: somebody woke it
                most = max(charged, an_hour)
                ledger.hold(org, key, row["what"], most, kind="deployment", likely=an_hour)
        elif status == "failed":
            ledger.settle(org, key, charged)
        elif not ending:
            unpaid = an_hour * (ledger.now - max(row["at"], last)) / 3600
            ledger.end(org, key, charged + min(max(held - charged, 0), round(unpaid)))
        elif ledger.now - row["at"] > (CHARGED_S if charged else 4 * CHARGED_S):
            ledger.settle(org, key, charged)

    def _settle_job(self, org: str, key: str, row: dict[str, Any], charged: int | None) -> None:
        try:
            job = self.client.jobs.get(key)
        except NotFoundError:
            return
        if job.status not in ("completed", "failed", "cancelled"):
            return  # it goes on, or stands in a state this release does not know
        if charged is not None:
            self.purse.ledger.settle(org, key, charged)
        elif job.status != "completed":
            self.purse.ledger.drop(org, key)  # nothing is charged for what did not finish
        elif job.completed_at is not None and _ago(job.completed_at) > 600:
            self.purse.ledger.settle(org, key, int(row.get("likely") or 0))

    # ----------------------------------------------------------------------------------------------- the snapshots

    def snapshot(self, dataset: str, *, reviewed: bool = False) -> str:
        """The dataset's labels as they are, as an export: what a model was made from stays known. Free. One made here
        a little while ago serves again, unless one of these tools has changed the dataset since. ``reviewed``: only
        the images a review accepted."""
        kept = self._snapshots.setdefault(dataset, [])
        for s in reversed(kept):
            if s.reviewed == reviewed and not s.stale and time.monotonic() - s.at < SNAPSHOT_S:
                return s.name
        if reviewed and not self.client.datasets.insights(dataset).status_counts.complete:
            raise ToldError(
                f"No image of {dataset} is accepted yet: review({dataset!r}, [...], verdict='accept') does that."
            )
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
        only: dict[str, Any] = {"status_filter": "complete"} if reviewed else {}

        def make(_say: Callable[[str], None]) -> str:
            begun = time.monotonic()
            # an export's name is at most 100 characters
            name = f"{dataset[:70]}-{'reviewed-' if reviewed else ''}{stamp}"
            made = self.client.exports.create(dataset, name=name, wait=False, **only)
            self.client.exports.wait_for_completion(dataset, made.name, poll_interval=1.0)
            kept.append(_Snapshot(made.name, begun, reviewed=reviewed))
            return made.name

        return self.within(f"export:{dataset}:{reviewed}", f"Taking a snapshot of {dataset}", make)

    def changed(self, dataset: str) -> None:
        """A tool has changed this dataset: its snapshots are of what it was."""
        for snapshot in self._snapshots.get(dataset, ()):
            snapshot.stale = True

    def made_from(self, dataset: str, name: str) -> None:
        """Something was made from this snapshot: it stays."""
        for snapshot in self._snapshots.get(dataset, ()):
            snapshot.used = snapshot.used or snapshot.name == name

    def _tidy(self) -> None:
        """The snapshots that only priced something, deleted."""
        spare = [(d, s.name) for d, kept in self._snapshots.items() for s in kept if not s.used]
        self._snapshots.clear()
        for dataset, name in spare:
            with contextlib.suppress(PictographError):
                self.client.exports.delete(dataset, name)

    # ------------------------------------------------------------------------------------------------- the numbers

    def number(self, of: tuple[str, ...], things: Iterable[str]) -> list[int]:
        """The number of each image of a dataset, or of each annotation of an image: its own from the first time it is
        shown, and never another's. An agent asks for several things at once, and a number it read must not have come to
        mean something else."""
        with self._lock:
            known = self._numbers.setdefault(of, {})
            return [known.setdefault(thing, len(known) + 1) for thing in things]

    def numbered(self, of: tuple[str, ...], number: int) -> str | None:
        """What was shown with that number."""
        with self._lock:
            known = list(self._numbers.get(of, ()))
        return known[number - 1] if 0 < number <= len(known) else None

    def images(self, dataset: str, named: list[str]) -> list[str]:
        """Images by their path, or by the number they were shown with."""
        out = []
        for name in named:
            number = name.strip().removeprefix("#")
            path = self.numbered((dataset,), int(number)) if number.isdecimal() else name
            if path is None:
                raise ToldError(
                    f"No image of {dataset} was shown as number {number}. dataset_look({dataset!r}) numbers them, or "
                    "name images by their path."
                )
            out.append(path)
        return out

    # -------------------------------------------------------------------------------------------- one change at a time

    def alone(self, of: tuple[str, ...]) -> threading.Lock:
        """Held while something is read, changed and written back as a whole: of two at once, one would be lost."""
        with self._lock:
            return self._locks.setdefault(of, threading.Lock())

    def with_classes(self, dataset: str, wanted: Iterable[tuple[str, str]]) -> None:
        """The dataset, with these classes (a name, a type) too: a label of a class it lacks would be stored and never
        shown. Its classes are read again here, so one that somebody has just added stays."""
        with self.alone((dataset,)):
            have = self.client.datasets.get(dataset).classes
            names = {c.name for c in have}
            new = [{"name": n, "type": t} for n, t in dict.fromkeys(wanted) if n not in names]
            if new:
                self.client.datasets.update(dataset, classes=[*have, *new])

    def close(self) -> None:
        """Every stream ended and every engine with it."""
        with self._lock:
            names, hub = list(self.watches), self._hub
        for name in names:
            self.drop(name)
        if hub is not None:
            hub.close()
            self._hub = None
        self._tidy()


def _ago(at: dt.datetime) -> float:
    return (dt.datetime.now(dt.timezone.utc) - at).total_seconds()


def attempt(ask: Callable[[], Any], what: str) -> tuple[Any, str | None]:
    """Part of an answer that may fail alone: its value, or why there is none."""
    try:
        return ask(), None
    except PictographError as e:
        return None, f"{what} could not be read: {e.message}"


__all__ = ["HOME", "Desk", "GoingError", "ToldError", "attempt", "words_of"]
