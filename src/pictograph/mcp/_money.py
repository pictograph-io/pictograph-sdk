"""What an agent may spend: every paid step is priced first, and starts only inside the budget its person set or with
their yes.

- ``pictograph mcp --budget 10``: up to $10 a calendar month (UTC), for every agent on this device together. A step
  that fits starts; one that does not asks the person.
- With no budget, every paid step asks.
- A client that cannot ask its person is refused, with the price and what to do.

A step is held against the budget at the high end of its estimate from the moment it starts, and settled at what the
platform charged once it ends. The ledger is a file of lines only ever added to (``~/.pictograph/mcp/spend.jsonl``), so several
servers share it safely; it holds amounts, names and job ids, nothing else.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel

from pictograph.mcp._say import usd

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

#: How long a priced step waits for its yes.
PLAN_S = 900.0

T = TypeVar("T")


class Approval(BaseModel):
    """A person's yes to one paid step. Nothing to fill in: accepting is the answer."""


@dataclass(frozen=True)
class Plan:
    """A paid step, priced and ready to start."""

    what: str  # "Train street-nano: RF-DETR nano on 800 images, 20 epochs"
    micro_usd: int  # what it should cost
    most_micro_usd: int  # what it seldom passes: the high end of its estimate, which is no cap
    start: Callable[[], Started]
    unit: str = ""  # " an hour", for what has no end of its own
    blocked: str | None = None  # why the platform would refuse it

    @property
    def price(self) -> str:
        likely, most = usd(self.micro_usd), usd(self.most_micro_usd)
        return f"about {likely}{self.unit}{f', seldom over {most}' if most != likely else ''}"


@dataclass(frozen=True)
class Started:
    """A paid step under way: the id its charge will carry, and what to tell the agent. One that is over as soon as it
    has started says what it made (``answer``) and what it cost (``charged``, micro-USD)."""

    key: str
    text: str
    kind: str = "job"  # or "deployment", which is charged for as long as it runs
    answer: Any = None
    charged: int | None = None


@dataclass(frozen=True)
class Verdict:
    """What was decided of a plan: ``go``, or why not; ``ask``: the question to put to the person."""

    go: bool = False
    words: str = ""
    ask: str | None = None


class Ledger:
    """What the agents on this device have spent, by organization and month."""

    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self._path = path
        self._clock = clock
        self._lock = threading.Lock()

    def rows(self, org: str) -> dict[str, dict[str, Any]]:
        """This month's steps, each as it last stood, with when it began (``since``: this month). A deployment that
        still runs from an earlier month is one of them, at nothing until it is charged again."""
        month = _month(self._clock())
        out: dict[str, dict[str, Any]] = {}
        try:
            lines = self._path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return {}
        for line in lines:
            with contextlib.suppress(ValueError, KeyError, TypeError):
                row = json.loads(line)
                if row["org"] == org:
                    out[row["key"]] = {"since": row["at"], **out.get(row["key"], {}), **row}
        kept = {}
        for key, row in out.items():
            now = _month(row["at"]) == month
            runs_on = row.get("state") == "held" and row.get("kind") == "deployment"
            if row.get("state") == "dropped" or not (now or runs_on):
                continue
            since = max(row["since"], _month_start(self._clock()))
            kept[key] = {**row, "since": since, **({} if now else {"micro_usd": 0})}
        return kept

    def spent(self, org: str) -> int:
        """What this month's steps cost or, while they run, may cost."""
        return sum(int(r.get("micro_usd") or 0) for r in self.rows(org).values())

    def hold(
        self, org: str, key: str, what: str, micro_usd: int, *, kind: str = "job", likely: int = 0
    ) -> None:
        """A step begun: ``micro_usd`` is what is set aside for it, ``likely`` what it should cost."""
        self._add(org, key, state="held", micro_usd=micro_usd, what=what, kind=kind, likely=likely)

    def end(self, org: str, key: str, micro_usd: int) -> None:
        """A deployment that has stopped: ``micro_usd`` is the most it may have cost, until its last minutes are
        charged."""
        self._add(org, key, state="ending", micro_usd=micro_usd)

    def settle(self, org: str, key: str, micro_usd: int) -> None:
        self._add(org, key, state="settled", micro_usd=micro_usd)

    def drop(self, org: str, key: str) -> None:
        self._add(org, key, state="dropped", micro_usd=0)

    @property
    def now(self) -> float:
        return self._clock()

    def _add(self, org: str, key: str, **row: Any) -> None:
        line = json.dumps({"at": self._clock(), "org": org, "key": key, **row}) + "\n"
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as f:
                f.write(line)


def _month(at: float) -> str:
    return dt.datetime.fromtimestamp(at, dt.timezone.utc).strftime("%Y-%m")


def _month_start(at: float) -> float:
    now = dt.datetime.fromtimestamp(at, dt.timezone.utc)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()


class Purse:
    """The budget, the ledger it is kept in, and the plans waiting for a yes."""

    def __init__(
        self,
        ledger: Ledger,
        *,
        budget_micro_usd: int | None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ledger = ledger
        self.budget = budget_micro_usd
        self._clock = clock
        self._plans: dict[str, tuple[float, Plan]] = {}
        self._lock = threading.Lock()

    def plan(self, key: str, make: Callable[[], T]) -> Plan | T:
        """A step's plan: made once, and the same one for the question, its answer and the start. What needs no plan
        (``make`` answers something else) is answered as it is, and made again each time."""
        with self._lock:
            now = self._clock()
            self._plans = {k: v for k, v in self._plans.items() if now - v[0] < PLAN_S}
            kept = self._plans.get(key)
        if kept is not None:
            return kept[1]
        plan = make()
        if isinstance(plan, Plan):
            with self._lock:
                self._plans[key] = (self._clock(), plan)
        return plan

    def forget(self, key: str) -> None:
        with self._lock:
            self._plans.pop(key, None)

    def left(self, org: str) -> int | None:
        """What is left of the budget this month; None without one."""
        return None if self.budget is None else self.budget - self.ledger.spent(org)

    def judge(self, org: str, plan: Plan, *, can_ask: bool) -> Verdict:
        """Whether a plan may start, must be asked for, or may not."""
        if plan.blocked is not None:
            return Verdict(words=f"Not started: {plan.blocked}")
        left = self.left(org)
        if left is not None and plan.most_micro_usd <= left:
            return Verdict(go=True)
        why = ""
        if left is not None and self.budget is not None:
            why = f" The agents' budget has {usd(max(0, left))} of {usd(self.budget)} left this month."
        if can_ask:
            return Verdict(ask=f"{plan.what}. Cost: {plan.price}.{why} Start?")
        return Verdict(
            words=f"Not started. {plan.what}: {plan.price}.{why} This client cannot ask for a yes. The person can "
            f"allow spending with a budget: `pictograph mcp --budget {_budget_for(plan, self.budget, left)}`."
        )

    def start(self, org: str, key: str, plan: Plan) -> Any:
        """Start an approved plan, the high end of its estimate set aside; what to tell the agent of it."""
        started = plan.start()
        self.forget(key)
        self.ledger.hold(
            org,
            started.key,
            plan.what,
            plan.most_micro_usd,
            kind=started.kind,
            likely=plan.micro_usd,
        )
        if started.charged is not None:
            self.ledger.settle(org, started.key, started.charged)
        return started.text if started.answer is None else started.answer


def _budget_for(plan: Plan, budget: int | None, left: int | None) -> int:
    """A round budget, in dollars, that would let a plan start."""
    need = plan.most_micro_usd + (budget - left if budget is not None and left is not None else 0)
    for dollars in (5, 10, 20, 50, 100, 200, 500):
        if dollars * 1_000_000 >= need:
            return dollars
    return int(need / 1_000_000) + 1


__all__ = ["Approval", "Ledger", "Plan", "Purse", "Started", "Verdict"]
