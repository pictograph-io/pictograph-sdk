"""What an agent may spend, and how what it spent is kept."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from pictograph.mcp._money import Ledger, Plan, Purse, Started
from pictograph.mcp._say import count, lasting, listed, score, usd

DEC = dt.datetime(2026, 12, 22, 12, tzinfo=dt.timezone.utc).timestamp()
JAN = dt.datetime(2027, 1, 1, 0, 0, 1, tzinfo=dt.timezone.utc).timestamp()
USD = 1_000_000


class Clock:
    def __init__(self, at: float) -> None:
        self.at = at

    def __call__(self) -> float:
        return self.at


@pytest.fixture
def clock() -> Clock:
    return Clock(DEC)


@pytest.fixture
def ledger(tmp_path: Path, clock: Clock) -> Ledger:
    return Ledger(tmp_path / "mcp" / "spend.jsonl", clock)


def plan(micro: int = USD, most: int | None = None, **kw: object) -> Plan:
    return Plan(
        "Train street-nano", micro, most or micro, lambda: Started("run-1", "Started."), **kw
    )  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------------------ the ledger


def test_a_step_counts_at_the_most_it_may_cost_until_the_charge_is_known(ledger: Ledger) -> None:
    ledger.hold("org", "run-1", "Train street-nano", 2 * USD)
    assert ledger.spent("org") == 2 * USD
    ledger.settle("org", "run-1", 340_000)
    assert ledger.spent("org") == 340_000
    assert ledger.rows("org")["run-1"]["what"] == "Train street-nano"


def test_a_month_an_organization_and_a_dropped_step_are_apart(ledger: Ledger, clock: Clock) -> None:
    ledger.hold("org", "run-1", "a", USD)
    ledger.hold("other", "run-2", "b", USD)
    ledger.hold("org", "run-3", "c", USD)
    ledger.drop("org", "run-3")
    assert (ledger.spent("org"), ledger.spent("other")) == (USD, USD)
    clock.at = JAN
    assert ledger.spent("org") == 0


def test_a_deployment_still_running_goes_on_in_the_next_month_at_nothing(
    ledger: Ledger, clock: Clock
) -> None:
    ledger.hold("org", "d1", "Deploy gate", 4 * USD, kind="deployment")
    ledger.hold("org", "run-1", "Train street-nano", USD)
    clock.at = JAN
    rows = ledger.rows("org")
    assert set(rows) == {"d1"}  # a job is over by then, or its month paid for it
    assert (rows["d1"]["micro_usd"], ledger.spent("org")) == (0, 0)
    # it is charged for this month from its first second, not from when it was deployed
    assert rows["d1"]["since"] == JAN - 1
    ledger.settle("org", "d1", 200_000)
    assert ledger.spent("org") == 200_000


def test_two_servers_share_one_ledger_and_a_torn_line_loses_nothing_else(
    ledger: Ledger, tmp_path: Path, clock: Clock
) -> None:
    ledger.hold("org", "run-1", "a", USD)
    path = tmp_path / "mcp" / "spend.jsonl"
    path.write_text(path.read_text() + '{"at": 17, "org"\n[]\n')
    Ledger(path, clock).hold("org", "run-2", "b", USD)
    assert ledger.spent("org") == 2 * USD


# ------------------------------------------------------------------------------------------------------------ the verdict


def purse(ledger: Ledger, budget: int | None) -> Purse:
    return Purse(ledger, budget_micro_usd=budget)


def test_what_fits_the_budget_starts_without_asking(ledger: Ledger) -> None:
    assert purse(ledger, 5 * USD).judge("org", plan(USD, 5 * USD), can_ask=True).go


def test_the_most_it_may_cost_is_what_must_fit_not_what_it_should(ledger: Ledger) -> None:
    verdict = purse(ledger, 5 * USD).judge("org", plan(USD, 6 * USD), can_ask=True)
    assert not verdict.go
    assert verdict.ask == (
        "Train street-nano. Cost: about $1.00, seldom over $6.00. The agents' budget has $5.00 of $5.00 left this "
        "month. Start?"
    )


def test_steps_still_running_leave_less(ledger: Ledger) -> None:
    ledger.hold("org", "run-1", "a", 4 * USD)
    assert not purse(ledger, 5 * USD).judge("org", plan(2 * USD), can_ask=True).go
    ledger.settle("org", "run-1", USD)
    assert purse(ledger, 5 * USD).judge("org", plan(2 * USD), can_ask=True).go


def test_without_a_budget_every_paid_step_asks(ledger: Ledger) -> None:
    verdict = purse(ledger, None).judge("org", plan(360_000), can_ask=True)
    assert verdict.ask == "Train street-nano. Cost: about $0.36. Start?"


def test_a_client_that_cannot_ask_is_refused_with_the_price_and_the_way(ledger: Ledger) -> None:
    verdict = purse(ledger, None).judge("org", plan(360_000), can_ask=False)
    assert not verdict.go
    assert verdict.ask is None
    assert "about $0.36" in verdict.words
    assert "`pictograph mcp --budget 5`" in verdict.words
    ledger.hold("org", "x", "a", 9 * USD)
    over = purse(ledger, 10 * USD).judge("org", plan(4 * USD), can_ask=False)
    assert "--budget 20`" in over.words


def test_what_the_platform_would_refuse_is_said_not_asked(ledger: Ledger) -> None:
    verdict = purse(ledger, 50 * USD).judge(
        "org", plan(blocked="the wallet is empty."), can_ask=True
    )
    assert (verdict.go, verdict.ask, verdict.words) == (
        False,
        None,
        "Not started: the wallet is empty.",
    )


def test_a_plan_is_made_once_for_the_question_and_the_start_then_forgotten(
    ledger: Ledger,
) -> None:
    made: list[int] = []
    p = purse(ledger, None)

    def make() -> Plan:
        made.append(1)
        return plan()

    first = p.plan("train:a", make)
    assert p.plan("train:a", make) is first
    assert p.start("org", "train:a", first) == "Started."
    assert ledger.spent("org") == USD
    p.plan("train:a", make)
    assert len(made) == 2


def test_a_plan_nobody_answered_is_priced_again(ledger: Ledger) -> None:
    clock = Clock(0)
    p = Purse(ledger, budget_micro_usd=None, clock=clock)
    first = p.plan("a", plan)
    clock.at = 901
    assert p.plan("a", plan) is not first


def test_a_step_that_fails_to_start_costs_nothing(ledger: Ledger) -> None:
    def fail() -> Started:
        raise RuntimeError("no")

    p = purse(ledger, None)
    broken = Plan("x", USD, USD, fail)
    with pytest.raises(RuntimeError):
        p.start("org", "a", broken)
    assert ledger.spent("org") == 0


# ---------------------------------------------------------------------------------------------------------------- words


def test_money_time_and_counts_are_said_plainly() -> None:
    assert [usd(x) for x in (0, 1_000, 360_000, 12_400_000, 1_234_000_000)] == [
        "$0.00",
        "under $0.01",
        "$0.36",
        "$12.40",
        "$1,234.00",
    ]
    assert [lasting(x) for x in (0.42, 4.0, 1.5, 12.4, 89, 90, 1_080, 5_399, 7_200, 9_000)] == [
        "0.4 s",
        "4 s",
        "1.5 s",
        "12 s",
        "89 s",
        "2 min",
        "18 min",
        "90 min",
        "2 h",
        "2.5 h",
    ]
    assert [count(1, "image"), count(1_200, "image"), count(2, "box", "boxes")] == [
        "1 image",
        "1,200 images",
        "2 boxes",
    ]
    assert listed(["a", "b", "c"], most=2) == "a, b and 1 more"
    assert [score(x) for x in (0.7134, 1.0, None, "x")] == [".71", "1.00", None, None]
