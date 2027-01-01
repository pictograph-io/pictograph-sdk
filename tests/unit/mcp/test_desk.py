"""What one server knows (``_desk``): jobs by short names, work that outlasts a call, what paid steps really cost, and
this device itself."""

from __future__ import annotations

import datetime as dt
import threading
from contextvars import copy_context
from typing import Any

import pytest

from pictograph.exceptions import (
    AuthError,
    NotFoundError,
    PictographError,
    ServerError,
    ValidationError,
)
from pictograph.mcp import _device
from pictograph.mcp._desk import GoingError, ToldError, words_of
from pictograph.mcp._patience import patient, telling
from pictograph.models.credit import CreditLedgerEntry
from tests.unit.mcp.platform import JOB, ORG, answer, deployment, job, missing, workflow


def _charge(micro_usd: int, **names: Any) -> CreditLedgerEntry:
    return CreditLedgerEntry(
        id="c",
        operation="x",
        amount=-micro_usd,
        metadata=names,
        created_at=dt.datetime.now(dt.timezone.utc),
    )


# ------------------------------------------------------------------------------------------------------------- jobs


def test_a_job_is_found_by_its_short_name_by_a_server_that_never_saw_it(
    there: Any, desk: Any
) -> None:
    answer(there.jobs.list, [job()])
    answer(there.jobs.get, lambda i: job() if i == JOB else missing())
    for name in ("train-1a2b3c4d", "1a2b3c4d", " train-1a2b3c4d ", JOB):
        assert desk.job(name).id == JOB
    with pytest.raises(ToldError, match="No job is named 'train-ffffffff'"):
        desk.job("train-ffffffff")
    # a few letters are not a job's name: the first job that begins so may be another
    with pytest.raises(ToldError, match="No job is named '1a'"):
        desk.job("1a")


def test_work_that_outlasts_a_call_goes_on_and_is_done_once(desk: Any) -> None:
    desk.patience = 0.02
    begun, go_on = [], threading.Event()

    def work(say: Any) -> str:
        begun.append(1)
        say("Bringing the model here, 40%")
        go_on.wait(5)
        return "here"

    for _ in range(2):
        with pytest.raises(
            GoingError, match=r"Bringing the model here, 40%\. The work goes on by itself"
        ):
            desk.within("k", "Bringing the model here", work)
    # a call that may last waits for it all, and says meanwhile how far it is
    said: list[str] = []

    def tell(words: str) -> None:
        said.append(words)
        go_on.set()

    def lasting() -> str:
        patient.set(True)
        telling.set(tell)
        return str(desk.within("k", "Bringing the model here", work))

    assert copy_context().run(lasting) == "here"
    assert said[0] == "Bringing the model here, 40%"
    assert len(begun) == 1


def test_work_that_failed_says_why_once_and_can_be_tried_again(desk: Any) -> None:
    def fails(_say: Any) -> str:
        raise ValueError("no room")

    with pytest.raises(ValueError, match="no room"):
        desk.within("k", "Trying", fails)
    assert desk.within("k", "Trying", lambda _say: "here") == "here"


# ------------------------------------------------------------------------------------------------- what steps cost


@pytest.mark.parametrize(
    ("status", "charges", "spent"),
    [
        ("running", [(90, {"training_run_id": JOB})], 500),  # held at the most until it ends
        ("a-state-from-later", [], 500),  # which is not known to be an end
        ("completed", [(90, {"training_run_id": JOB}), (10, {"training_run_id": JOB})], 100),
        # a labeling job's deposit names no job; its true-up says the whole
        ("completed", [(0, {"job_id": JOB, "actual_micro_usd": 42}), (70, {})], 42),
        ("failed", [], 0),
        ("cancelled", [(60, {"training_run_id": JOB})], 60),  # what ran is paid for
        ("completed", [], 500),  # its charge has not come yet
    ],
)
def test_a_step_is_settled_at_what_was_charged(
    there: Any, desk: Any, status: str, charges: list[Any], spent: int
) -> None:
    desk.purse.ledger.hold(ORG, JOB, "Train yard", 500, likely=300)
    done = dt.datetime.now(dt.timezone.utc)
    answer(there.jobs.get, job(status=status, completed_at=done))
    answer(there.credits.history, [_charge(amount, **names) for amount, names in charges])
    desk.settle()
    assert desk.purse.ledger.spent(ORG) == spent


def test_a_charge_that_never_came_is_taken_as_what_was_likely(there: Any, desk: Any) -> None:
    desk.purse.ledger.hold(ORG, JOB, "Train yard", 500, likely=300)
    long_ago = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1)
    answer(there.jobs.get, job(status="completed", completed_at=long_ago))
    answer(there.credits.history, [])
    desk.settle()
    assert desk.purse.ledger.spent(ORG) == 300


@pytest.fixture
def clock(desk: Any) -> list[float]:
    """The ledger's time, moved by hand, from the middle of a month on: it counts by the month, and an hour from now can be the next one."""
    now = [dt.datetime(2026, 12, 15, 12, tzinfo=dt.timezone.utc).timestamp()]
    desk.purse.ledger._clock = lambda: now[0]
    return now


def test_a_deployment_that_failed_cost_what_it_was_charged(there: Any, desk: Any) -> None:
    desk.purse.ledger.hold(ORG, "d1", "Deploy gate", 3_990_000, kind="deployment")
    answer(there.deployments.get, deployment("gate", "failed"))
    answer(there.credits.history, [])
    desk.settle()
    assert desk.purse.ledger.rows(ORG)["d1"]["state"] == "settled"
    assert desk.purse.ledger.spent(ORG) == 0


@pytest.mark.parametrize("status", ["paused", "terminated"])
def test_a_deployment_that_stopped_is_settled_once_its_last_minutes_are_charged(
    there: Any, desk: Any, clock: list[float], status: str
) -> None:
    """The platform charges them 3 to 10 minutes later: closed at once, one that had run for minutes cost $0.00
    (2026-12-22, the first three tried live)."""
    hour = 3_600_000
    desk.purse.ledger.hold(ORG, "d1", "Deploy gate", hour, kind="deployment", likely=hour)
    answer(there.credits.history, [])
    answer(there.deployments.get, deployment("gate", status))
    clock[0] += 120
    desk.settle()
    row = desk.purse.ledger.rows(ORG)["d1"]
    assert (row["state"], row["micro_usd"]) == ("ending", 120_000), "at most the two minutes it ran"
    clock[0] += 300
    desk.settle()
    assert desk.purse.ledger.spent(ORG) == 120_000
    answer(there.credits.history, [_charge(95_000, deployment_id="d1")])
    clock[0] += 400
    desk.settle()
    row = desk.purse.ledger.rows(ORG)["d1"]
    assert (row["state"], row["micro_usd"]) == ("settled", 95_000)


def test_one_that_is_never_charged_is_waited_for_longer_and_one_woken_is_held_again(
    there: Any, desk: Any, clock: list[float]
) -> None:
    hour = 3_600_000
    desk.purse.ledger.hold(ORG, "d1", "Deploy gate", hour, kind="deployment", likely=hour)
    answer(there.credits.history, [])
    answer(there.deployments.get, deployment("gate", "paused"))
    desk.settle()
    clock[0] += 700
    desk.settle()
    assert desk.purse.ledger.rows(ORG)["d1"]["state"] == "ending"
    answer(there.deployments.get, deployment("gate"))  # somebody woke it in the app
    desk.settle()
    row = desk.purse.ledger.rows(ORG)["d1"]
    assert (row["state"], row["micro_usd"], row["what"]) == ("held", hour, "Deploy gate")
    answer(there.deployments.get, deployment("gate", "paused"))
    desk.settle()
    clock[0] += 2500
    desk.settle()
    assert desk.purse.ledger.rows(ORG)["d1"]["state"] == "settled"


@pytest.mark.parametrize("status", ["active", "a-state-from-later"])
def test_a_deployment_that_runs_is_held_at_its_hour_or_what_it_cost_past_that(
    there: Any, desk: Any, status: str
) -> None:
    """And so is one in a state this release does not know: it may be charged still."""
    desk.purse.ledger.hold(ORG, "d1", "Deploy gate", 3_990_000, kind="deployment")
    answer(there.deployments.get, deployment("gate", status))
    answer(there.credits.history, [_charge(120_000, deployment_id="d1")])
    desk.settle()
    assert desk.purse.ledger.spent(ORG) == 3_990_000
    answer(there.credits.history, [_charge(3_990_000, deployment_id="d1")] * 2)
    desk.settle()
    assert desk.purse.ledger.spent(ORG) == 7_980_000
    # deleted: it is over, at what it cost
    answer(there.deployments.get, missing)
    answer(there.workflows.list, [])
    desk.settle()
    row = desk.purse.ledger.rows(ORG)["d1"]
    assert (row["state"], row["micro_usd"]) == ("ending", 7_980_000)


def test_a_workflow_in_the_cloud_is_held_for_as_long_as_it_runs(there: Any, desk: Any) -> None:
    """Its endpoint is no deployment of its own: asked for as one, it would be closed at what it cost so far."""
    key = "endpoint-gate cam"
    desk.purse.ledger.hold(ORG, key, "Deploy gate cam", 3_990_000, kind="deployment")
    answer(there.deployments.get, missing)
    answer(there.workflows.list, [workflow("gate cam", {}, "cloud")])
    answer(there.credits.history, [_charge(120_000, deployment_id=key)])
    desk.settle()
    assert desk.purse.ledger.rows(ORG)[key]["state"] == "held"
    answer(there.workflows.list, [workflow("gate cam", {}, "cloud", "paused")])
    desk.settle()
    row = desk.purse.ledger.rows(ORG)[key]
    assert (row["state"], row["micro_usd"]) == ("ending", 120_000)


def test_nothing_held_asks_nothing_of_the_platform(desk: Any) -> None:
    desk.settle()  # the history was not told to answer: asking it would fail here


# --------------------------------------------------------------------------------------------------- errors, in words


def _field_error() -> PictographError:
    detail = [{"loc": ["body", "config", "epochs"], "msg": "at most 1000"}]
    return ValidationError("Request validation failed.", status_code=422, field_errors=detail)


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (NotFoundError("No dataset yrad.", status_code=404), "Fix: overview() lists the names"),
        (AuthError("Bad key.", status_code=401), "`pictograph login`"),
        (_field_error(), "config.epochs: at most 1000"),
        (ServerError("Down.", status_code=503), "Down."),
    ],
)
def test_an_error_is_said_with_what_an_agent_can_do(error: PictographError, said: str) -> None:
    words = words_of(error)
    assert said in words
    assert "client." not in words  # nothing written for Python


# ------------------------------------------------------------------------------------------------------- this device


def test_this_device_says_its_cameras_as_a_source_names_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pictograph.local import _doctor, _engine

    monkeypatch.setattr(_doctor, "cuda_present", lambda: False)
    monkeypatch.setattr(_engine, "find_engine", lambda: "engine")
    found = {"cameras": [{"index": 0, "name": "FaceTime"}, {"index": 1, "name": "Studio"}]}
    monkeypatch.setattr(_engine, "cameras", lambda _e: found)
    assert _device.device_rows() == [
        "This device runs models. Cameras: camera (FaceTime), camera:1 (Studio). A video file or rtsp://... works too."
    ]
    monkeypatch.setattr(_engine, "cameras", lambda _e: {**found, "access": "denied"})
    assert "macOS has not let this app use the camera" in _device.device_rows()[0]
    monkeypatch.setattr(_engine, "cameras", lambda _e: {"cameras": []})
    assert "has no camera" in _device.device_rows()[0]


def test_a_cuda_device_says_the_cameras_linux_has(monkeypatch: pytest.MonkeyPatch) -> None:
    from pictograph.local import _doctor, _engine

    monkeypatch.setattr(_doctor, "cuda_present", lambda: True)
    found = {"access": "authorized", "cameras": [{"index": 0, "name": "HD Pro Webcam C920"}]}
    monkeypatch.setattr(_engine, "v4l2_cameras", lambda: found)
    assert "Cameras: camera (HD Pro Webcam C920)." in _device.device_rows()[0]
    monkeypatch.setattr(_engine, "v4l2_cameras", lambda: {**found, "access": "denied"})
    assert "add them to the video group" in _device.device_rows()[0]


def test_a_device_that_cannot_run_a_model_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    from pictograph.local import _doctor, _engine

    def none() -> str:
        raise PictographError("The engine is not installed.", fix="Install it.")

    monkeypatch.setattr(_doctor, "cuda_present", lambda: False)
    monkeypatch.setattr(_engine, "find_engine", none)
    monkeypatch.setattr("platform.system", lambda: "Linux")
    assert _device.device_rows() == [
        "This device cannot run a model: The engine is not installed. Install it."
    ]
