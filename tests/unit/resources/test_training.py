"""Tests for ``pictograph.resources.training.Training``.

Coverage targets:
- ``create`` (wait=False) - pending TrainingRun returned immediately, body
  serialised correctly (names, pipeline, gpu_type, config).
- ``create`` (wait=True) - polls until terminal; raises on ``failed`` /
  ``cancelled`` with backend error message; raises ``PollTimeoutError``
  when deadline elapses.
- ``create`` - propagates 402 (PaymentRequiredError) with credit context,
  404 (dataset/export missing), 400 (export not completed).
- ``list`` and ``iter`` - pagination + filter forwarding.
- ``get`` - happy + 404.
- ``cancel`` - happy + terminal-status 400.
- ``wait_for_completion`` - argument validation, immediate-return when
  already terminal.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from pictograph._http.transport import Transport
from pictograph._internal.config import ClientConfig
from pictograph.exceptions import (
    ApiError,
    NotFoundError,
    PaymentRequiredError,
    PollTimeoutError,
    ValidationError,
)
from pictograph.models.training import TrainingRun
from pictograph.resources.training import Training

if TYPE_CHECKING:
    from pytest_httpx import HTTPXMock

BASE = "https://api.test.local"
KEY = "pk_live_test"


@pytest.fixture
def transport() -> Transport:
    config = ClientConfig(api_key=KEY, base_url=BASE, timeout=10.0, max_retries=0)  # type: ignore[arg-type]
    t = Transport(config, api_key=KEY)
    yield t
    t.close()


@pytest.fixture
def training(transport: Transport) -> Training:
    return Training(transport)


def _run_payload(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "run-uuid-1",
        "organization_id": "org-uuid",
        "name": "Swift Falcon",
        "dataset_id": "ds-uuid",
        "export_id": "exp-uuid",
        "model_id": None,
        "pipeline_type": "yolox",
        "gpu_type": "a10g",
        "status": "queued",
        "progress": 0,
        "current_epoch": 0,
        "total_epochs": 100,
        "metrics": {},
        "config": {"epochs": 100, "batch_size": 16},
        "eta_seconds": None,
        "training_time_seconds": None,
        "error_message": None,
        "started_at": None,
        "completed_at": None,
        "created_at": "2026-04-19T00:00:00Z",
        "created_by": "user-uuid",
    }
    base.update(overrides)
    return base


# ───────────── create - body serialisation ─────────────


def test_create_with_wait_false_returns_pending_run(
    httpx_mock: HTTPXMock, training: Training
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        json={"data": _run_payload(status="queued")},
    )
    run = training.create(
        "road-signs",
        "v1",
        pipeline_type="yolox",
        name="Swift Falcon",
        wait=False,
    )
    assert isinstance(run, TrainingRun)
    assert run.status == "queued"


def test_create_serialises_required_body_fields(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        json={"data": _run_payload()},
    )
    training.create(
        "road-signs",
        "v1",
        pipeline_type="yolox",
        name="Swift Falcon",
        wait=False,
    )
    sent = httpx_mock.get_request()
    assert sent is not None
    body = json.loads(sent.read())
    assert body["dataset"] == "road-signs"
    assert body["export"] == "v1"
    assert body["pipeline_type"] == "yolox"
    assert body["name"] == "Swift Falcon"
    # No GPU named: the recommended one, the cheapest the run fits (never a fixed A10G it may not fit).
    assert body["gpu_type"] == "auto"
    assert body["config"] == {}


def test_create_serialises_explicit_config_and_gpu(
    httpx_mock: HTTPXMock, training: Training
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        json={"data": _run_payload(gpu_type="h100")},
    )
    cfg = {"epochs": 200, "batch_size": 8, "learning_rate": 1e-4}
    training.create(
        "road-signs",
        "v1",
        pipeline_type="rfdetr_segmentation",
        name="Big Model",
        config=cfg,
        gpu_type="h100",
        wait=False,
    )
    body = json.loads(httpx_mock.get_request().read())  # type: ignore[union-attr]
    assert body["pipeline_type"] == "rfdetr_segmentation"
    assert body["gpu_type"] == "h100"
    assert body["config"] == cfg


# ───────────── create - wait + polling ─────────────


def test_create_with_wait_polls_until_completed(
    httpx_mock: HTTPXMock, training: Training, monkeypatch: pytest.MonkeyPatch
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        json={"data": _run_payload(status="queued")},
    )
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/training/run-uuid-1",
        json={"data": _run_payload(status="running", progress=50)},
    )
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/training/run-uuid-1",
        json={
            "data": _run_payload(
                status="completed",
                progress=100,
                model_id="model-uuid",
                metrics={"mAP": 0.85},
            ),
        },
    )
    sleeps: list[float] = []
    monkeypatch.setattr("pictograph.resources.training.time.sleep", lambda d: sleeps.append(d))
    run = training.create(
        "road-signs",
        "v1",
        pipeline_type="yolox",
        name="X",
        wait=True,
        poll_interval=2.0,
        timeout=600.0,
    )
    assert run.status == "completed"
    assert run.model_id == "model-uuid"
    assert run.metrics == {"mAP": 0.85}
    assert sleeps == [2.0]  # one sleep between running and completed


def test_create_with_wait_raises_apierror_on_failed_status(
    httpx_mock: HTTPXMock, training: Training, monkeypatch: pytest.MonkeyPatch
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        json={"data": _run_payload(status="queued")},
    )
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/training/run-uuid-1",
        json={
            "data": _run_payload(
                status="failed",
                error_message="CUDA out of memory at epoch 47",
            ),
        },
    )
    monkeypatch.setattr("pictograph.resources.training.time.sleep", lambda _: None)
    with pytest.raises(ApiError, match="CUDA out of memory"):
        training.create(
            "road-signs",
            "v1",
            pipeline_type="yolox",
            name="X",
            wait=True,
            poll_interval=0.1,
            timeout=10.0,
        )


def test_create_with_wait_raises_apierror_on_cancelled_status(
    httpx_mock: HTTPXMock, training: Training, monkeypatch: pytest.MonkeyPatch
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        json={"data": _run_payload(status="queued")},
    )
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/training/run-uuid-1",
        json={"data": _run_payload(status="cancelled")},
    )
    monkeypatch.setattr("pictograph.resources.training.time.sleep", lambda _: None)
    with pytest.raises(ApiError, match="cancelled"):
        training.create(
            "road-signs",
            "v1",
            pipeline_type="yolox",
            name="X",
            wait=True,
            poll_interval=0.1,
            timeout=10.0,
        )


def test_create_with_wait_polltimeout_when_deadline_elapses(
    httpx_mock: HTTPXMock, training: Training, monkeypatch: pytest.MonkeyPatch
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        json={"data": _run_payload(status="queued")},
    )
    for _ in range(3):
        httpx_mock.add_response(
            method="GET",
            url=f"{BASE}/api/v1/developer/training/run-uuid-1",
            json={"data": _run_payload(status="running", progress=10)},
        )
    times = iter([100.0, 100.0, 105.0, 110.0])  # deadline = 100 + 10 = 110
    monkeypatch.setattr("pictograph.resources.training.time.monotonic", lambda: next(times))
    monkeypatch.setattr("pictograph.resources.training.time.sleep", lambda _: None)
    with pytest.raises(PollTimeoutError, match="did not complete"):
        training.create(
            "road-signs",
            "v1",
            pipeline_type="yolox",
            name="X",
            wait=True,
            poll_interval=0.1,
            timeout=10.0,
        )


# ───────────── create - error propagation ─────────────


def test_create_404_dataset_not_found(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        status_code=404,
        json={"detail": "Dataset 'missing' not found"},
    )
    with pytest.raises(NotFoundError, match="Dataset"):
        training.create("missing", "v1", pipeline_type="yolox", name="X", wait=False)


def test_create_400_export_not_completed(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        status_code=400,
        json={"detail": "Export 'v1' must be completed before training (current status: pending)"},
    )
    with pytest.raises(ValidationError):
        training.create("road-signs", "v1", pipeline_type="yolox", name="X", wait=False)


def test_create_402_insufficient_credits_carries_credit_context(
    httpx_mock: HTTPXMock, training: Training
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        status_code=402,
        json={
            "detail": "Insufficient credits for training",
            "required": 2_000_000,  # µUSD ($2.00)
            "remaining": 500_000,  # µUSD ($0.50)
            "unit": "micro_usd",
            "block_reason": "insufficient_credits",
            "upgrade_url": "/settings?tab=billing",
        },
    )
    with pytest.raises(PaymentRequiredError) as exc:
        training.create("road-signs", "v1", pipeline_type="yolox", name="X", wait=False)
    assert exc.value.credit_cost == 2_000_000
    assert exc.value.credits_remaining == 500_000
    assert exc.value.unit == "micro_usd"
    assert exc.value.upgrade_url == "/settings?tab=billing"


# ───────────── list / iter ─────────────


def test_a_run_of_a_pipeline_newer_than_this_sdk_still_reads() -> None:
    """The platform adds pipelines between releases: an installed SDK lists such a run rather than failing on its name."""
    assert (
        TrainingRun.model_validate(_run_payload(pipeline_type="tomorrow")).pipeline_type
        == "tomorrow"
    )


def test_list_passes_filter_params(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="GET",
        url=(
            f"{BASE}/api/v1/developer/training/?limit=20&offset=5&dataset=road-signs&status=running"
        ),
        json={"data": [_run_payload(status="running")]},
    )
    runs = training.list(dataset="road-signs", status="running", limit=20, offset=5)
    assert len(runs) == 1
    assert runs[0].status == "running"


def test_list_omits_optional_params_when_none(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/training/?limit=50&offset=0",
        json={"data": []},
    )
    assert training.list() == []


def test_iter_paginates(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        url=f"{BASE}/api/v1/developer/training/?offset=0&limit=2",
        json={"data": [_run_payload(id="r1"), _run_payload(id="r2")]},
    )
    httpx_mock.add_response(
        url=f"{BASE}/api/v1/developer/training/?offset=2&limit=2",
        json={"data": [_run_payload(id="r3")]},
    )
    runs = list(training.iter(page_size=2))
    assert [r.id for r in runs] == ["r1", "r2", "r3"]


# ───────────── get / cancel ─────────────


def test_get_returns_typed_run(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/training/run-uuid-1",
        json={"data": _run_payload(progress=42)},
    )
    run = training.get(run="run-uuid-1")
    assert isinstance(run, TrainingRun)
    assert run.progress == 42


def test_get_404(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/training/missing",
        status_code=404,
        json={"detail": "Training run not found"},
    )
    with pytest.raises(NotFoundError):
        training.get(run="missing")


def test_cancel_returns_updated_run(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/run-uuid-1/cancel",
        json={"data": _run_payload(status="cancelled")},
    )
    run = training.cancel(run="run-uuid-1")
    assert run.status == "cancelled"


def test_get_by_name_hits_by_name_endpoint(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/training/Swift%20Falcon",
        json={"data": _run_payload(progress=7)},
    )
    assert training.get("Swift Falcon").progress == 7


def test_cancel_by_name_hits_by_name_endpoint(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/Swift%20Falcon/cancel",
        json={"data": _run_payload(status="cancelled")},
    )
    assert training.cancel("Swift Falcon").status == "cancelled"


def test_cancel_400_on_terminal_status(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/run-uuid-1/cancel",
        status_code=400,
        json={"detail": "Cannot cancel training run with status 'completed'"},
    )
    with pytest.raises(ValidationError):
        training.cancel(run="run-uuid-1")


def test_bulk_cancel_returns_typed(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/bulk-cancel",
        json={"data": {"succeeded": ["r1"], "not_found": ["r2"], "count": 1}},
    )
    result = training.bulk_cancel(["r1", "r2"])
    assert result.succeeded == ["r1"]
    assert result.not_found == ["r2"]
    assert result.count == 1
    body = httpx_mock.get_requests()[-1].read().decode()
    assert '"runs"' in body and "r1" in body and "r2" in body


# ───────────── wait_for_completion ─────────────


def test_wait_for_completion_argument_validation(training: Training) -> None:
    with pytest.raises(ValueError, match="poll_interval"):
        training.wait_for_completion("r", poll_interval=0.0)
    with pytest.raises(ValueError, match="poll_interval"):
        training.wait_for_completion("r", poll_interval=-1.0)
    with pytest.raises(ValueError, match="timeout"):
        training.wait_for_completion("r", timeout=0.0)


def test_wait_for_completion_returns_immediately_when_already_completed(
    httpx_mock: HTTPXMock, training: Training
) -> None:
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/training/r",
        json={"data": _run_payload(id="r", status="completed")},
    )
    sleeps: list[float] = []
    run = training.wait_for_completion("r", sleep=sleeps.append)
    assert run.status == "completed"
    assert sleeps == []


# ───────────── config accepts a config.json path ─────────────


def test_create_accepts_config_file_path_and_posts_it_whole(
    httpx_mock: HTTPXMock, training: Training, tmp_path: Any
) -> None:
    """A downloaded config.json is read, parsed, and sent verbatim as
    `config` - envelope and all. Unwrapping is the BACKEND's job (that is
    where the identity check lives), so the SDK must not pre-strip it."""
    doc = {
        "_pictograph": {"schema_version": 1, "pipeline": "yolox"},
        "config": {"epochs": 3, "batch_size": 2},
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(doc), encoding="utf-8")

    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        json={"data": _run_payload(status="queued")},
    )
    run = training.create(
        "road-signs",
        "v1",
        pipeline_type="yolox",
        name="Round Trip",
        config=cfg_path,
        wait=False,
    )
    assert run.status == "queued"
    body = json.loads(httpx_mock.get_requests()[0].content)
    assert body["config"] == doc


def test_create_accepts_config_path_as_str(
    httpx_mock: HTTPXMock, training: Training, tmp_path: Any
) -> None:
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"epochs": 7}), encoding="utf-8")
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        json={"data": _run_payload(status="queued")},
    )
    training.create(
        "road-signs", "v1", pipeline_type="yolox", name="R", config=str(cfg_path), wait=False
    )
    body = json.loads(httpx_mock.get_requests()[0].content)
    assert body["config"] == {"epochs": 7}


def test_create_config_file_must_hold_an_object(training: Training, tmp_path: Any) -> None:
    bad = tmp_path / "list.json"
    bad.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        training.create("road-signs", "v1", pipeline_type="yolox", name="R", config=bad, wait=False)


# ───────────── one GPU, always · what the prep left out ─────────────


def test_create_sends_no_gpu_count(httpx_mock: HTTPXMock, training: Training) -> None:
    """Multi-GPU training was removed (1.69.106): the developer route refuses the field
    (``extra="forbid"``), so the body must not carry it - not even the old default 1."""
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        json={"data": _run_payload()},
    )
    training.create("road-signs", "v1", pipeline_type="rfdetr_detection", name="n", wait=False)
    body = json.loads(httpx_mock.get_request().read())  # type: ignore[union-attr]
    assert "gpu_count" not in body


@pytest.mark.parametrize(
    "cls_path",
    ["pictograph.resources.training.Training", "pictograph.aio.resources.training.AsyncTraining"],
)
def test_create_has_no_gpu_count_parameter(cls_path: str) -> None:
    import importlib
    import inspect

    module, _, name = cls_path.rpartition(".")
    create = getattr(importlib.import_module(module), name).create
    assert "gpu_count" not in inspect.signature(create).parameters


def test_a_run_carries_what_its_prep_left_out(httpx_mock: HTTPXMock, training: Training) -> None:
    warning = {
        "code": "classes_not_trained",
        "message": "1 class left out of this model: 'pallet_bbox' has no polygons this model "
        "can train on. The model predicts only the classes it trained on.",
        "classes": [{"name": "pallet_bbox", "reason": "no_training_data", "val": 0, "test": 0}],
        "unit": "annotations",
    }
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/training/run-uuid-1",
        json={"data": _run_payload(warnings=[warning])},
    )
    run = training.get("run-uuid-1")
    assert run.warnings is not None and len(run.warnings) == 1
    assert run.warnings[0].code == "classes_not_trained"
    assert run.warnings[0].classes[0]["name"] == "pallet_bbox"
    assert run.warnings[0].unit == "annotations"


def test_a_run_with_nothing_left_out_has_no_warnings() -> None:
    run = TrainingRun.model_validate(_run_payload())
    assert run.warnings is None
    assert TrainingRun.model_validate(_run_payload(warnings=None)).warnings is None


# ───────────── quote (B533 #10) ─────────────


def _quote_payload(**overrides: Any) -> dict[str, Any]:
    """A quote shaped as ``POST /developer/training/quote`` answers (the backend's
    contract replay holds the real route to this model)."""
    base: dict[str, Any] = {
        "dataset_id": "ds-uuid",
        "dataset_name": "road-signs",
        "export_id": "exp-uuid",
        "export_name": "v1",
        "image_count": 120,
        "annotation_count": 860,
        "pipeline_type": "rfdetr_detection",
        "requested_gpu_type": "auto",
        "gpu_type": "a10g",
        "fits": True,
        "recommended_gpu_type": "a10g",
        "gpu_autoselect": {"version": 2, "requested": "auto", "resolved_gpu_type": "a10g"},
        "tiers": [
            {"gpu_type": "a10g", "total_mib": 23028, "fits": True, "micro_usd_per_minute": 36_667},
            {"gpu_type": "a100", "total_mib": 40960, "fits": True, "micro_usd_per_minute": 70_000},
            {"gpu_type": "h100", "total_mib": 81559, "fits": True, "micro_usd_per_minute": 131_667},
        ],
        "epochs": 12,
        "classes": ["stop", "yield"],
        "class_support": {
            "pipeline_type": "rfdetr_detection",
            "unit": "annotations",
            "trains_on": "bounding boxes or polygons",
            "split": "random",
            "images": 118,
            "export_images": 120,
            "classes": [
                {"name": "stop", "support": 500, "trainable": True},
                {"name": "yield", "support": 0, "trainable": False, "reason": "no_training_data"},
            ],
            "untrainable": ["yield"],
            "multi_tag_images": 0,
            "dataset": {
                "images": 118,
                "train_images": 82,
                "val_images": 23,
                "mean_megapixels": 2.071,
                "annotations_per_image": 7.29,
                "normal_train_images": None,
            },
        },
        "deleted_images": 2,
        "estimate": {
            "minutes": 24,
            "low_minutes": 15,
            "high_minutes": 39,
            "micro_usd_per_minute": 36_667,
            "total_micro_usd": 880_000,
            "basis": "data",
            "dataset": {
                "images": 118,
                "train_images": 82,
                "val_images": 23,
                "mean_megapixels": 2.071,
                "annotations_per_image": 7.29,
                "normal_train_images": None,
            },
            "note": "An estimate from this export's images and the run's settings: most runs like this one take 15-39 min.",
        },
        "balance": {
            "budget_remaining_micro_usd": 50_000_000,
            "required_to_start_micro_usd": 2_000_000,
            "covers_estimate": True,
        },
        "can_start": True,
        "blocking": [],
        "config": {"epochs": 12, "gpu_type": "a10g"},
    }
    base.update(overrides)
    return base


def test_quote_posts_the_create_body_without_a_name(
    httpx_mock: HTTPXMock, training: Training, tmp_path: Any
) -> None:
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"epochs": 12}), encoding="utf-8")
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/quote",
        json={"data": _quote_payload()},
    )
    quote = training.quote(
        "road-signs",
        "v1",
        pipeline_type="rfdetr_detection",
        config=cfg,
        gpu_type="auto",
        version_of="model-uuid",
    )
    body = json.loads(httpx_mock.get_requests()[0].content)
    assert body == {
        "dataset": "road-signs",
        "export": "v1",
        "pipeline_type": "rfdetr_detection",
        "gpu_type": "auto",
        "config": {"epochs": 12},
        "version_of": "model-uuid",
    }
    assert quote.gpu_type == "a10g" and quote.recommended_gpu_type == "a10g"
    assert quote.estimate.total_micro_usd == 880_000
    # THE estimate's range, its basis and the data it read (2026-12-03).
    assert (quote.estimate.low_minutes, quote.estimate.minutes, quote.estimate.high_minutes) == (
        15,
        24,
        39,
    )
    assert quote.estimate.basis == "data"
    assert quote.estimate.dataset is not None
    assert (quote.estimate.dataset.train_images, quote.estimate.dataset.val_images) == (82, 23)
    assert quote.estimate.dataset.mean_megapixels == 2.071
    assert quote.class_support is not None
    assert quote.class_support.dataset is not None and quote.class_support.dataset.images == 118
    assert quote.class_support.untrainable == ["yield"]
    assert quote.class_support.classes[1].reason == "no_training_data"
    assert [t.gpu_type for t in quote.tiers] == ["a10g", "a100", "h100"]
    assert quote.can_start and quote.blocking == []


def test_a_quote_from_a_server_before_the_range_still_parses(
    httpx_mock: HTTPXMock, training: Training
) -> None:
    payload = _quote_payload()
    payload["estimate"] = {
        "minutes": 24,
        "micro_usd_per_minute": 36_667,
        "total_micro_usd": 880_000,
        "note": "",
    }
    payload["class_support"].pop("dataset")
    httpx_mock.add_response(
        method="POST", url=f"{BASE}/api/v1/developer/training/quote", json={"data": payload}
    )
    quote = training.quote("road-signs", "v1", pipeline_type="rfdetr_detection")
    assert quote.estimate.minutes == 24
    assert quote.estimate.low_minutes is None and quote.estimate.dataset is None


def test_quote_and_create_send_the_same_plan(httpx_mock: HTTPXMock, training: Training) -> None:
    """One body builder: a quote is asked about exactly the run ``create`` starts."""
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/quote",
        json={"data": _quote_payload()},
    )
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/",
        json={"data": _run_payload()},
    )
    kwargs: dict[str, Any] = {
        "pipeline_type": "yolox",
        "config": {"epochs": 3},
        "gpu_type": "a100",
    }
    training.quote("road-signs", "v1", **kwargs)
    training.create("road-signs", "v1", name="n", wait=False, **kwargs)
    quote_body, create_body = (json.loads(r.content) for r in httpx_mock.get_requests())
    assert create_body.pop("name") == "n"
    assert quote_body == create_body


def test_quote_reports_why_a_run_cannot_start(httpx_mock: HTTPXMock, training: Training) -> None:
    blocked = [{"code": "insufficient_credits", "message": "needs $2.00"}]
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/quote",
        json={"data": _quote_payload(can_start=False, blocking=blocked, class_support=None)},
    )
    quote = training.quote("road-signs", "v1", pipeline_type="yolox")
    assert quote.can_start is False
    assert [b.code for b in quote.blocking] == ["insufficient_credits"]
    assert quote.class_support is None


def test_quote_raises_what_create_would(httpx_mock: HTTPXMock, training: Training) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/training/quote",
        status_code=400,
        json={"detail": "Export 'v1' must be completed before training (current status: pending)"},
    )
    with pytest.raises(ValidationError, match="must be completed"):
        training.quote("road-signs", "v1", pipeline_type="yolox")


def test_augmentation_profiles_reads_each_pipelines_profile(
    httpx_mock: HTTPXMock, training: Training
) -> None:
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/training/augmentation-profiles",
        json={
            "data": {
                "profiles": {
                    "yolox": {
                        "available_ops": ["flip"],
                        "default_ops": [{"op": "flip", "p": 0.5}],
                        "framework": [
                            {
                                "key": "mosaic_prob",
                                "default": 1.0,
                                "min": 0.0,
                                "max": 1.0,
                                "label": "Mosaic",
                                "step": 0.05,
                            }
                        ],
                        "note": "native",
                    }
                }
            }
        },
    )
    profiles = training.augmentation_profiles().profiles
    assert profiles["yolox"].available_ops == ["flip"]
    assert profiles["yolox"].framework[0].key == "mosaic_prob"
    assert profiles["yolox"].default_ops == [{"op": "flip", "p": 0.5}]
