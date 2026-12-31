"""Tests for ``pictograph.resources.model_evaluations.ModelEvaluations``.

Coverage:
- ``create`` sends the right body + parses the pending row.
- ``get`` parses a completed evaluation with full metrics + confusion matrix.
- ``list`` / ``cancel`` round-trips.
- ``wait_for_completion`` polls to completed; raises ``ApiError`` on failed /
  cancelled; raises ``PollTimeoutError`` on deadline; validates its args.
- ``evaluate`` (create + wait) one-call path.
"""

from __future__ import annotations

import json as _json
from typing import TYPE_CHECKING, Any

import pytest

from pictograph._http.transport import Transport
from pictograph._internal.config import ClientConfig
from pictograph.exceptions import ApiError, PollTimeoutError
from pictograph.models.evaluation import ModelEvaluation
from pictograph.resources.model_evaluations import ModelEvaluations

if TYPE_CHECKING:
    from pytest_httpx import HTTPXMock

BASE = "https://api.test.local"
KEY = "pk_live_test"
EVAL_ID = "eval-uuid-1"


@pytest.fixture
def transport() -> Transport:
    config = ClientConfig(api_key=KEY, base_url=BASE, timeout=10.0, max_retries=0)  # type: ignore[arg-type]
    t = Transport(config, api_key=KEY)
    yield t
    t.close()


@pytest.fixture
def evals(transport: Transport) -> ModelEvaluations:
    return ModelEvaluations(transport)


def _payload(status: str = "pending", **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": EVAL_ID,
        "organization_id": "org-1",
        "model_id": "model-1",
        "project_id": "proj-1",
        "export_id": "exp-1",
        "status": status,
        "progress": 100 if status == "completed" else 0,
        "iou_threshold": 0.5,
        "confidence_threshold": 0.5,
        "total_images": 10,
        "evaluated_images": 10 if status == "completed" else 0,
        "failed_images": 0,
        "created_at": "2026-01-01T00:00:00Z",
    }
    if status == "completed":
        base.update(
            overall_metrics={
                "tp": 8,
                "fp": 1,
                "fn": 2,
                "precision": 0.888,
                "recall": 0.8,
                "f1": 0.842,
                "macro_f1": 0.75,
            },
            per_class_metrics=[
                {
                    "class_name": "cat",
                    "tp": 8,
                    "fp": 1,
                    "fn": 2,
                    "support": 10,
                    "precision": 0.888,
                    "recall": 0.8,
                    "f1": 0.842,
                },
            ],
            confusion_matrix={
                "iou_threshold": 0.5,
                "labels": ["cat", "__background__"],
                "grid": [[8, 2], [1, 0]],
            },
            worst_images=[
                {
                    "image_id": "img-1",
                    "filename": "a.jpg",
                    "virtual_directory_path": "/",
                    "tp": 1,
                    "fp": 1,
                    "fn": 1,
                    "gt_count": 2,
                    "pred_count": 2,
                },
            ],
            best_images=[
                {
                    "image_id": "img-2",
                    "filename": "b.jpg",
                    "virtual_directory_path": "/",
                    "tp": 5,
                    "fp": 0,
                    "fn": 0,
                    "gt_count": 5,
                    "pred_count": 5,
                    "predictions": [
                        {
                            "name": "cat",
                            "type": "bbox",
                            "bounding_box": {"x": 1, "y": 2, "w": 3, "h": 4},
                            "confidence": 0.97,
                        },
                    ],
                    "ground_truth": [
                        {
                            "name": "cat",
                            "type": "bbox",
                            "bounding_box": {"x": 1, "y": 2, "w": 3, "h": 4},
                        },
                    ],
                },
            ],
        )
    base.update(overrides)
    return base


# ── create ──


def test_create_sends_body_and_returns_pending(
    httpx_mock: HTTPXMock, evals: ModelEvaluations
) -> None:
    httpx_mock.add_response(
        method="POST", json={"success": True, "evaluation": _payload("pending")}
    )
    result = evals.create(
        "abcdef01-2345-6789-abcd-ef0123456789",
        dataset="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        export="ee111111-2222-3333-4444-555555555555",
        iou_threshold=0.4,
        confidence_threshold=0.25,
    )
    assert isinstance(result, ModelEvaluation)
    assert result.status == "pending"
    sent = httpx_mock.get_request()
    assert sent is not None
    body = _json.loads(sent.read())
    assert body == {
        "model": "abcdef01-2345-6789-abcd-ef0123456789",
        "dataset": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        "export": "ee111111-2222-3333-4444-555555555555",
        "iou_threshold": 0.4,
        "confidence_threshold": 0.25,
    }


def test_create_sends_the_precision_and_gpu_only_when_chosen(
    httpx_mock: HTTPXMock, evals: ModelEvaluations
) -> None:
    """Unchosen, the server's defaults (fp32 on a T4) - and an SDK never sends a key a server from before
    1.69.189 would refuse (the developer API's create forbids unknown keys)."""
    built = {
        "state": "building",
        "models": [{"model_id": "model-1", "precision": "fp16", "state": "building"}],
    }
    httpx_mock.add_response(
        method="POST",
        json={
            "evaluation": _payload(
                "pending", precision="fp16", gpu_type="l4", version_id="v-1", engine_build=built
            )
        },
    )
    httpx_mock.add_response(method="POST", json={"evaluation": _payload("running")})
    ev = evals.create("m", dataset="d", export="e", precision="fp16", gpu="l4")
    assert (ev.precision, ev.gpu_type, ev.version_id) == ("fp16", "l4", "v-1")
    assert ev.engine_build == built
    evals.create("m", dataset="d", export="e")
    first, second = httpx_mock.get_requests()
    assert _json.loads(first.read())["precision"] == "fp16"
    assert _json.loads(first.read())["gpu"] == "l4"
    assert "precision" not in _json.loads(second.read()) and "gpu" not in _json.loads(second.read())


def test_an_evaluation_from_before_prt_reads_as_fp32_on_a_t4(
    httpx_mock: HTTPXMock, evals: ModelEvaluations
) -> None:
    httpx_mock.add_response(method="GET", json={"evaluation": _payload("completed")})
    ev = evals.get(EVAL_ID)
    assert (ev.precision, ev.gpu_type, ev.version_id, ev.engine_build) == ("fp32", "t4", None, None)


def test_compute_options_lists_what_an_evaluation_may_run_on(
    httpx_mock: HTTPXMock, evals: ModelEvaluations
) -> None:
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/model-evaluations/compute-options",
        json={
            "success": True,
            "gpus": [
                {
                    "gpu": "t4",
                    "label": "T4 GPU",
                    "vram_gb": 16,
                    "description": "16 GB VRAM",
                    "cost_per_hour_micro_usd": 1_180_000,
                },
                {
                    "gpu": "l4",
                    "label": "L4 GPU",
                    "vram_gb": 24,
                    "description": "24 GB VRAM",
                    "cost_per_hour_micro_usd": 1_600_000,
                },
            ],
            "precisions": [
                {"precision": "fp32", "label": "FP32"},
                {"precision": "fp16", "label": "FP16"},
            ],
            "default": {"gpu": "t4", "precision": "fp32"},
        },
    )
    opts = evals.compute_options()
    assert [g.gpu for g in opts.gpus] == ["t4", "l4"] and opts.gpus[1].vram_gb == 24
    assert [p.precision for p in opts.precisions] == ["fp32", "fp16"]
    assert (opts.default.gpu, opts.default.precision) == ("t4", "fp32")


def test_evaluate_passes_the_precision_and_gpu_through(
    httpx_mock: HTTPXMock, evals: ModelEvaluations
) -> None:
    httpx_mock.add_response(method="POST", json={"evaluation": _payload("pending")})
    httpx_mock.add_response(method="GET", json={"evaluation": _payload("completed")})
    evals.evaluate("m", dataset="d", export="e", precision="fp16", gpu="l4", poll_interval=0.01)
    body = _json.loads(httpx_mock.get_requests()[0].read())
    assert (body["precision"], body["gpu"]) == ("fp16", "l4")


# ── get ──


def test_get_parses_full_metrics(httpx_mock: HTTPXMock, evals: ModelEvaluations) -> None:
    httpx_mock.add_response(
        method="GET", json={"success": True, "evaluation": _payload("completed")}
    )
    ev = evals.get(EVAL_ID)
    assert ev.status == "completed"
    assert ev.overall_metrics is not None and ev.overall_metrics.f1 == 0.842
    assert ev.per_class_metrics is not None and ev.per_class_metrics[0].class_name == "cat"
    assert ev.confusion_matrix is not None and ev.confusion_matrix.labels[-1] == "__background__"
    assert ev.confusion_matrix.grid == [[8, 2], [1, 0]]
    assert ev.worst_images is not None and ev.worst_images[0].fp == 1
    # B453 S4: best_images parses (perfect image - 0 fp/fn, most tp) + carries
    # the model's predictions + ground-truth overlay sets.
    assert ev.best_images is not None and ev.best_images[0].fp == 0
    assert ev.best_images[0].tp == 5 and ev.best_images[0].filename == "b.jpg"
    assert (
        ev.best_images[0].predictions is not None
        and ev.best_images[0].predictions[0]["name"] == "cat"
    )
    assert ev.best_images[0].ground_truth is not None and len(ev.best_images[0].ground_truth) == 1


# ── report (export JSON) ──


def test_report_returns_curated_dict(httpx_mock: HTTPXMock, evals: ModelEvaluations) -> None:
    report = {
        "schema_version": "1.0",
        "generated_at": "2026-01-02T00:00:00Z",
        "model": {"id": "model-1", "name": "Swift Falcon", "type": "object_detection"},
        "metrics": {"overall": {"f1": 0.842}},
        "images": {"best": [], "worst": []},
        "warnings": [],
    }
    httpx_mock.add_response(method="GET", json={"success": True, "report": report})
    out = evals.report(EVAL_ID)
    assert out["schema_version"] == "1.0"
    assert out["model"]["name"] == "Swift Falcon"
    sent = httpx_mock.get_request()
    assert sent is not None and str(sent.url).endswith(f"/{EVAL_ID}/export")


# ── list / cancel ──


def test_list_round_trip(httpx_mock: HTTPXMock, evals: ModelEvaluations) -> None:
    httpx_mock.add_response(
        method="GET",
        json={"success": True, "evaluations": [_payload("completed"), _payload("running")]},
    )
    rows = evals.list(model="abcdef01-2345-6789-abcd-ef0123456789", limit=25)
    assert len(rows) == 2 and all(isinstance(r, ModelEvaluation) for r in rows)
    sent = httpx_mock.get_request()
    assert sent is not None and "model=abcdef01-2345-6789-abcd-ef0123456789" in str(sent.url)


def test_cancel_round_trip(httpx_mock: HTTPXMock, evals: ModelEvaluations) -> None:
    httpx_mock.add_response(
        method="POST", json={"success": True, "evaluation": _payload("cancelled")}
    )
    ev = evals.cancel(EVAL_ID)
    assert ev.status == "cancelled"


# ── wait_for_completion ──


def test_wait_polls_until_completed(httpx_mock: HTTPXMock, evals: ModelEvaluations) -> None:
    httpx_mock.add_response(method="GET", json={"evaluation": _payload("running")})
    httpx_mock.add_response(method="GET", json={"evaluation": _payload("completed")})
    ev = evals.wait_for_completion(EVAL_ID, poll_interval=0.01, sleep=lambda _s: None)
    assert ev.status == "completed" and ev.overall_metrics is not None


def test_wait_raises_on_failed(httpx_mock: HTTPXMock, evals: ModelEvaluations) -> None:
    httpx_mock.add_response(
        method="GET", json={"evaluation": _payload("failed", error_message="boom")}
    )
    with pytest.raises(ApiError, match="boom"):
        evals.wait_for_completion(EVAL_ID, sleep=lambda _s: None)


def test_wait_raises_polltimeout(httpx_mock: HTTPXMock, evals: ModelEvaluations) -> None:
    # Never terminal + an immediately-elapsed deadline → PollTimeoutError.
    httpx_mock.add_response(method="GET", json={"evaluation": _payload("running")})
    with pytest.raises(PollTimeoutError):
        evals.wait_for_completion(EVAL_ID, poll_interval=10, timeout=0.0001, sleep=lambda _s: None)


@pytest.mark.parametrize("kwargs", [{"poll_interval": 0}, {"timeout": 0}, {"poll_interval": -1}])
def test_wait_validates_args(evals: ModelEvaluations, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        evals.wait_for_completion(EVAL_ID, **kwargs)


# ── evaluate (create + wait) ──


def test_evaluate_one_call(httpx_mock: HTTPXMock, evals: ModelEvaluations) -> None:
    httpx_mock.add_response(method="POST", json={"evaluation": _payload("pending")})
    httpx_mock.add_response(method="GET", json={"evaluation": _payload("completed")})
    ev = evals.evaluate(
        "abcdef01-2345-6789-abcd-ef0123456789",
        dataset="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        export="ee111111-2222-3333-4444-555555555555",
        poll_interval=0.01,
    )
    assert ev.status == "completed" and ev.overall_metrics is not None


# ── an anomaly model's evaluation (ROADMAP Program N, N6) ──

_ANOMALY_METRICS = {
    "assignment": {
        "normal_tags": ["normal"],
        "anomalous_tags": ["anomalous"],
        "mask_classes": ["defect"],
    },
    "image": {
        "n_images": 4,
        "n_normal": 2,
        "n_anomalous": 2,
        "auroc": 0.75,
        "average_precision": 0.833333,
        "confidence": 0.5,
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "tn": 1,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "accuracy": 0.5,
        "best_f1": 0.8,
        "best_f1_confidence": 0.25,
        "roc_curve": [{"fpr": 0.0, "tpr": 0.0}, {"fpr": 0.5, "tpr": 0.5}, {"fpr": 1.0, "tpr": 1.0}],
        "pr_curve": [{"recall": 0.0, "precision": 1.0}, {"recall": 1.0, "precision": 0.5}],
        "score_histogram": {"edges": [0.0, 0.5, 1.0], "normal": [1, 1], "anomalous": [1, 1]},
    },
    "by_tag": [
        {
            "tag": "crack",
            "n_anomalous": 1,
            "n_normal": 2,
            "negatives": "all",
            "auroc": 1.0,
            "recall": 1.0,
            "false_alarm_rate": 0.5,
        },
        {
            "tag": "bottle",
            "n_anomalous": 1,
            "n_normal": 1,
            "negatives": "tag",
            "auroc": 0.0,
            "recall": 0.0,
            "false_alarm_rate": 1.0,
        },
    ],
    "pixel": {
        "n_images": 3,
        "n_pixels": 300,
        "anomalous_pixels": 50,
        "regions": 4,
        "auroc": 0.9,
        "average_precision": 0.7,
        "aupro": 0.81,
        "aupro_fpr_limit": 0.3,
        "confidence": 0.5,
        "precision": 0.5,
        "recall": 1.0,
        "f1": 0.666667,
        "iou": 0.5,
    },
    "excluded": {"unassigned": 1, "ambiguous": 1},
}


def test_create_sends_an_anomaly_assignment_only_when_given(
    httpx_mock: HTTPXMock, evals: ModelEvaluations
) -> None:
    """Unnamed, the server's defaults (the model's normal tag, 'anomalous', its anomaly label) - and an SDK
    never sends a key a server without anomaly evaluation would refuse."""
    for _ in range(3):
        httpx_mock.add_response(method="POST", json={"evaluation": _payload("pending")})
    httpx_mock.add_response(method="GET", json={"evaluation": _payload("completed")})
    evals.create(
        "m",
        dataset="d",
        export="e",
        normal_tags=["good"],
        anomalous_tags=("crack", "dent"),
        mask_classes=("defect", "dent"),
    )
    evals.create("m", dataset="d", export="e")
    evals.evaluate(
        "m", dataset="d", export="e", anomalous_tags=["crack"], mask_classes=[], poll_interval=0.01
    )
    first, second, third, _ = httpx_mock.get_requests()
    body = _json.loads(first.read())
    assert (body["normal_tags"], body["anomalous_tags"], body["mask_classes"]) == (
        ["good"],
        ["crack", "dent"],
        ["defect", "dent"],
    )
    assert not {"normal_tags", "anomalous_tags", "mask_classes"} & set(_json.loads(second.read()))
    third_body = _json.loads(third.read())
    # An empty list is sent: it scores no pixels (unlike None, the server's default).
    assert third_body["anomalous_tags"] == ["crack"] and "normal_tags" not in third_body
    assert third_body["mask_classes"] == []


def test_an_anomaly_evaluation_parses_its_metrics(
    httpx_mock: HTTPXMock, evals: ModelEvaluations
) -> None:
    from pictograph import EvalAnomalyMetrics

    payload = _payload(
        "completed",
        overall_metrics={
            "tp": 1,
            "fp": 1,
            "fn": 1,
            "tn": 1,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "macro_f1": 0.5,
            "accuracy": 0.5,
            "auroc": 0.75,
            "average_precision": 0.833333,
            "map": None,
        },
        per_class_metrics=[
            {
                "class_name": "good",
                "tp": 1,
                "fp": 1,
                "fn": 1,
                "support": 2,
                "precision": 0.5,
                "recall": 0.5,
                "f1": 0.5,
            },
            {
                "class_name": "defect",
                "tp": 1,
                "fp": 1,
                "fn": 1,
                "support": 2,
                "precision": 0.5,
                "recall": 0.5,
                "f1": 0.5,
            },
        ],
        confusion_matrix={
            "iou_threshold": None,
            "labels": ["good", "defect"],
            "grid": [[1, 1], [1, 1]],
        },
        worst_images=[
            {
                "image_id": "n2",
                "filename": "n2.jpg",
                "virtual_directory_path": "/",
                "anomaly_score": 0.8,
                "tp": 0,
                "fp": 1,
                "fn": 0,
                "gt_count": 0,
                "pred_count": 1,
                "predictions": [{"name": "defect", "type": "tag", "confidence": 0.8}],
                "ground_truth": [{"name": "good", "type": "tag"}],
            }
        ],
        best_images=[],
        anomaly_metrics=_ANOMALY_METRICS,
    )
    httpx_mock.add_response(method="GET", json={"evaluation": payload})
    ev = evals.get(EVAL_ID)
    assert isinstance(ev.anomaly_metrics, EvalAnomalyMetrics)
    m = ev.anomaly_metrics
    assert m.assignment.mask_classes == ["defect"] and m.assignment.anomalous_tags == ["anomalous"]
    assert [(t.tag, t.negatives) for t in m.by_tag] == [("crack", "all"), ("bottle", "tag")]
    assert m.image.pr_curve[0] == {"recall": 0.0, "precision": 1.0}
    assert m.pixel is not None and (m.pixel.aupro, m.pixel.regions, m.pixel.average_precision) == (
        0.81,
        4,
        0.7,
    )
    assert (m.image.auroc, m.image.best_f1_confidence, m.image.tn) == (0.75, 0.25, 1)
    assert (
        m.pixel is not None
        and m.pixel.iou == 0.5
        and m.excluded == {"unassigned": 1, "ambiguous": 1}
    )
    assert ev.overall_metrics is not None and (ev.overall_metrics.auroc, ev.overall_metrics.tn) == (
        0.75,
        1,
    )
    assert ev.worst_images is not None and ev.worst_images[0].anomaly_score == 0.8
    # Any other model's evaluation says none.
    assert ModelEvaluation.model_validate(_payload("completed")).anomaly_metrics is None


def test_a_text_evaluation_is_read_whole(evals: ModelEvaluations, httpx_mock: HTTPXMock) -> None:
    """ROADMAP Program F: its characters are its classes; its captions are its annotations."""
    from pictograph import EvalTextMetrics

    payload = _payload(
        "completed",
        overall_metrics={"tp": 1, "fp": 1, "fn": 2, "precision": 0.5, "recall": 0.333333, "f1": 0.4, "macro_f1": 0.8,
                         "accuracy": 0.333333, "character_error_rate": 0.166667, "map": None},
        text_metrics={
            "confidence": 0.5, "n_images": 3, "n_characters": 12, "accuracy_any_case": 0.333333,
            "by_confidence": [{"confidence": 0.0, "answered": 1.0, "accuracy": 0.333333},
                              {"confidence": 0.99, "answered": 0.0, "accuracy": None}],
            "sure_from": None, "by_length": [{"length": 5, "n_images": 2, "right": 1}],
            "confusions": [{"character": "1", "read_as": "I", "count": 1}, {"character": "7", "read_as": None, "count": 1}],
            "excluded": {"without_caption": 1}, "of_a_later_platform": True,
        },
    )  # fmt: skip
    httpx_mock.add_response(method="GET", json={"evaluation": payload})
    ev = evals.get(EVAL_ID)
    assert ev.overall_metrics is not None and ev.overall_metrics.character_error_rate == 0.166667
    m = ev.text_metrics
    assert (
        isinstance(m, EvalTextMetrics)
        and m.sure_from is None
        and m.excluded == {"without_caption": 1}
    )
    assert [(a.confidence, a.answered, a.accuracy) for a in m.by_confidence] == [
        (0.0, 1.0, 0.333333),
        (0.99, 0.0, None),
    ]
    assert [(c.character, c.read_as, c.count) for c in m.confusions] == [
        ("1", "I", 1),
        ("7", None, 1),
    ]
    assert (m.by_length[0].length, m.by_length[0].right) == (5, 1)
    assert ModelEvaluation.model_validate(_payload("completed")).text_metrics is None
