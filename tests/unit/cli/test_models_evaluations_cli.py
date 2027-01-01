"""Tests for ``pictograph models evaluate / evaluations / evaluation``.

The SDK client is a :class:`~unittest.mock.MagicMock`, but its ``model_evaluations``
resource is an AUTOSPEC of the real :class:`ModelEvaluations`: a command that passes a
keyword the SDK does not take (or misses a required one) fails here exactly as it
would against the API, instead of being swallowed by a permissive mock.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, create_autospec, patch

import pytest
from typer.testing import CliRunner

from pictograph.cli._config import write_config
from pictograph.cli._errors import ExitCode
from pictograph.cli.commands.models import app
from pictograph.exceptions import PollTimeoutError
from pictograph.models.evaluation import ModelEvaluation
from pictograph.resources.model_evaluations import ModelEvaluations

EVAL_ID = "8d1c0b7e-2f4a-4c55-9a1e-3b2d4c5e6f70"


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("PICTOGRAPH_API_KEY", raising=False)
    monkeypatch.setattr("pictograph.cli._config.CONFIG_DIR", fake_home / ".pictograph")
    monkeypatch.setattr(
        "pictograph.cli._config.CONFIG_PATH", fake_home / ".pictograph" / "config.toml"
    )
    write_config(api_key="pk_live_x")
    return fake_home


def _client() -> MagicMock:
    client = MagicMock()
    client.model_evaluations = create_autospec(ModelEvaluations, instance=True)
    return client


def _patch(client: MagicMock) -> Any:
    return patch("pictograph.cli.commands.models.get_client", return_value=client)


def _evaluation(
    status: str = "completed",
    *,
    family: str = "detection",
    iou: float = 0.5,
    evaluation_id: str = EVAL_ID,
    progress: int = 100,
) -> ModelEvaluation:
    """A row as the developer API returns it, per model family."""
    overall: dict[str, Any] = {
        "tp": 40,
        "fp": 9,
        "fn": 11,
        "precision": 0.8163,
        "recall": 0.7843,
        "f1": 0.8,
        "macro_f1": 0.79,
        "map": 0.6123,
    }
    per_class: list[dict[str, Any]] = [
        {
            "class_name": "car",
            "tp": 30,
            "fp": 5,
            "fn": 6,
            "support": 36,
            "precision": 0.8571,
            "recall": 0.8333,
            "f1": 0.8451,
            "ap": 0.7012,
        },
    ]
    if family == "classification":
        overall.update(map=None, accuracy=0.9)
    elif family == "semantic":
        overall.update(map=None, miou=0.7071, mean_dice=0.8)
        per_class[0].update(iou=0.6543, dice=0.7911)
    elif family == "anomaly":
        overall.update(map=None, tn=34, accuracy=0.88, auroc=0.9412, average_precision=0.9035)
        per_class = [
            {"class_name": n, "tp": tp, "fp": fp, "fn": fn, "support": tp + fn, "precision": 0.9,
             "recall": 0.85, "f1": 0.87}
            for n, tp, fp, fn in (("normal", 34, 4, 2), ("defect", 40, 2, 4))
        ]  # fmt: skip
    elif family == "text":
        overall.update(map=None, accuracy=0.931, character_error_rate=0.0217)
        per_class = [
            {"class_name": n, "tp": 9, "fp": 1, "fn": 1, "support": 10, "precision": 0.9,
             "recall": 0.9, "f1": 0.9}
            for n in (" ", "5")
        ]  # fmt: skip
    row: dict[str, Any] = {
        "id": evaluation_id,
        "organization_id": "org-uuid",
        "model_id": "model-uuid",
        "project_id": "dataset-uuid",
        "export_id": "export-uuid",
        "status": status,
        "progress": progress,
        "iou_threshold": iou,
        "confidence_threshold": 0.5,
        "total_images": 25,
        "evaluated_images": 25 if status == "completed" else 10,
        "failed_images": 0,
        "created_at": "2026-10-19T09:30:00Z",
    }
    if status == "completed":
        row["overall_metrics"] = overall
        row["per_class_metrics"] = per_class
    if family == "text":
        row["config"] = {"model_type": "text_recognition"}
    if family == "anomaly":
        row["config"] = {"model_type": "anomaly_detection"}
        if status == "completed":
            row["anomaly_metrics"] = {
                "assignment": {"normal_tags": ["normal"], "anomalous_tags": ["anomalous"],
                               "mask_classes": ["defect"]},
                "image": {"auroc": 0.9412, "average_precision": 0.9035, "best_f1": 0.91,
                          "best_f1_confidence": 0.42},
                "by_tag": [{"tag": "crack", "n_anomalous": 23, "n_normal": 36, "negatives": "all",
                            "auroc": 0.9876, "recall": 0.9565, "false_alarm_rate": 0.1111}],
                "pixel": {"auroc": 0.9731, "aupro": 0.8822, "f1": 0.5512, "iou": 0.3805},
            }  # fmt: skip
    if family == "text" and status == "completed":
        row["text_metrics"] = {
            "confidence": 0.5, "n_images": 25, "accuracy_any_case": 0.954,
            "sure_from": {"confidence": 0.83, "answered": 0.88, "accuracy": 0.991},
            "confusions": [{"character": "5", "read_as": "S", "count": 7},
                           {"character": "B", "read_as": None, "count": 2},
                           {"character": None, "read_as": "1", "count": 1}],
        }  # fmt: skip
    return ModelEvaluation.model_validate(row)


# ─────────────────────────── evaluate ───────────────────────────


def test_evaluate_starts_the_run_and_returns_without_waiting(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.create.return_value = _evaluation("pending", progress=0)
    with _patch(client):
        result = runner.invoke(
            app,
            [
                "evaluate",
                "Swift Falcon",
                "--dataset",
                "road-signs",
                "--export",
                "holdout",
                "--json",
            ],
        )
    assert result.exit_code == 0, result.output
    client.model_evaluations.create.assert_called_once_with(
        "Swift Falcon",
        dataset="road-signs",
        export="holdout",
        iou_threshold=0.5,
        confidence_threshold=0.5,
        precision=None,
        gpu=None,
        normal_tags=None,
        anomalous_tags=None,
        mask_classes=None,
    )
    client.model_evaluations.wait_for_completion.assert_not_called()
    body = json.loads(result.stdout)
    assert body["id"] == EVAL_ID
    assert body["status"] == "pending"


def test_evaluate_passes_an_anomaly_models_assignment(runner: CliRunner) -> None:
    """ROADMAP Program N, N6: the tags that mark normal and anomalous images (each repeatable) and the mask
    class reach the create."""
    client = _client()
    client.model_evaluations.create.return_value = _evaluation("pending", progress=0)
    with _patch(client):
        result = runner.invoke(
            app,
            ["evaluate", "Capsule Inspector", "--dataset", "capsules", "--export", "holdout",
             "--normal-tag", "good", "--anomalous-tag", "crack", "--anomalous-tag", "dent",
             "--mask-class", "defect", "--mask-class", "dent", "--json"],
        )  # fmt: skip
    assert result.exit_code == 0, result.output
    kwargs = client.model_evaluations.create.call_args.kwargs
    assert (kwargs["normal_tags"], kwargs["anomalous_tags"], kwargs["mask_classes"]) == (
        ["good"],
        ["crack", "dent"],
        ["defect", "dent"],
    )


def test_evaluate_no_mask_scores_no_pixels(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.create.return_value = _evaluation("pending", progress=0)
    with _patch(client):
        ok = runner.invoke(
            app, ["evaluate", "C", "--dataset", "d", "--export", "e", "--no-mask", "--json"]
        )
        both = runner.invoke(
            app,
            ["evaluate", "C", "--dataset", "d", "--export", "e", "--no-mask", "--mask-class", "x"],
        )
    assert ok.exit_code == 0, ok.output
    assert client.model_evaluations.create.call_args.kwargs["mask_classes"] == []
    assert both.exit_code != 0 and "--no-mask" in both.output


def test_evaluate_without_json_names_the_command_that_waits(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.create.return_value = _evaluation("pending", progress=0)
    with _patch(client):
        result = runner.invoke(
            app, ["evaluate", "Swift Falcon", "--dataset", "road-signs", "--export", "holdout"]
        )
    assert result.exit_code == 0, result.output
    assert EVAL_ID in result.output
    # The next step is printed whole, on one line, so it can be copied.
    assert f"pictograph models evaluation {EVAL_ID} --wait" in result.output


def test_evaluate_wait_passes_every_option_through_and_prints_metrics(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.create.return_value = _evaluation("pending", iou=0.6, progress=0)
    client.model_evaluations.wait_for_completion.return_value = _evaluation(iou=0.6)
    with _patch(client):
        result = runner.invoke(
            app,
            [
                "evaluate",
                "Swift Falcon",
                "--dataset",
                "road-signs",
                "--export",
                "holdout",
                "--iou",
                "0.6",
                "-c",
                "0.3",
                "--wait",
                "--timeout",
                "60",
                "--poll-interval",
                "1",
            ],
        )
    assert result.exit_code == 0, result.output
    client.model_evaluations.create.assert_called_once_with(
        "Swift Falcon",
        dataset="road-signs",
        export="holdout",
        iou_threshold=0.6,
        confidence_threshold=0.3,
        precision=None,
        gpu=None,
        normal_tags=None,
        anomalous_tags=None,
        mask_classes=None,
    )
    client.model_evaluations.wait_for_completion.assert_called_once_with(
        EVAL_ID, poll_interval=1.0, timeout=60.0
    )
    # The headline is read at the evaluation's own IoU, and every class gets a row.
    assert "mAP@0.6" in result.output
    assert "0.6123" in result.output
    assert "car" in result.output
    assert "0.7012" in result.output


def test_evaluate_wait_json_is_the_finished_evaluation(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.create.return_value = _evaluation("pending", progress=0)
    client.model_evaluations.wait_for_completion.return_value = _evaluation()
    with _patch(client):
        result = runner.invoke(
            app,
            [
                "evaluate",
                "Swift Falcon",
                "--dataset",
                "road-signs",
                "--export",
                "holdout",
                "--wait",
                "--json",
            ],
        )
    assert result.exit_code == 0, result.output
    # The "waiting" note is on stderr, so stdout stays one JSON document.
    body = json.loads(result.stdout)
    assert body["status"] == "completed"
    assert body["overall_metrics"]["map"] == 0.6123
    assert body["per_class_metrics"][0]["class_name"] == "car"


@pytest.mark.parametrize(
    "flags",
    [
        ["--iou", "0"],
        ["--iou", "1.5"],
        ["--iou", "-0.2"],
        ["--confidence", "-0.1"],
        ["--confidence", "2"],
    ],
)
def test_evaluate_refuses_thresholds_the_api_refuses_before_any_request(
    runner: CliRunner, flags: list[str]
) -> None:
    get_client = MagicMock()
    with patch("pictograph.cli.commands.models.get_client", get_client):
        result = runner.invoke(
            app,
            ["evaluate", "Swift Falcon", "--dataset", "road-signs", "--export", "holdout", *flags],
        )
    assert result.exit_code == ExitCode.INVALID, result.output
    get_client.assert_not_called()


def test_evaluate_accepts_the_bounds_themselves(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.create.return_value = _evaluation("pending", progress=0)
    with _patch(client):
        result = runner.invoke(
            app,
            [
                "evaluate",
                "Swift Falcon",
                "--dataset",
                "road-signs",
                "--export",
                "holdout",
                "--iou",
                "1",
                "--confidence",
                "0",
            ],
        )
    assert result.exit_code == 0, result.output
    client.model_evaluations.create.assert_called_once_with(
        "Swift Falcon",
        dataset="road-signs",
        export="holdout",
        iou_threshold=1.0,
        confidence_threshold=0.0,
        precision=None,
        gpu=None,
        normal_tags=None,
        anomalous_tags=None,
        mask_classes=None,
    )


def test_evaluate_runs_on_the_precision_and_gpu_chosen(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.create.return_value = _evaluation("pending", progress=0)
    with _patch(client):
        result = runner.invoke(
            app,
            [
                "evaluate",
                "Swift Falcon",
                "--dataset",
                "road-signs",
                "--export",
                "holdout",
                "--precision",
                "FP16",
                "--gpu",
                "l4",
                "--json",
            ],
        )
    assert result.exit_code == 0, result.output
    kw = client.model_evaluations.create.call_args.kwargs
    assert (kw["precision"], kw["gpu"]) == ("fp16", "l4")


@pytest.mark.parametrize(
    ("flag", "value"), [("--precision", "int8"), ("--gpu", "a100"), ("--gpu", "")]
)
def test_evaluate_refuses_a_precision_or_gpu_the_api_refuses_before_any_request(
    runner: CliRunner, flag: str, value: str
) -> None:
    client = _client()
    with _patch(client):
        result = runner.invoke(
            app,
            [
                "evaluate",
                "Swift Falcon",
                "--dataset",
                "road-signs",
                "--export",
                "holdout",
                flag,
                value,
            ],
        )
    assert result.exit_code != 0
    assert flag in result.output
    client.model_evaluations.create.assert_not_called()


def test_evaluate_options_lists_the_gpus_and_precisions(runner: CliRunner) -> None:
    from pictograph.models.evaluation import EvaluationComputeOptions

    client = _client()
    client.model_evaluations.compute_options.return_value = EvaluationComputeOptions.model_validate(
        {
            "gpus": [
                {
                    "gpu": "t4",
                    "label": "T4 GPU",
                    "vram_gb": 16,
                    "cost_per_hour_micro_usd": 1_180_000,
                },
                {
                    "gpu": "l4",
                    "label": "L4 GPU",
                    "vram_gb": 24,
                    "cost_per_hour_micro_usd": 1_600_000,
                },
            ],
            "precisions": [
                {
                    "precision": "fp32",
                    "label": "FP32",
                    "description": "32-bit, the model as trained",
                },
                {"precision": "fp16", "label": "FP16", "description": "16-bit, faster"},
            ],
            "default": {"gpu": "t4", "precision": "fp32"},
        }
    )
    with _patch(client):
        table = runner.invoke(app, ["evaluate-options"])
        as_json = runner.invoke(app, ["evaluate-options", "--json"])
    assert table.exit_code == 0, table.output
    assert "L4 GPU" in table.output and "24 GB" in table.output and "FP16" in table.output
    assert as_json.exit_code == 0, as_json.output
    assert [g["gpu"] for g in json.loads(as_json.stdout)["gpus"]] == ["t4", "l4"]


def test_evaluate_needs_a_dataset_and_an_export(runner: CliRunner) -> None:
    get_client = MagicMock()
    with patch("pictograph.cli.commands.models.get_client", get_client):
        result = runner.invoke(app, ["evaluate", "Swift Falcon", "--dataset", "road-signs"])
    assert result.exit_code == ExitCode.INVALID
    assert "--export" in result.output
    get_client.assert_not_called()


def test_a_wait_that_times_out_names_the_cli_next_step(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.create.return_value = _evaluation("pending", progress=0)
    client.model_evaluations.wait_for_completion.side_effect = PollTimeoutError("did not complete")
    with _patch(client):
        result = runner.invoke(
            app,
            [
                "evaluate",
                "Swift Falcon",
                "--dataset",
                "road-signs",
                "--export",
                "holdout",
                "--wait",
                "--timeout",
                "5",
            ],
        )
    assert result.exit_code == ExitCode.STILL_RUNNING
    flat = " ".join(result.output.split())
    assert f"pictograph models evaluation {EVAL_ID} --wait" in flat
    assert "keeps running" in flat


# ─────────────────────────── evaluations ───────────────────────────


def test_evaluations_filters_by_model_and_dataset_and_stops_at_the_limit(
    runner: CliRunner,
) -> None:
    client = _client()
    rows = [_evaluation(evaluation_id=f"eval-{i}") for i in range(3)]
    client.model_evaluations.iter.return_value = iter(rows)
    with _patch(client):
        result = runner.invoke(
            app, ["evaluations", "Swift Falcon", "--dataset", "road-signs", "-n", "2", "--json"]
        )
    assert result.exit_code == 0, result.output
    client.model_evaluations.iter.assert_called_once_with(
        model="Swift Falcon", dataset="road-signs", page_size=2
    )
    body = json.loads(result.stdout)
    assert [e["id"] for e in body] == ["eval-0", "eval-1"]


def test_evaluations_without_a_model_lists_the_whole_organization(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.iter.return_value = iter([])
    with _patch(client):
        result = runner.invoke(app, ["evaluations", "--limit", "500"])
    assert result.exit_code == 0, result.output
    # One page is at most 100 rows; a larger --limit pages instead of a 422.
    client.model_evaluations.iter.assert_called_once_with(model=None, dataset=None, page_size=100)
    assert "No results" in result.output


def test_evaluations_table_reads_each_family_by_its_own_headline(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.iter.return_value = iter(
        [
            _evaluation(evaluation_id="det"),
            _evaluation(evaluation_id="cls", family="classification"),
            _evaluation(evaluation_id="seg", family="semantic"),
            _evaluation("running", evaluation_id="run", progress=40),
        ]
    )
    with _patch(client):
        # A list row is several ids wide: read it on a wide terminal.
        result = runner.invoke(app, ["evaluations"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    flat = " ".join(result.output.split())
    assert "mAP@0.5 0.6123" in flat
    assert "accuracy 0.9" in flat
    assert "mIoU 0.7071" in flat
    assert "running" in flat


# ─────────────────────────── evaluation ───────────────────────────


def test_evaluation_shows_one_run(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.get.return_value = _evaluation(family="semantic")
    with _patch(client):
        result = runner.invoke(app, ["evaluation", EVAL_ID])
    assert result.exit_code == 0, result.output
    client.model_evaluations.get.assert_called_once_with(EVAL_ID)
    client.model_evaluations.wait_for_completion.assert_not_called()
    # Semantic segmentation reads by pixel IoU / Dice per class, not detection AP.
    assert "mIoU" in result.output
    assert "0.6543" in result.output
    assert "0.7911" in result.output
    assert "ap" not in result.output.split()


def test_an_anomaly_evaluation_shows_its_image_pixel_and_tag_metrics(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.get.return_value = _evaluation(family="anomaly")
    with _patch(client):
        result = runner.invoke(app, ["evaluation", EVAL_ID])
        running = _evaluation("running", family="anomaly", progress=40)
        client.model_evaluations.get.return_value = running
        pending = runner.invoke(app, ["evaluation", EVAL_ID])
    assert result.exit_code == 0, result.output
    out = result.output
    for text in (
        "AUROC",
        "0.9412",
        "AUPR",
        "0.91 at confidence 0.42",
        "pixel AUROC",
        "0.9731",
        "AUPRO (FPR <= 0.3)",
        "0.8822",
        "0.5512 / 0.3805",
        "By tag (1)",
        "crack",
        "0.9876",
    ):
        assert text in out, text
    # An anomaly model matches no boxes: no IoU threshold, while running too.
    assert "IoU threshold" not in out and "IoU threshold" not in pending.output


def test_a_text_evaluation_shows_what_it_reads_right_and_what_it_takes_for_what(
    runner: CliRunner,
) -> None:
    client = _client()
    client.model_evaluations.get.return_value = _evaluation(family="text")
    with _patch(client):
        result = runner.invoke(app, ["evaluation", EVAL_ID])
        client.model_evaluations.get.return_value = _evaluation("running", family="text")
        pending = runner.invoke(app, ["evaluation", EVAL_ID])
    assert result.exit_code == 0, result.output
    out = result.output
    for text in (
        "accuracy",
        "0.931",
        "character error rate",
        "0.0217",
        "accuracy, any case",
        "0.954",
        "confidence 0.83, which answers 88% of the images",
        "Per character (2)",
        "(space)",
        "Taken for another",
        "(left out)",
        "(nothing)",
    ):
        assert text in out, text
    assert "IoU threshold" not in out and "IoU threshold" not in pending.output


def test_evaluation_wait_polls_until_it_finishes(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.wait_for_completion.return_value = _evaluation(family="classification")
    with _patch(client):
        result = runner.invoke(app, ["evaluation", EVAL_ID, "--wait", "--json"])
    assert result.exit_code == 0, result.output
    client.model_evaluations.wait_for_completion.assert_called_once_with(
        EVAL_ID, poll_interval=3.0, timeout=1800.0
    )
    client.model_evaluations.get.assert_not_called()
    assert json.loads(result.stdout)["overall_metrics"]["accuracy"] == 0.9


def test_evaluation_report_writes_the_json_report(runner: CliRunner, tmp_path: Path) -> None:
    client = _client()
    client.model_evaluations.get.return_value = _evaluation()
    report = {"schema_version": 1, "overall_metrics": {"map": 0.6123}, "warnings": []}
    client.model_evaluations.report.return_value = report
    out = tmp_path / "reports" / "eval.json"
    with _patch(client):
        result = runner.invoke(app, ["evaluation", EVAL_ID, "--report", str(out)])
    assert result.exit_code == 0, result.output
    client.model_evaluations.report.assert_called_once_with(EVAL_ID)
    assert json.loads(out.read_text()) == report
    summary = json.loads(result.stdout)
    assert summary["report_path"] == str(out)
    assert summary["schema_version"] == 1
    assert summary["size_bytes"] == out.stat().st_size


@pytest.mark.parametrize("name", ["report.html", "report.HTM", "report.pdf"])
def test_evaluation_report_refuses_html_or_pdf_before_any_request(
    runner: CliRunner, tmp_path: Path, name: str
) -> None:
    get_client = MagicMock()
    with patch("pictograph.cli.commands.models.get_client", get_client):
        result = runner.invoke(app, ["evaluation", EVAL_ID, "--report", str(tmp_path / name)])
    assert result.exit_code == ExitCode.INVALID
    assert "JSON report" in " ".join(result.output.split())
    get_client.assert_not_called()
    assert not (tmp_path / name).exists()


def test_evaluation_report_on_a_running_run_says_to_wait(runner: CliRunner, tmp_path: Path) -> None:
    client = _client()
    client.model_evaluations.get.return_value = _evaluation("running", progress=40)
    out = tmp_path / "eval.json"
    with _patch(client):
        result = runner.invoke(app, ["evaluation", EVAL_ID, "--report", str(out)])
    assert result.exit_code == ExitCode.CONFLICT
    flat = " ".join(result.output.split())
    assert "still running (40%)" in flat
    assert "--wait" in flat
    client.model_evaluations.report.assert_not_called()
    assert not out.exists()


def test_evaluation_report_on_a_failed_run_says_there_is_none(
    runner: CliRunner, tmp_path: Path
) -> None:
    client = _client()
    client.model_evaluations.get.return_value = _evaluation("failed", progress=10)
    with _patch(client):
        result = runner.invoke(app, ["evaluation", EVAL_ID, "--report", str(tmp_path / "e.json")])
    assert result.exit_code == ExitCode.CONFLICT
    assert "ended failed, so it has no report" in " ".join(result.output.split())
    client.model_evaluations.report.assert_not_called()


def test_evaluation_wait_then_report(runner: CliRunner, tmp_path: Path) -> None:
    client = _client()
    client.model_evaluations.wait_for_completion.return_value = _evaluation()
    client.model_evaluations.report.return_value = {"schema_version": 1}
    out = tmp_path / "eval.json"
    with _patch(client):
        result = runner.invoke(app, ["evaluation", EVAL_ID, "--wait", "--report", str(out)])
    assert result.exit_code == 0, result.output
    client.model_evaluations.wait_for_completion.assert_called_once()
    client.model_evaluations.report.assert_called_once_with(EVAL_ID)
    assert out.is_file()


def test_evaluation_cancel(runner: CliRunner) -> None:
    client = _client()
    client.model_evaluations.cancel.return_value = _evaluation("cancelled", progress=30)
    with _patch(client):
        result = runner.invoke(app, ["evaluation", EVAL_ID, "--cancel", "--json"])
    assert result.exit_code == 0, result.output
    client.model_evaluations.cancel.assert_called_once_with(EVAL_ID)
    client.model_evaluations.get.assert_not_called()
    assert json.loads(result.stdout)["status"] == "cancelled"


@pytest.mark.parametrize("extra", [["--wait"], ["--report", "eval.json"]])
def test_evaluation_cancel_refuses_to_combine(runner: CliRunner, extra: list[str]) -> None:
    get_client = MagicMock()
    with patch("pictograph.cli.commands.models.get_client", get_client):
        result = runner.invoke(app, ["evaluation", EVAL_ID, "--cancel", *extra])
    assert result.exit_code == ExitCode.INVALID
    get_client.assert_not_called()
