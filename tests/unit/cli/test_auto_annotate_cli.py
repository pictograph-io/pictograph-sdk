"""Tests for ``pictograph auto-annotate {get,cancel-batch}`` (CLI parity)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from pictograph.cli._config import write_config
from pictograph.cli.commands.auto_annotate import app
from pictograph.models.auto_annotate import BatchJob


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("PICTOGRAPH_API_KEY", raising=False)
    monkeypatch.setattr("pictograph.cli._config.CONFIG_DIR", fake_home / ".pictograph")
    monkeypatch.setattr(
        "pictograph.cli._config.CONFIG_PATH", fake_home / ".pictograph" / "config.toml"
    )
    return fake_home


def _job(status: str = "completed") -> BatchJob:
    return BatchJob(
        job_id="job-uuid-1",
        status=status,
        progress=100 if status == "completed" else 0,
        total_images=2,
        processed_images=2 if status == "completed" else 0,
        total_annotations_added=3,
        failed_images=0,
        error_message=None,
        estimated_credits=None,
        completed_at=datetime.now(timezone.utc) if status == "completed" else None,
    )


def _patch_client(client: MagicMock) -> Any:
    return patch("pictograph.cli.commands.auto_annotate.get_client", return_value=client)


def test_get_renders_json(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.auto_annotate.get_batch.return_value = _job()
    with _patch_client(client):
        res = runner.invoke(app, ["get", "job-uuid-1"])
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload["job_id"] == "job-uuid-1"
    assert payload["status"] == "completed"
    client.auto_annotate.get_batch.assert_called_once_with("job-uuid-1")


def test_cancel_batch_with_yes(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.auto_annotate.cancel_batch.return_value = _job("cancelled")
    with _patch_client(client):
        res = runner.invoke(app, ["cancel-batch", "job-uuid-1", "--yes"])
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload["status"] == "cancelled"
    client.auto_annotate.cancel_batch.assert_called_once_with("job-uuid-1")


def test_cancel_batch_aborts_without_confirmation(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    with _patch_client(client):
        res = runner.invoke(app, ["cancel-batch", "job-uuid-1"], input="n\n")
    assert res.exit_code != 0
    client.auto_annotate.cancel_batch.assert_not_called()


# ───────────── Nano Banana 3 and --prompt (2026-12-17) ─────────────


def test_batch_sends_each_prompt_on_its_class_and_nano_banana_3_by_name(
    runner: CliRunner, isolated_config: Path
) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.auto_annotate.batch.return_value = _job("running")
    with _patch_client(client):
        res = runner.invoke(
            app,
            [
                "batch",
                "streets",
                "--images",
                "a.jpg,b.jpg",
                "--classes",
                "car:bbox,wheel:keypoint,wheel ring:polygon",
                "--prompt",
                "wheel=car   wheel",
                "--prompt",
                "wheel ring = the wheel's rim",
                "--model",
                "gemini-nano-banana-3",
                "--no-wait",
            ],
        )
    assert res.exit_code == 0, res.stdout
    kwargs = client.auto_annotate.batch.call_args.kwargs
    assert kwargs["model"] == "gemini-nano-banana-3"
    assert kwargs["classes"] == [
        {"name": "car", "output_type": "bbox"},
        {"name": "wheel", "output_type": "keypoint", "prompt": "car wheel"},
        {"name": "wheel ring", "output_type": "polygon", "prompt": "the wheel's rim"},
    ]


@pytest.mark.parametrize(
    ("prompt", "words"),
    [("tire=round", "not one of --classes"), ("wheel", "NAME=TEXT"), ("wheel=  ", "NAME=TEXT")],
)
def test_a_prompt_that_names_no_class_or_says_nothing_is_refused(
    runner: CliRunner, isolated_config: Path, prompt: str, words: str
) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    with _patch_client(client):
        res = runner.invoke(
            app,
            [
                "quote",
                "--dataset",
                "streets",
                "--images",
                "a.jpg",
                "--classes",
                "wheel:keypoint",
                "--prompt",
                prompt,
            ],
        )
    assert res.exit_code != 0
    assert words in res.output
    client.auto_annotate.quote.assert_not_called()


def test_dataset_needs_classes_for_nano_banana_3_and_refuses_sahi_with_it(
    runner: CliRunner, isolated_config: Path
) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    with _patch_client(client):
        no_classes = runner.invoke(app, ["dataset", "streets", "--model", "gemini-nano-banana-3"])
        sahi = runner.invoke(
            app,
            [
                "dataset",
                "streets",
                "--model",
                "gemini-nano-banana-3",
                "--classes",
                "car:bbox",
                "--sahi",
            ],
        )
    assert no_classes.exit_code != 0 and "Nano Banana 3" in no_classes.output
    assert sahi.exit_code != 0 and "--sahi is for SAM3" in sahi.output
    client.auto_annotate.dataset.assert_not_called()
