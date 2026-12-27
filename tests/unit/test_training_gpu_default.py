"""Every way to start or quote a training run starts on the RECOMMENDED GPU unless one is named (2026-12-03).

Noah: "We're aiming to optimize cost for the user (lowest possible cost that fits is recommended)". ``"auto"`` is
THE VRAM estimate's pick (core ``utils/gpu_autoselect.py``): the cheapest tier the run's planned memory fits, which
is also the cheapest run. The default was ``"a10g"`` everywhere but the two apps, so a run that named no GPU never met
the estimate: an A10G even when the plan exceeded it (and an out-of-memory run).
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from pictograph.agents._args import QuoteTrainingRunArgs, TrainPipelineArgs
from pictograph.aio.resources.training import AsyncTraining
from pictograph.cli.commands import train as train_cli
from pictograph.resources.training import Training


@pytest.mark.parametrize(
    "entry",
    [Training.create, Training.quote, AsyncTraining.create, AsyncTraining.quote],
    ids=["create", "quote", "async create", "async quote"],
)
def test_the_sdk_starts_on_the_recommended_gpu(entry: Any) -> None:
    assert inspect.signature(entry).parameters["gpu_type"].default == "auto"


@pytest.mark.parametrize("args", [TrainPipelineArgs, QuoteTrainingRunArgs])
def test_the_agent_tools_start_on_the_recommended_gpu(args: Any) -> None:
    assert args.model_fields["gpu_type"].default == "auto"
    assert "'auto' (default)" in (args.model_fields["gpu_type"].description or "")


@pytest.mark.parametrize("command", [train_cli.start_training, train_cli.quote_training])
def test_the_cli_starts_on_the_recommended_gpu(command: Any) -> None:
    assert inspect.signature(command).parameters["gpu"].default == "auto"
