"""The TensorRT engine builds a workflow run or a deployment waits on.

The first time a model runs on a GPU at a precision, the model's TensorRT engine is built (a
minute or two for most models) and stored; every later workflow run or deployment of that model
on that GPU at that precision loads the stored engine in seconds. A workflow run reports the run's
builds on :attr:`~pictograph.models.workflow.WorkflowRun.engine_build`; a provisioning deployment
reports the current build on :attr:`~pictograph.models.deployment.Deployment.engine_build`, and a
workflow's live endpoint on :attr:`~pictograph.models.workflow.WorkflowEndpoint.engine_build`. A
build is never billed.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class EngineBuildModel(BaseModel):
    """One model's TensorRT engine build: which model, at what precision, and how far along.

    The first run of a model on a GPU at a precision - a workflow run, or a deployment
    provisioning - builds the model's engine first. The engine is then stored, and later runs on
    that GPU start in seconds. The build is not billed.
    """

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    model_id: str
    name: str | None = None
    precision: str
    # "building" or "built" - a string, so a new state never breaks an older SDK.
    state: str
    # When this build started (UTC): how long the build has run so far.
    started_at: datetime | None = None
    # How long builds like this one took on that GPU before; None when there is no history.
    estimate_s: float | None = None
    # How long the build took, once the engine is built.
    build_s: float | None = None


class EngineBuild(BaseModel):
    """The TensorRT engines a workflow run or a deployment builds: ``state`` is ``"building"``,
    then ``"built"``. ``None`` on the run or deployment when every engine was already built."""

    model_config = ConfigDict(extra="ignore")

    state: str
    models: list[EngineBuildModel] = Field(default_factory=list)
