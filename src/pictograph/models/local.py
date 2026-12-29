"""A deployment's or a workflow's bundle for Pictograph local (ROADMAP Program P): what the platform
hands the CLI once - the compiled spec, each model's config and program - so every later run is
local and offline.

``client.deployments.local_bundle``, ``client.models.local_bundle`` (a model as a deployment) and
``client.workflows.local_bundle`` answer one; ``pictograph local deployments pull`` keeps the bundle
in ``~/.pictograph/local/`` (:mod:`pictograph.local`).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

#: Where a bundle runs: Apple silicon (Core ML) or CUDA (TensorRT, in Docker).
LocalAccelerator = Literal["silicon", "cuda"]

#: The precisions a bundle's models are built at.
LocalPrecision = Literal["fp16", "fp32"]


class LocalArtifact(BaseModel):
    """A model's Core ML program (Apple silicon): a capability URL to ONE ustar - ``manifest.json``,
    ``model.mlpackage/...``, ``reference/...`` - checked by the archive's size and SHA-256. The URL
    is the authorization: the download sends no API key."""

    model_config = ConfigDict(extra="ignore")

    url: str
    bytes: int = Field(ge=0)
    sha256: str
    filename: str | None = Field(default=None, description="The archive's file name.")
    runtime: str | None = Field(default=None, description="coreml.")
    format: str | None = None
    target: str | None = Field(
        default=None, description="The device class the program was built for."
    )
    precision: str | None = None
    variant: str | None = Field(
        default=None, description="The Core ML recipe's variant the program was built with."
    )
    recipe: str | None = None
    layout: int | None = Field(
        default=None,
        description="The version of how the files are laid out in the archive (the platform's "
        "`coreml_export.PACKAGE_LAYOUT`, 1): a number, as sent by the platform and read by the "
        "iPhone.",
    )
    toolchain: str | None = None
    cache_key: str | None = Field(
        default=None,
        description="The key the program's bytes never change under (one program per key).",
    )
    compute_units: str | None = Field(
        default=None,
        description="Where the program runs: cpuAndNeuralEngine (fp16), cpuAndGPU or all (fp32 on "
        "the GPU).",
    )


class LocalGraph(BaseModel):
    """A model's ONNX graph (CUDA): the TensorRT plan is built from the graph on the local GPU. The
    graph is checked by SHA-256, as a Core ML program is: ``pictograph local`` keeps no graph whose
    bytes are not the ones the platform named, nor one the platform named no SHA-256 for."""

    model_config = ConfigDict(extra="ignore")

    url: str
    bytes: int | None = Field(default=None, ge=0)
    sha256: str | None = Field(
        default=None,
        description="The graph's SHA-256 (hex): what a pull checks the fetched bytes against. "
        "Optional to read (an older platform named none), required to keep.",
    )
    filename: str | None = Field(default=None, description="The graph's file name.")
    precision: str | None = Field(
        default=None, description="The precision the graph was exported at."
    )
    cache_key: str | None = Field(
        default=None,
        description="The key the graph's bytes never change under (the model's version, the "
        "precision, the generation).",
    )


class LocalBundleModel(BaseModel):
    """One model of a bundle, in the order of the bundle's spec: the model's identity, config
    (``config.json``, the ``_pictograph`` block) and program."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    id: str | None = Field(default=None, description="The spec's id for the model.")
    model_id: str | None = None
    name: str
    model_type: str | None = None
    architecture: str | None = None
    version_id: str | None = None
    version: int | None = None
    precision: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    artifact: LocalArtifact | None = None
    graph: LocalGraph | None = None


class LocalBundleSource(BaseModel):
    """What a bundle was made from: a deployment, a model (as a deployment) or a workflow."""

    model_config = ConfigDict(extra="ignore")

    type: str | None = None
    id: str | None = None
    name: str | None = None


class LocalBundle(BaseModel):
    """What a local run runs, as handed out by the platform (``POST .../local``): the compiled
    session spec, each model with config and program, THE look's settings and the inference
    defaults."""

    model_config = ConfigDict(extra="ignore")

    version: int
    kind: Literal["deployment", "workflow"]
    name: str
    accelerator: str
    source: LocalBundleSource | None = None
    spec: dict[str, Any]
    models: list[LocalBundleModel] = Field(default_factory=list)
    visualization: dict[str, Any] | None = None
    inference_config: dict[str, Any] | None = None
    events: list[dict[str, Any]] = Field(
        default_factory=list,
        description="A workflow's events, each {trigger, name, kind, measure}, as named in the "
        "workflow's log.",
    )
    measures: list[dict[str, Any]] = Field(
        default_factory=list, description="A workflow's measures, each {id, name}."
    )
    graph: dict[str, Any] | None = Field(
        default=None, description="A workflow's graph, as last saved: what a builder opens."
    )
    mark: dict[str, Any] | None = Field(
        default=None,
        description="The watermark a workflow's live view draws - {data (base64), content_type} - or none.",
    )
    made_at: str | None = None
    urls_expire_at: str | None = None


__all__ = [
    "LocalAccelerator",
    "LocalArtifact",
    "LocalBundle",
    "LocalBundleModel",
    "LocalBundleSource",
    "LocalGraph",
    "LocalPrecision",
]
