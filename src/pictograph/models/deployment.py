"""Deployment Pydantic models - an org-level inference deployment.

A deployment serves one trained model behind a token-guarded endpoint, on a GPU (a T4, L4 or
A100), as a TensorRT engine built from the model's ONNX graph, at the deployment's precision. Created via
:meth:`pictograph.resources.deployments.Deployments.create`, it is ``provisioning`` until its
server is up - about a minute when the model's engine is already built for that GPU and
precision; a model's first deployment on a GPU at a precision builds the engine first, a few
minutes, reported on :attr:`Deployment.engine_build` - and then ``active``. Wait for that with
:meth:`~pictograph.resources.deployments.Deployments.wait_until_active`, then call the endpoint
directly with :class:`pictograph.resources._deployment_client.DeploymentClient`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from pictograph.models.engine_build import EngineBuild

# What a deployment REPORTS it runs on. Every deployment runs on a GPU; ``"cpu"`` still parses
# because a deployment made before the GPU-only engine reports it (it cannot be resumed: deploy
# the model again on a GPU).
ComputeType = Literal["cpu", "gpu"]
# The GPU tiers a deployment can be CREATED on (``compute_options().options`` lists them with
# their prices). There is no CPU tier: the engine is TensorRT, which needs a GPU.
DeploymentGpuType = Literal["t4", "l4", "a100"]
# The precision a deployment's TensorRT engine is built at. ``"fp16"`` (the default) is faster and
# accuracy-equivalent, not output-identical; ``"fp32"`` serves the model as trained.
# ``compute_options().precisions`` lists them in the server's words.
DeploymentPrecision = Literal["fp32", "fp16"]
# Where a deployment runs, chosen at create: ``"cloud"`` (the default) - on a GPU in its region,
# billed by the minute it runs, an endpoint any camera or service calls - or ``"edge"`` - in the
# browser of whoever opens it, on that device's own GPU (WebGPU): no region, GPU, scaling, endpoint
# or token, nothing billed for compute.
DeploymentEnvironment = Literal["cloud", "edge"]
# ``"draft"`` is a workflow's endpoint's alone (no app yet: :attr:`pictograph.models.workflow.WorkflowEndpoint.status`);
# a model's deployment is never in it.
DeploymentStatus = Literal["draft", "provisioning", "active", "paused", "failed", "terminated"]


class DeploymentMetrics(BaseModel):
    """The requests a deployment has served.

    Advisory and fail-soft: zeros when nothing is recorded yet, or the counts cannot be read.
    """

    model_config = ConfigDict(extra="ignore")

    requests: int = 0
    errors: int = 0
    # Mean gateway-side latency of a request, in milliseconds.
    avg_latency_ms: float = 0.0
    # ``errors / requests`` (0.0 with no requests).
    error_rate: float = 0.0
    last_request_at: datetime | None = None


class DeploymentRuntime(BaseModel):
    """What an ``active`` deployment is doing right now, as Pictograph read it at ``checked_at``.

    ``state`` is one of:

    * ``"live"`` - a container is up and serving (``containers`` of them);
    * ``"starting"`` - a container is being created (``creating`` of them): its engine is loading;
    * ``"waiting"`` - a request is waiting and no GPU has been found for it yet, since
      ``waiting_since`` (or a warm minimum has no container yet);
    * ``"asleep"`` - scaled to zero: the next request wakes it, and pays the cold start;
    * ``"unknown"`` - its state could not be read in time; read it again.

    Reading it never wakes the deployment: it is read from the platform, never by calling the
    deployment. ``state`` is a ``str``, so a state added later still parses - compare against
    the words above rather than assuming they are all there is.
    """

    model_config = ConfigDict(extra="ignore")

    state: str
    # Containers up and serving, and containers being created (their engine loading).
    containers: int = 0
    creating: int = 0
    # Containers serving its stream sessions - never counted in ``containers`` or ``state``, which
    # are its requests'.
    streams: int = 0
    # Of ``containers``, those running elsewhere in the US because its region had no GPU free for
    # 30 seconds (``Deployment.region_fallback``).
    fallback: int = 0
    # When a request began waiting for a container (``"waiting"``), else None.
    waiting_since: datetime | None = None
    # When Pictograph read this (UTC).
    checked_at: datetime | None = None


class LiveOutputCounts(BaseModel):
    """What an endpoint's live outputs did, every outcome counted: a workflow endpoint's streams' (its captures and its
    webhook) or a model deployment's streams' Passive and Active captures (``Deployment.live_outputs``)."""

    model_config = ConfigDict(extra="ignore")

    # The events its streams sent (a deployment's: each frame its captures took).
    events: int = 0
    # The ``workflow_stream.*`` webhook deliveries enqueued (each retried and logged as every webhook is).
    deliveries: int = 0
    # Frames saved into a dataset, and frames that were not (``last_not_saved_reason`` says why).
    saved: int = 0
    not_saved: int = 0
    # Events whose frame was not captured: the stream already saved a frame that second (at most one a second, an
    # event's, or an active sample's, before a passive one's).
    skipped: int = 0
    since: datetime | None = None
    last_not_saved_reason: str | None = None
    last_not_saved_at: datetime | None = None


class Deployment(BaseModel):
    """A model inference deployment: provisioning, active, paused, failed or terminated."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    id: str
    organization_id: str
    model_id: str
    # The model version it serves: the model's current version when it was created or last resumed.
    version_id: str | None = None
    name: str
    # Its README (Markdown), as written in its settings or with ``deployments.update``; None
    # when it has none.
    readme: str | None = None
    status: DeploymentStatus | str
    # ``"cloud"`` or ``"edge"`` (:data:`DeploymentEnvironment`). A ``str``: an environment added
    # later must not break a read.
    environment: str = "cloud"
    # Where it runs - ``"us-east"`` or ``"us-west"`` (``compute_options().regions``): its endpoint
    # takes requests there and its containers run there. Set at create, never changed.
    region: str | None = None
    # ``"gpu"`` for every deployment; ``"cpu"`` only on one made before the GPU-only engine.
    compute_type: ComputeType | str = "gpu"
    # The tier it runs on. A ``str``, not ``DeploymentGpuType``: a deployment made before
    # a tier was retired still reports it, and a tier added later must not break a read.
    gpu_type: str | None = None
    # The precision its TensorRT engine is built at (``"fp32"`` or ``"fp16"``). A ``str`` for
    # the same reason as ``gpu_type``.
    precision: str = "fp32"
    min_containers: int
    max_containers: int
    scaledown_window: int
    # What its streams' Passive and Active captures did (``open_stream(outputs=...)``, ``edge_stream(outputs=...)``): the
    # frames saved and not (why), since they first acted. None until the first.
    live_outputs: LiveOutputCounts | None = None
    # Its request ceiling: requests a minute past which its endpoint answers 429 (``RateLimitError``,
    # with ``Retry-After``). None - the default - is none: what it costs is bounded by
    # ``max_containers`` and your budget. Set with ``create(rate_limit_rpm=...)`` or ``update``.
    rate_limit_rpm: int | None = None
    endpoint_url: str | None = None
    auth_token_prefix: str | None = None
    inference_config: dict[str, Any] = Field(default_factory=dict)
    # The TensorRT engine build a provisioning deployment waits on: ``state`` ``"building"``
    # while the model's first engine for this GPU and precision is built (with an estimate when
    # there is history), ``"built"`` once it is. None when the engine was already stored.
    engine_build: EngineBuild | None = None
    # Why a deployment is ``failed`` (its provisioning could not start, or its engine could
    # not be built); None otherwise.
    error_message: str | None = None
    # One container's price per minute, in micro-USD.
    cost_rate_per_min: int = 0
    # What it costs per hour while it is up, in micro-USD: its warm containers' (one
    # container's when it scales to zero).
    cost_per_hour_micro_usd: int | None = None
    # What it costs per hour with every container up to ``max_containers`` running.
    max_cost_per_hour_micro_usd: int | None = None
    # A GiB of its requests' data transfer (each image sent through its endpoint and its
    # answer), billed on top of the uptime.
    transfer_per_gib_micro_usd: int | None = None
    # What it has cost so far, in micro-USD: its uptime and its data transfer.
    accrued_cost_micro_usd: int = 0
    uptime_seconds: int = 0
    # Its data transfer so far: the bytes its answered requests sent through its endpoint (each
    # image and its answer), and their part of ``accrued_cost_micro_usd``. Billed per GiB
    # (``quote().transfer_per_gib_micro_usd``), a few minutes behind the requests.
    transfer_bytes: int = 0
    transfer_cost_micro_usd: int = 0
    # The requests the gateway has served for it.
    metrics: DeploymentMetrics | None = None
    # What it is doing right now - live, starting, waiting for a GPU, asleep - when it is
    # ``active``; None otherwise. Reading it never wakes the deployment.
    runtime: DeploymentRuntime | None = None
    # The streams it runs at once: its ``max_containers`` times the stream sessions each container
    # holds. 0 for a deployment made before streams, until it is paused and resumed.
    stream_limit: int = 0
    # Whether a request or a stream that finds no GPU free in its region for 30 seconds is also
    # offered the rest of the US (and served from wherever a GPU is found first): every deployment
    # has this once it is next deployed.
    region_fallback: bool = False
    # Whether it has a log now: its current deployment's (each deploy logs anew; a pause ends it).
    # None from a server of before 1.69.164's.
    logged: bool | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    started_at: datetime | None = None
    paused_at: datetime | None = None


class CreatedDeployment(BaseModel):
    """What ``create`` returns: the deployment and its token, shown once."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    deployment: Deployment
    auth_token: str | None = Field(
        default=None,
        description=(
            "The deployment's bearer token. The API returns it only here; a member can "
            "reveal it again in the app. None for an edge deployment: nothing calls it."
        ),
    )


class EdgeGraph(BaseModel):
    """An edge deployment's ONNX graph: a URL to download it (60 minutes), its size, and the key
    its bytes never change under (cache it by that)."""

    model_config = ConfigDict(extra="ignore")

    url: str
    filename: str
    bytes: int
    precision: str
    cache_key: str


class EdgeLog(BaseModel):
    """Where an edge deployment's engine writes its log: the log's ``/batches`` URL, this
    session's token and the streams its plan logs."""

    model_config = ConfigDict(extra="ignore")

    url: str
    session: str
    token: str
    streams: list[str]
    log_frames: bool


class EdgeSession(BaseModel):
    """What a browser runs an edge deployment with (``deployments.edge_session``): its graph, the
    config its engine reads it by, its inference defaults, the look its live view is drawn in, and
    its log."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    deployment_id: str
    name: str | None = None
    model: dict[str, Any]
    graph: EdgeGraph
    # What a GPU without 16-bit shaders (WebGPU's ``shader-f16``) runs instead of an FP16 graph: the
    # version's own FP32 graph. None when there is nothing to fall back to (FP32 already, or a model
    # trained at FP16).
    fallback: EdgeGraph | None = None
    config: dict[str, Any]
    inference_config: dict[str, Any] = Field(default_factory=dict)
    visualization: dict[str, Any] = Field(default_factory=dict)
    log: EdgeLog | None = None
    expires_at: datetime


class EdgeStreamModel(BaseModel):
    """One model of an edge stream, in its spec's order: its ONNX graph (a URL good for 60 minutes, and the key to cache
    its bytes by) and the config its engine reads it by."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    id: str
    model_id: str
    name: str | None = None
    model_type: str | None = None
    architecture: str | None = None
    precision: str
    version_id: str
    graph: EdgeGraph
    # The FP32 graph a GPU without 16-bit shaders runs instead of an FP16 one (None: nothing to fall back to).
    fallback: EdgeGraph | None = None
    config: dict[str, Any]


class EdgeStreamSession(BaseModel):
    """A stream of an EDGE deployment (:meth:`~pictograph.resources.deployments.Deployments.edge_stream`) or workflow
    (:class:`~pictograph.models.workflow.WorkflowEdgeSession`): what a browser - or a client of your own - runs it with
    in the browser's edge engine. Its ``spec`` (its one source this session's), each of its ``models``, its ``outputs`` as
    resolved, its own ``token`` (good until ``expires_at``: its batches' Bearer), ``events_url`` (a path on the API:
    where its events and its end go), its ``log`` and its watermark (``mark``: base64 bytes, or None). Its stream runs
    at most ``max_seconds``; each model's graph URL lapses at ``graphs_expire_at``."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    token: str
    endpoint_id: str
    spec: dict[str, Any]
    models: list[EdgeStreamModel]
    outputs: dict[str, Any] | None = None
    captures: dict[str, Any] | None = None
    events_url: str
    log: EdgeLog | None = None
    mark: dict[str, Any] | None = None
    opened_at: datetime | None = None
    max_seconds: int
    expires_at: datetime
    graphs_expire_at: datetime | None = None


# Where a stream's video comes from: ``"whip"`` - you send it (a browser's camera, OBS, GStreamer,
# any WHIP client) - or a camera the deployment connects to: ``"rtsp"`` (``rtsp://`` / ``rtsps://``)
# or ``"whep"`` (a WebRTC camera's ``https://`` WHEP URL).
StreamKind = Literal["whip", "rtsp", "whep"]


class StreamLatency(BaseModel):
    """How long one frame of a stream took, in milliseconds (None when not reported)."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    # From the frame's capture to its result, on the camera's clock.
    total: float | None = None
    # From the frame's arrival at the deployment to its result.
    engine: float | None = None
    # The model's share of ``engine``.
    inference: float | None = None


class StreamPaths(BaseModel):
    """A stream's URL paths, on its deployment's endpoint (the host of its ``endpoint_url``)."""

    model_config = ConfigDict(extra="ignore")

    session: str
    whep: str
    overlay: str
    results: str
    # Only a ``"whip"`` stream has one: where its video is sent.
    whip: str | None = None
    # Its live view's pictures sent or not (``set_stream``); an endpoint from before has none.
    stream: str | None = None
    # Its whole-frame models' confidence moved live (``set_confidence``); an endpoint from before has none.
    confidence: str | None = None


class OpenedStream(BaseModel):
    """What opening a stream answers (``POST {sessions}``)."""

    model_config = ConfigDict(extra="ignore")

    session: str
    kind: str
    overlay: bool = True
    # Whether its live view's pictures are sent (off: the engine draws and encodes none until ``set_stream(True)``).
    stream: bool = True
    # The streams the deployment runs at once.
    stream_limit: int = 0
    # Seconds a stream lasts with nothing reading or sending.
    idle_timeout_s: int = 0
    opened_at: datetime | None = None
    # When the stream ends on its own (four hours after it opened).
    expires_at: datetime | None = None
    # The ICE servers a WebRTC client connects with.
    ice_servers: list[dict[str, Any]] = Field(default_factory=list)
    # Whether it runs elsewhere in the US: its deployment's region had no GPU free for 30 seconds.
    fallback: bool = False
    # What it writes beside its log (a workflow endpoint's stream: its outputs as resolved; None: its log alone).
    outputs: dict[str, Any] | None = None
    # The confidence its whole-frame models started at (``set_confidence`` moves it); None: an endpoint from before.
    confidence: float | None = None
    paths: StreamPaths


class StreamState(BaseModel):
    """A stream's state, as its deployment reports it."""

    model_config = ConfigDict(extra="ignore")

    session: str
    kind: str
    opened_at: datetime | None = None
    expires_at: datetime | None = None
    # Whether it runs elsewhere in the US: its deployment's region had no GPU free for 30 seconds.
    fallback: bool = False
    # The engine's own account of the stream: ``status``, ``uptime_s``, ``frame_messages``, the video
    # it receives (``whip``), the people watching it (``whep``), ``overlay`` and ``stream``.
    engine: dict[str, Any] = Field(default_factory=dict)


class DeploymentQuote(BaseModel):
    """What a deployment costs while it is up, before creating it, in micro-USD.

    ``min_containers`` containers stay up and are billed whether or not requests arrive; up to
    ``max_containers`` run while load needs them. Scale to zero (``min_containers=0``) bills
    only while a container is up.
    """

    model_config = ConfigDict(extra="ignore")

    # One container's price per minute.
    rate_per_min_micro_usd: int
    # One container's price per hour.
    container_cost_per_hour_micro_usd: int | None = None
    # Its warm cost per hour and per day: the containers kept up (one container's when it
    # scales to zero).
    cost_per_hour_micro_usd: int
    cost_per_day_micro_usd: int
    # The containers kept up, exactly: 0 when it scales to zero.
    warm_cost_per_hour_micro_usd: int | None = None
    warm_cost_per_day_micro_usd: int | None = None
    # Every container up to ``max_containers`` running.
    max_cost_per_hour_micro_usd: int | None = None
    # A GiB of its requests' data transfer (each image sent and its answer), on top of the
    # uptime - the same in every region and on every GPU.
    transfer_per_gib_micro_usd: int | None = None
    scale_to_zero: bool
    billing_note: str


class DeploymentComputeOption(BaseModel):
    """A GPU tier a deployment runs on: its container and its price (one container)."""

    model_config = ConfigDict(extra="ignore")

    key: str
    label: str
    compute_type: ComputeType | str = "gpu"
    gpu_type: str | None = None  # a str for the same reason as ``Deployment.gpu_type``
    is_gpu: bool = True
    description: str = ""
    vram_gb: int | None = None  # the GPU's memory in GB (16 on a T4)
    # The container's CPU cores and memory beside its GPU.
    cpu_cores: float | None = None
    memory_gib: float | None = None
    rate_per_min_micro_usd: int
    cost_per_hour_micro_usd: int | None = None


class DeploymentComputePrecision(BaseModel):
    """A precision a deployment's TensorRT engine can be built at, with its label."""

    model_config = ConfigDict(extra="ignore")

    # ``"fp32"`` or ``"fp16"`` - a string, so a precision added later never breaks a read.
    precision: str
    label: str
    description: str = ""


class DeploymentRegion(BaseModel):
    """A region a deployment can run in."""

    model_config = ConfigDict(extra="ignore")

    id: str  # ``"us-east"`` / ``"us-west"`` - what ``create(region=...)`` takes
    label: str  # ``"US East"``
    location: str = ""  # where its requests enter: ``"Virginia"``, ``"Oregon"``
    # Its gateway's ping, reached as a request to a deployment there is: time it to find the region nearest you (the
    # app does). None when the server has no gateway host configured.
    ping_url: str | None = None


class DeploymentComputeOptions(BaseModel):
    """What a deployment may run with: the regions (and the one these prices are for), each GPU
    tier (its container and price there) and each precision its engine is built at, the default
    first."""

    model_config = ConfigDict(extra="ignore")

    region: str | None = None
    regions: list[DeploymentRegion] = Field(default_factory=list)
    options: list[DeploymentComputeOption] = Field(default_factory=list)
    precisions: list[DeploymentComputePrecision] = Field(default_factory=list)
    # A GiB of a deployment's data transfer, in micro-USD: the same on every tier and region.
    transfer_per_gib_micro_usd: int | None = None
