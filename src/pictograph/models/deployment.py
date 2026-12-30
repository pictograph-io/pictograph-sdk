"""Deployment Pydantic models - an org-level inference deployment.

A deployment serves one trained model behind a token-guarded endpoint, on a GPU (a T4, L4 or
A100), as a TensorRT engine built from the model's ONNX graph, at the deployment's precision.
Created via :meth:`pictograph.resources.deployments.Deployments.create`, a deployment is
``provisioning`` until the server is up - about a minute when the model's engine is already built
for that GPU and precision; a model's first deployment on a GPU at a precision builds the engine
first, a few minutes, reported on :attr:`Deployment.engine_build` - and then ``active``. Wait for
``active`` with :meth:`~pictograph.resources.deployments.Deployments.wait_until_active`, then call
the endpoint directly with :class:`pictograph.resources._deployment_client.DeploymentClient`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from pictograph.models.engine_build import EngineBuild

# What a deployment REPORTS running on. Every deployment runs on a GPU; ``"cpu"`` still parses
# because a deployment made before the GPU-only engine reports ``"cpu"`` (such a deployment cannot
# be resumed: deploy the model again on a GPU).
ComputeType = Literal["cpu", "gpu"]
# The GPU tiers a deployment can be CREATED on (``compute_options().options`` lists them with
# their prices). There is no CPU tier: the engine is TensorRT, which needs a GPU.
DeploymentGpuType = Literal["t4", "l4", "a100"]
# The precision a deployment's TensorRT engine is built at. ``"fp16"`` (the default) is faster and
# accuracy-equivalent, not output-identical; ``"fp32"`` serves the model as trained.
# ``compute_options().precisions`` lists them in the server's words.
DeploymentPrecision = Literal["fp32", "fp16"]
# Where a deployment runs, chosen at create: ``"cloud"`` (the default) - on a GPU in the
# deployment's region, billed by the minute while up, an endpoint any camera or service calls - or
# ``"edge"`` - in the browser of whoever opens the deployment, on that device's own GPU (WebGPU):
# no region, GPU, scaling, endpoint or token, nothing billed for compute.
DeploymentEnvironment = Literal["cloud", "edge"]
# ``"draft"`` is a workflow's endpoint's alone (no app yet: :attr:`pictograph.models.workflow.WorkflowEndpoint.status`);
# a model's deployment is never a draft.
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
    """What an ``active`` deployment is doing right now, as read by Pictograph at ``checked_at``.

    ``state`` is one of:

    * ``"live"`` - a container is up and serving (``containers`` of them);
    * ``"starting"`` - a container is being created (``creating`` of them): the engine is loading;
    * ``"waiting"`` - a request is waiting and no GPU has been found for that request yet, since
      ``waiting_since`` (or a warm minimum has no container yet);
    * ``"asleep"`` - scaled to zero: the next request wakes the deployment, and pays the cold
      start;
    * ``"unknown"`` - the state could not be read in time; read the deployment again.

    Reading the state never wakes the deployment: the state is read from the platform, never by
    calling the deployment. ``state`` is a ``str``, so a state added later still parses - compare
    against the words above rather than assuming they are all there is.
    """

    model_config = ConfigDict(extra="ignore")

    state: str
    # Containers up and serving, and containers being created (their engine loading).
    containers: int = 0
    creating: int = 0
    # Containers serving the deployment's stream sessions - never counted in ``containers`` or
    # ``state``, which are about requests.
    streams: int = 0
    # Of ``containers``, those running elsewhere in the US because the deployment's region had no
    # GPU free for 30 seconds (``Deployment.region_fallback``).
    fallback: int = 0
    # When a request began waiting for a container (``"waiting"``), else None.
    waiting_since: datetime | None = None
    # When Pictograph read this (UTC).
    checked_at: datetime | None = None


class LiveOutputCounts(BaseModel):
    """What an endpoint's live outputs did, every outcome counted: the captures and the webhook of
    a workflow endpoint's streams, or the Passive and Active captures of a model deployment's
    streams (``Deployment.live_outputs``)."""

    model_config = ConfigDict(extra="ignore")

    # The events the endpoint's streams sent (for a deployment: each frame the captures took).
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
    # The model version the deployment serves: the model's current version when the deployment was
    # created or last resumed.
    version_id: str | None = None
    name: str
    # The deployment's README (Markdown), as written in the deployment's settings or with
    # ``deployments.update``; None without a README.
    readme: str | None = None
    status: DeploymentStatus | str
    # ``"cloud"`` or ``"edge"`` (:data:`DeploymentEnvironment`). A ``str``: an environment added
    # later must not break a read.
    environment: str = "cloud"
    # The region the deployment runs in - ``"us-east"`` or ``"us-west"``
    # (``compute_options().regions``): the endpoint takes requests there and the containers run
    # there. Set at create, never changed.
    region: str | None = None
    # ``"gpu"`` for every deployment; ``"cpu"`` only on one made before the GPU-only engine.
    compute_type: ComputeType | str = "gpu"
    # The GPU tier the deployment runs on. A ``str``, not ``DeploymentGpuType``: a deployment made
    # before a tier was retired still reports that tier, and a tier added later must not break a
    # read.
    gpu_type: str | None = None
    # The precision the TensorRT engine is built at (``"fp32"`` or ``"fp16"``). A ``str`` for
    # the same reason as ``gpu_type``.
    precision: str = "fp32"
    min_containers: int
    max_containers: int
    scaledown_window: int
    # What the Passive and Active captures of the deployment's streams did
    # (``open_stream(outputs=...)``, ``edge_stream(outputs=...)``): the frames saved and not (why),
    # since they first acted. None until the first.
    live_outputs: LiveOutputCounts | None = None
    # The request ceiling: requests a minute past which the endpoint answers 429
    # (``RateLimitError``, with ``Retry-After``). None - the default - is no ceiling: the cost is
    # bounded by ``max_containers`` and your budget. Set with ``create(rate_limit_rpm=...)`` or
    # ``update``.
    rate_limit_rpm: int | None = None
    endpoint_url: str | None = None
    auth_token_prefix: str | None = None
    inference_config: dict[str, Any] = Field(default_factory=dict)
    # The TensorRT engine build a provisioning deployment waits on: ``state`` ``"building"``
    # while the model's first engine for this GPU and precision is built (with an estimate when
    # there is history), ``"built"`` afterwards. None when the engine was already stored.
    engine_build: EngineBuild | None = None
    # Why a deployment is ``failed`` (the provisioning could not start, or the engine could
    # not be built); None otherwise.
    error_message: str | None = None
    # One container's price per minute, in micro-USD.
    cost_rate_per_min: int = 0
    # What the deployment costs per hour while up, in micro-USD: the warm containers' cost (one
    # container's when the deployment scales to zero).
    cost_per_hour_micro_usd: int | None = None
    # What the deployment costs per hour with every container up to ``max_containers`` running.
    max_cost_per_hour_micro_usd: int | None = None
    # A GiB of the requests' data transfer (each image sent through the endpoint and the
    # answer), billed on top of the uptime.
    transfer_per_gib_micro_usd: int | None = None
    # What the deployment has cost so far, in micro-USD: the uptime and the data transfer.
    accrued_cost_micro_usd: int = 0
    uptime_seconds: int = 0
    # The data transfer so far: the bytes the answered requests sent through the endpoint (each
    # image and the answer), and their part of ``accrued_cost_micro_usd``. Billed per GiB
    # (``quote().transfer_per_gib_micro_usd``), a few minutes behind the requests.
    transfer_bytes: int = 0
    transfer_cost_micro_usd: int = 0
    # The requests the gateway has served for the deployment.
    metrics: DeploymentMetrics | None = None
    # What the deployment is doing right now - live, starting, waiting for a GPU, asleep - while
    # ``active``; None otherwise. Reading ``runtime`` never wakes the deployment.
    runtime: DeploymentRuntime | None = None
    # The streams the deployment runs at once: ``max_containers`` times the stream sessions each
    # container holds. 0 for a deployment made before streams, until that deployment is paused and
    # resumed.
    stream_limit: int = 0
    # Whether a request or a stream that finds no GPU free in the deployment's region for 30
    # seconds is also offered the rest of the US (and served from wherever a GPU is found first):
    # every deployment has this fallback once next deployed.
    region_fallback: bool = False
    # Whether the deployment has a log now: the current deploy's (each deploy logs anew; a pause
    # ends the log). None from a server of before 1.69.164's.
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
            "The deployment's bearer token. The API returns the token only here; a member can "
            "reveal the token again in the app. None for an edge deployment, which nothing calls."
        ),
    )


class EdgeGraph(BaseModel):
    """An edge deployment's ONNX graph: a download URL (good for 60 minutes), the graph's size, and
    the key to cache the graph by (the bytes under one key never change)."""

    model_config = ConfigDict(extra="ignore")

    url: str
    filename: str
    bytes: int
    precision: str
    cache_key: str


class EdgeLog(BaseModel):
    """Where an edge deployment's engine writes the log: the log's ``/batches`` URL, this
    session's token and the streams the organization's plan logs."""

    model_config = ConfigDict(extra="ignore")

    url: str
    session: str
    token: str
    streams: list[str]
    log_frames: bool


class EdgeSession(BaseModel):
    """What a browser runs an edge deployment with (``deployments.edge_session``): the model's
    graph, the config the engine reads the graph by, the inference defaults, the look the live view
    is drawn in, and the log."""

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
    """One model of an edge stream, in the order of the stream's spec: the model's ONNX graph (a
    URL good for 60 minutes, and the key to cache the graph's bytes by) and the config the engine
    reads the graph by."""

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
    """A stream of an EDGE deployment
    (:meth:`~pictograph.resources.deployments.Deployments.edge_stream`) or workflow
    (:class:`~pictograph.models.workflow.WorkflowEdgeSession`): what a browser - or a client of your
    own - runs the stream with in the browser's edge engine. The session carries the ``spec`` (whose
    one source is this session's), each of the ``models``, the ``outputs`` as resolved, the
    session's own ``token`` (good until ``expires_at``: the Bearer of the batches sent to
    ``events_url``), ``events_url`` (a path on the API: where the stream's events and end go), the
    ``log`` and the watermark (``mark``: base64 bytes, or None). The stream runs at most
    ``max_seconds``; each model's graph URL lapses at ``graphs_expire_at``."""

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


# Where a stream's video comes from: ``"whip"`` - you send the video (a browser's camera, OBS,
# GStreamer, any WHIP client) - or a camera the deployment connects to: ``"rtsp"`` (``rtsp://`` /
# ``rtsps://``) or ``"whep"`` (a WebRTC camera's ``https://`` WHEP URL).
StreamKind = Literal["whip", "rtsp", "whep"]


class StreamLatency(BaseModel):
    """How long one frame of a stream took, in milliseconds (None when not reported)."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    # From the frame's capture to the frame's result, on the camera's clock.
    total: float | None = None
    # From the frame's arrival at the deployment to the frame's result.
    engine: float | None = None
    # The model's share of ``engine``.
    inference: float | None = None


class StreamPaths(BaseModel):
    """A stream's URL paths, on the deployment's endpoint (the host of the deployment's
    ``endpoint_url``)."""

    model_config = ConfigDict(extra="ignore")

    session: str
    whep: str
    overlay: str
    results: str
    # Where the video is sent; only a ``"whip"`` stream has this path.
    whip: str | None = None
    # The path that turns the live view's pictures on or off (``set_stream``); an endpoint from
    # before has none.
    stream: str | None = None
    # The path that moves the whole-frame models' confidence live (``set_confidence``); an endpoint
    # from before has none.
    confidence: str | None = None


class OpenedStream(BaseModel):
    """What opening a stream answers (``POST {sessions}``)."""

    model_config = ConfigDict(extra="ignore")

    session: str
    kind: str
    overlay: bool = True
    # Whether the live view's pictures are sent (off: the engine draws and encodes none until
    # ``set_stream(True)``).
    stream: bool = True
    # The streams the deployment runs at once.
    stream_limit: int = 0
    # Seconds a stream lasts with nothing reading or sending.
    idle_timeout_s: int = 0
    opened_at: datetime | None = None
    # When the stream ends on its own (four hours after opening).
    expires_at: datetime | None = None
    # The ICE servers a WebRTC client connects with.
    ice_servers: list[dict[str, Any]] = Field(default_factory=list)
    # Whether the stream runs elsewhere in the US: the deployment's region had no GPU free for 30
    # seconds.
    fallback: bool = False
    # What the stream writes beside the log (a workflow endpoint's stream: the outputs as resolved;
    # None: the log alone).
    outputs: dict[str, Any] | None = None
    # The confidence the whole-frame models started at (``set_confidence`` moves the confidence);
    # None: an endpoint from before.
    confidence: float | None = None
    paths: StreamPaths


class StreamState(BaseModel):
    """A stream's state, as reported by the deployment."""

    model_config = ConfigDict(extra="ignore")

    session: str
    kind: str
    opened_at: datetime | None = None
    expires_at: datetime | None = None
    # Whether the stream runs elsewhere in the US: the deployment's region had no GPU free for 30
    # seconds.
    fallback: bool = False
    # The engine's own account of the stream: ``status``, ``uptime_s``, ``frame_messages``, the video
    # received (``whip``), the people watching (``whep``), ``overlay`` and ``stream``.
    engine: dict[str, Any] = Field(default_factory=dict)


class DeploymentQuote(BaseModel):
    """What a deployment would cost while up, before you create one, in micro-USD.

    ``min_containers`` containers stay up and are billed whether or not requests arrive; up to
    ``max_containers`` run while load needs them. Scale to zero (``min_containers=0``) bills
    only while a container is up.
    """

    model_config = ConfigDict(extra="ignore")

    # One container's price per minute.
    rate_per_min_micro_usd: int
    # One container's price per hour.
    container_cost_per_hour_micro_usd: int | None = None
    # The warm cost per hour and per day: the containers kept up (one container's when the
    # deployment scales to zero).
    cost_per_hour_micro_usd: int
    cost_per_day_micro_usd: int
    # The containers kept up, exactly: 0 when the deployment scales to zero.
    warm_cost_per_hour_micro_usd: int | None = None
    warm_cost_per_day_micro_usd: int | None = None
    # Every container up to ``max_containers`` running.
    max_cost_per_hour_micro_usd: int | None = None
    # A GiB of the requests' data transfer (each image sent and the answer), on top of the
    # uptime - the same in every region and on every GPU.
    transfer_per_gib_micro_usd: int | None = None
    scale_to_zero: bool
    billing_note: str


class DeploymentComputeOption(BaseModel):
    """A GPU tier a deployment runs on: the tier's container and the price of one container."""

    model_config = ConfigDict(extra="ignore")

    key: str
    label: str
    compute_type: ComputeType | str = "gpu"
    gpu_type: str | None = None  # a str for the same reason as ``Deployment.gpu_type``
    is_gpu: bool = True
    description: str = ""
    vram_gb: int | None = None  # the GPU's memory in GB (16 on a T4)
    # The container's CPU cores and memory beside the GPU.
    cpu_cores: float | None = None
    memory_gib: float | None = None
    rate_per_min_micro_usd: int
    cost_per_hour_micro_usd: int | None = None


class DeploymentComputePrecision(BaseModel):
    """A precision a deployment's TensorRT engine can be built at, with the precision's label."""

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
    location: str = ""  # where the region's requests enter: ``"Virginia"``, ``"Oregon"``
    # The ping of the region's gateway, reached as a request to a deployment there is: time the ping
    # to find the region nearest you (the app does). None when the server has no gateway host
    # configured.
    ping_url: str | None = None


class DeploymentComputeOptions(BaseModel):
    """What a deployment may run with: the regions (and the one these prices are for), each GPU
    tier (the container and the price there) and each precision an engine can be built at, the
    default first."""

    model_config = ConfigDict(extra="ignore")

    region: str | None = None
    regions: list[DeploymentRegion] = Field(default_factory=list)
    options: list[DeploymentComputeOption] = Field(default_factory=list)
    precisions: list[DeploymentComputePrecision] = Field(default_factory=list)
    # A GiB of a deployment's data transfer, in micro-USD: the same on every tier and region.
    transfer_per_gib_micro_usd: int | None = None
