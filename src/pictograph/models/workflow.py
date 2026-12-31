"""Workflow Pydantic models - node-graph pipelines and their runs.

"Workflow" means exactly one thing in this SDK: the graph-editor feature modelled
here - a saved DAG (source → model → filter → track → measure → sink) run over an
image, video, or dataset, accessed via ``client.workflows``.

A workflow is also served LIVE, on the workflow's :class:`WorkflowEndpoint`: a stream - a camera, a
video you send over WebRTC - runs through every block a frame passes (the workflow's models, Filter,
tracker, lines and zones, Condition), each frame's results coming back once the frame is processed,
the annotated video watchable as the stream plays.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# A run's engine builds: the record a provisioning deployment carries too.
from pictograph.models.deployment import (
    DeploymentEnvironment,
    DeploymentRegion,
    DeploymentRuntime,
    DeploymentStatus,
    EdgeStreamModel,
    EdgeStreamSession,
    LiveOutputCounts,
)
from pictograph.models.engine_build import EngineBuild

WorkflowStatus = Literal["draft", "ready", "archived"]
WorkflowRunStatus = Literal["queued", "processing", "completed", "error", "cancelled"]
# Which runs a listing keeps: every run, a file run (a video, an image, a dataset), or a stream session.
WorkflowRunsKind = Literal["all", "file", "stream"]


class WorkflowCompute(BaseModel):
    """What a workflow's runs run on: the GPU.

    ``gpu`` is ``"t4"`` (16 GB, the default) or ``"l4"`` (24 GB) - the inference GPUs with a video
    encoder; a run is billed per measured second at the GPU's rate. Each Model block holds its own
    precision, in the block's config: ``{"precision": "fp16"}`` runs the model at half precision
    (faster, accuracy-equivalent, not output-identical); ``"fp32"``, the default, runs the model as
    trained. A string, not a literal, so a new tier never breaks an older SDK.
    """

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    gpu: str = "t4"


class WorkflowRunCompute(BaseModel):
    """What a run ran with: the GPU, and the precision the model ran at."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    gpu: str = "t4"
    precision: str = "fp32"


class WorkflowRunSource(BaseModel):
    """What a run ran over: ``kind`` is ``"video"``, ``"image"``, ``"dataset"``, ``"export"`` or
    ``"stream"``, and a stream's ``via`` is ``"whip"`` (video sent to the stream, such as a
    browser's camera), ``"rtsp"`` or ``"whep"`` (a camera the stream pulled from). Strings, so a
    kind added later still parses.

    A file run also names the input: ``name`` (a file's own, a dataset's, an export's) and
    ``input``, the input as :class:`WorkflowRunInput`'s fields - give ``input`` to
    :meth:`~pictograph.resources.workflows.Workflows.run` to run the same input again. Both ``None``
    for a stream (and a run from before inputs were recorded)."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    kind: str
    via: str | None = None
    name: str | None = None
    input: dict[str, Any] | None = None


class WorkflowComputeGpu(BaseModel):
    """A GPU a workflow may run on, as listed by
    :meth:`~pictograph.resources.workflows.Workflows.compute_options`."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    gpu: str
    label: str
    # The GPU's memory in GB (16 on a T4): what decides whether a model fits. ``description`` says
    # the same in words ("16 GB VRAM").
    vram_gb: int | None = None
    description: str = ""
    # The price of one container of a workflow's endpoint on this GPU, a minute and an hour (µUSD),
    # in the options' region, as set by the server - a workflow's runs and streams are the
    # endpoint's held compute (B579 slice 5).
    rate_per_min_micro_usd: int = 0
    cost_per_hour_micro_usd: int = 0


class WorkflowComputePrecision(BaseModel):
    """A precision a Model block may take (``precision`` in the block's config)."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    precision: str
    label: str
    description: str = ""


class WorkflowComputeOptions(BaseModel):
    """A workflow's compute choices, priced in one region: each GPU with its memory and price, each
    precision a Model block may take, the default, and every region."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    gpus: list[WorkflowComputeGpu] = Field(default_factory=list)
    precisions: list[WorkflowComputePrecision] = Field(default_factory=list)
    default: WorkflowCompute = Field(default_factory=WorkflowCompute)
    # The region these prices are for, and every region (``id``, ``label``, ``location``).
    region: str | None = None
    regions: list[DeploymentRegion] = Field(default_factory=list)
    # The price of a GiB of the workflow's streams' data transfer (µUSD).
    transfer_per_gib_micro_usd: int | None = None


class WorkflowIssue(BaseModel):
    """One issue with a graph: ``severity`` ``"error"`` (a run would be refused) or ``"warning"``,
    the ``code`` and ``message``, and the block (``node_id``; None for the whole graph)."""

    model_config = ConfigDict(extra="ignore")

    code: str
    message: str
    node_id: str | None = None
    severity: str = "error"


class WorkflowValidation(BaseModel):
    """Whether a run of a graph would start: ``valid`` when no issue is an error, and every issue."""

    model_config = ConfigDict(extra="ignore")

    valid: bool
    issues: list[WorkflowIssue] = Field(default_factory=list)

    @property
    def errors(self) -> list[WorkflowIssue]:
        """The issues that stop a run."""
        return [i for i in self.issues if i.severity == "error"]


class WorkflowNodeField(BaseModel):
    """One setting of a block's config: the ``key``, JSON ``type``, whether a run needs the setting
    (``True``, or when, in words), the ``default``, allowed ``values``, a ``note`` and nested
    ``fields``."""

    model_config = ConfigDict(extra="ignore")

    key: str
    type: str
    required: bool | str = False
    default: Any = None
    values: list[Any] | None = None
    #: The least and the most a number may be, where the setting has bounds.
    min: float | None = None
    max: float | None = None
    note: str = ""
    fields: list[WorkflowNodeField] | None = None


class WorkflowNodeCard(BaseModel):
    """One block type: the port the block takes (``inputs``) and emits (``output``; None for a
    sink), the block types that may be connected to it (``takes``; empty from a server that does
    not say), a new block's config (``new_block``), the settings (``fields``) and the validation
    ``rules``."""

    model_config = ConfigDict(extra="ignore")

    type: str
    label: str
    summary: str
    inputs: list[str] = Field(default_factory=list)
    output: str | None = None
    takes: list[str] = Field(default_factory=list)
    new_block: dict[str, Any] = Field(default_factory=dict)
    fields: list[WorkflowNodeField] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)


class WorkflowNodeCatalog(BaseModel):
    """Every block type (``nodes``, in the editor's order) and how a graph is written (``graph``)."""

    model_config = ConfigDict(extra="ignore")

    graph: dict[str, Any] = Field(default_factory=dict)
    nodes: list[WorkflowNodeCard] = Field(default_factory=list)

    def card(self, block: str) -> WorkflowNodeCard:
        """The card of the block type ``block`` (``"measure"``, ...); ``KeyError`` when there is none."""
        for node in self.nodes:
            if node.type == block:
                return node
        raise KeyError(f"No block type {block!r}. Blocks: {', '.join(n.type for n in self.nodes)}.")


class WorkflowSampleCredit(BaseModel):
    """Who made a sample video, and the license the video is shared under."""

    model_config = ConfigDict(extra="ignore")

    by: str
    license: str
    url: str
    # True for a clip no camera filmed: a generated one.
    generated: bool = False


class WorkflowSample(BaseModel):
    """The video a template runs on first: ``video`` is the clip's public URL, ``frame`` a picture of the clip that the
    template's lines and zones are drawn on."""

    model_config = ConfigDict(extra="ignore")

    name: str
    seconds: float
    width: int
    height: int
    credit: WorkflowSampleCredit
    video: str
    frame: str


class WorkflowTemplate(BaseModel):
    """A template from the app's "New workflow" list, with the template's graph;
    ``client.workflows.create(name, template_key=key)`` starts from the template."""

    model_config = ConfigDict(extra="ignore")

    key: str
    title: str
    description: str
    graph: dict[str, Any] = Field(default_factory=dict)
    # The public models a workflow made from the template runs, by Model or Read block:
    # ``{"model": "pictograph-research/kestrl-people-vehicles-m"}``. Empty: the workflow needs a model of yours.
    models: dict[str, str] = Field(default_factory=dict)
    # The video the workflow can run on at once (None: the template has none).
    sample: WorkflowSample | None = None


class WorkflowLiveMeasure(BaseModel):
    """A line or zone of a workflow's live stream, named by ``id`` in each frame's ``measures``."""

    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    # ``"line"`` or ``"zone"``; a zone counts ``"occupancy"`` or ``"dwell"``, a line ``"line_cross"``.
    kind: str
    measure: str
    # The workflow's label for the line or zone: L1, L2, ... and P1, P2, ...
    label: str
    # The colour the overlay draws the line or zone in (``"#38bdf8"``).
    color: str | None = None


class WorkflowLiveModel(BaseModel):
    """A model a workflow's live stream runs: one per Model block's model at the block's
    precision."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    model_id: str
    name: str
    # ``"fp32"`` or ``"fp16"``: the Model block's own.
    precision: str = "fp32"
    model_type: str | None = None


class WorkflowLiveEvent(BaseModel):
    """An event a workflow offers: Event capture and a webhook pick the event by ``key``, and the
    workflow's log names the event by ``trigger``. Passive capture is an event too (kind
    ``"passive"``)."""

    model_config = ConfigDict(extra="ignore")

    # The event's trigger in the workflow's log (each event record's ``trigger``):
    # ``"<kind>-<8 hex>"``.
    trigger: str
    # What a run's outputs pick the event by: ``"crossing:<measure node>:<geometry>"``,
    # ``"entry:..."``, ``"exit:..."``, ``"dwell:..."``, ``"appearance:<class>"`` /
    # ``"appearance:*"``, ``"condition"``; ``"passive"``.
    key: str
    # ``"crossing"``, ``"entry"``, ``"exit"``, ``"dwell"``, ``"appearance"``, ``"condition"`` or ``"passive"``.
    kind: str
    # What a person reads (``"Crossing · Gate"``, ``"Appearance · person"``, ``"Passive capture"``).
    name: str


class WorkflowLiveOutputs(LiveOutputCounts):
    """What a workflow endpoint's live outputs did, every outcome counted: the captures, the webhook, and the
    questions and alerts of the workflow's Ask and Alert blocks."""

    # Questions asked, the ones none of the answers was likely enough for, and the ones not asked
    # (``last_not_asked_reason`` says why).
    asked: int = 0
    unsure: int = 0
    not_asked: int = 0
    # Alerts sent, what came within a quiet time and was told with one, and the alerts that reached nobody
    # (``last_not_told_reason``: none of the block's channels was there and on).
    alerts: int = 0
    alerts_held: int = 0
    not_told: int = 0
    last_not_asked_reason: str | None = None
    last_not_asked_at: datetime | None = None
    last_not_told_reason: str | None = None
    last_not_told_at: datetime | None = None


class WorkflowLive(BaseModel):
    """What a workflow's live stream runs and draws: the models, lines and zones, classes (each with
    its drawing colour and annotation type) and the events the workflow offers (``events``)."""

    model_config = ConfigDict(extra="ignore")

    models: list[WorkflowLiveModel] = Field(default_factory=list)
    measures: list[WorkflowLiveMeasure] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)
    class_colors: dict[str, str] = Field(default_factory=dict)
    class_types: dict[str, str] = Field(default_factory=dict)
    events: list[WorkflowLiveEvent] = Field(default_factory=list)


class WorkflowEndpoint(BaseModel):
    """A workflow's endpoint: where the workflow's file and dataset runs and live streams run, in
    the endpoint's region.

    Made with the workflow (:meth:`~pictograph.resources.workflows.Workflows.create`; a workflow
    made before endpoints were made with workflows gets an endpoint at the first run, or from
    :meth:`~pictograph.resources.workflows.Workflows.deploy`). The endpoint's ``status``:

    * ``"draft"`` - nothing running yet: the workflow has nothing to run (``error_message`` says
      why: no model); the save that makes the workflow runnable deploys the endpoint;
    * ``"provisioning"`` - being deployed (``engine_build`` while a model's TensorRT engine is built);
    * ``"active"`` - deployed; ``runtime.state`` says what the endpoint is doing now (``"live"``,
      ``"starting"``, ``"waiting"``, ``"asleep"``);
    * ``"paused"`` - stopped by you (or at a zero balance): streams and runs are refused until the
      endpoint is resumed;
    * ``"failed"`` - the deploy failed (``error_message``).

    A save is live at the endpoint's next stream and run; a save that needs another model, precision
    or GPU deploys the endpoint again. A workflow that cannot stream as saved (a SAM3 block) runs
    files alone there (``streams`` False) - or keeps streaming the last live version - with
    ``error_message`` saying why. The endpoint is billed as a deployment is: for the compute held
    while a run or a stream runs.

    The ``environment`` is fixed when the workflow is made: ``"cloud"`` (all of the above) or
    ``"edge"`` - the workflow runs in the browser of whoever opens the workflow's Run view, on that
    device's own GPU. Nothing is deployed, held or billed for an edge workflow. The endpoint is
    ``"active"`` whenever the workflow can run (``"draft"``, saying why, when the workflow cannot -
    a SAM 3 block never runs on a live stream), and streams open with
    :meth:`~pictograph.resources.workflows.Workflows.edge_session` (an edge workflow has no endpoint
    URL, token, region, GPU or autoscaling; a file or dataset run is a cloud workflow's).
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    status: DeploymentStatus | str
    # Where the workflow runs: "cloud" (the endpoint's GPU, in the endpoint's region) or "edge" (the
    # browser that opens the workflow, on that device's GPU).
    environment: DeploymentEnvironment | str = "cloud"
    region: str | None = None
    gpu_type: str | None = None
    min_containers: int = 0
    max_containers: int = 1
    # Seconds the last container stays up after the last run or stream ends.
    scaledown_window: int = 60
    # Where the workflow's streams open: the workflow's ``/sessions`` on the region's endpoint. The
    # URL takes streams, never a predict (connect with
    # :meth:`~pictograph.resources.workflows.Workflows.connect`).
    endpoint_url: str | None = None
    auth_token_prefix: str | None = None
    error_message: str | None = None
    engine_build: EngineBuild | None = None
    # The streams the endpoint runs at once (0 until deployed): the maximum containers x the streams
    # each container holds.
    stream_limit: int = 0
    # The file and dataset runs at once: one a container, up to the maximum containers.
    run_limit: int = 0
    # Whether a stream or a run that finds no GPU free in the endpoint's region for 30 seconds is
    # also offered the rest of the US (and runs wherever a GPU is found first): every endpoint has
    # this fallback once next deployed.
    region_fallback: bool = False
    # Whether the workflow can stream as saved (False: the endpoint runs files only -
    # ``error_message`` says why).
    streams: bool = True
    # Whether the endpoint has ever been deployed (the region is fixed from then on).
    deployed: bool = False
    # Whether the live streams have a log now: the current deploy's (a draft never deployed, or a
    # paused endpoint, has none - ``live_log`` raises ``no_log``). None from a server of before
    # 1.69.164's.
    logged: bool | None = None
    live: WorkflowLive = Field(default_factory=WorkflowLive)
    # What the live outputs did (webhook deliveries, frames saved into a dataset): None until they
    # first act.
    live_outputs: WorkflowLiveOutputs | None = None
    # What the endpoint is doing now (``active`` only): the containers serve the endpoint's streams.
    runtime: DeploymentRuntime | None = None
    cost_per_hour_micro_usd: int = 0
    max_cost_per_hour_micro_usd: int = 0
    transfer_per_gib_micro_usd: int | None = None
    accrued_cost_micro_usd: int = 0
    uptime_seconds: int = 0
    transfer_bytes: int = 0
    transfer_cost_micro_usd: int = 0
    created_at: datetime | None = None
    started_at: datetime | None = None
    paused_at: datetime | None = None
    updated_at: datetime | None = None


class Workflow(BaseModel):
    """A saved node-graph workflow."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    id: str
    organization_id: str
    name: str
    description: str | None = None
    readme: str | None = None
    graph: dict[str, Any] = Field(default_factory=dict)
    template_key: str | None = None
    status: WorkflowStatus | str = "draft"
    # What the workflow's runs run on, unless a run names another compute (a server that does not
    # say: the default).
    compute: WorkflowCompute = Field(default_factory=WorkflowCompute)
    last_run_id: str | None = None
    # What a run of the graph would still be refused for (get / create / update): the validator's
    # errors, then the engine's. Empty when the graph could run.
    validation: list[WorkflowIssue] = Field(default_factory=list)
    # The workflow's live endpoint (None: never deployed - deploy with ``workflows.deploy``).
    endpoint: WorkflowEndpoint | None = None
    # The endpoint's bearer token, in plaintext - ONLY on the answer that made the endpoint (the
    # first ``deploy``). Store the token: streams open with the token (a member can reveal the token
    # again in the app).
    endpoint_token: str | None = None
    # The public models ``create`` imported into your organization for the workflow's template, by
    # name - ONLY on that answer (empty: none, or your organization had them already).
    imported_models: list[str] = Field(default_factory=list)
    created_at: datetime | None = None
    updated_at: datetime | None = None


class WorkflowOutputFolder(BaseModel):
    """Where a run's output saves: a folder of one of your organization's datasets."""

    model_config = ConfigDict(extra="forbid")

    #: The dataset, by name or id. None: the dataset the run runs on (a dataset or an export run).
    dataset: str | None = None
    #: One folder of the dataset, e.g. ``"/captures"`` (None: the dataset's top).
    directory: str | None = None
    #: Give each run a folder of its own inside this one, named after the workflow and the run.
    new_folder_each_run: bool = False


class WorkflowAnnotationsOutput(WorkflowOutputFolder):
    """Write annotations: each frame (a video's), each image (a dataset's, an export's) or the image
    a run runs on, with the annotations, into a dataset folder - at most 2,000 a run."""

    #: Only frames or images with an annotation or a classifier's label.
    only_with_detections: bool = True
    #: For a video: at most one frame every this many seconds of video (None: every frame the run
    #: reads).
    min_interval_s: float | None = Field(None, gt=0, le=3600)


class WorkflowPassiveCaptureOutput(WorkflowOutputFolder):
    """Passive capture: a frame every so many seconds (a video's, a stream's), with or without detections."""

    #: Seconds between frames, 1 to 3600.
    every_s: float = Field(10.0, ge=1, le=3600)


class WorkflowActiveCaptureOutput(WorkflowOutputFolder):
    """Active capture, a model deployment's stream's: a frame every so many seconds while any class
    looked for is in view."""

    #: Seconds between frames, 1 to 3600, while one of the capture's classes is in view.
    every_s: float = Field(10.0, ge=1, le=3600)
    #: The classes to look for, by name - a pose by the skeleton's name (None: every class the model
    #: finds).
    classes: list[str] | None = Field(None, min_length=1, max_length=1000)


class WorkflowEventCaptureOutput(WorkflowOutputFolder):
    """Event capture: the frame of each event picked (a video's, a stream's), with the frame's
    annotations."""

    #: The events whose frames are saved, by their keys (:attr:`WorkflowLiveEvent.key`).
    events: list[str] = Field(..., min_length=1, max_length=64)
    #: At most one capture every this many seconds - passive ones included, an event's first (at least 1).
    min_interval_s: float = Field(1.0, ge=1, le=3600)


class WorkflowWebhookOutput(BaseModel):
    """Send to a webhook: the run's events as they happen (a video's, a stream's) and the run's
    end."""

    model_config = ConfigDict(extra="forbid")

    #: The webhook endpoint's id (``client.webhooks``).
    endpoint: str
    #: The events the webhook is sent while the run goes, by their keys (a video's or a stream's;
    #: none: the run's end alone).
    events: list[str] = Field(default_factory=list, max_length=64)


class WorkflowRunOutputs(BaseModel):
    """What a run writes beside the log, given when the run starts (``run``, or a stream's
    ``open_stream``). With no outputs, a run writes only the log.

    Which inputs take which: Write annotated video - a video, a dataset, an export, a stream (saved
    while streaming, the video on the stream's run once the stream ends: ``WorkflowRun.recording``);
    Write annotations - an image, a video, a dataset, an export (a stream writes frames through the
    captures); Event and Passive capture - a video, a stream; a webhook - any (events from a video
    or a stream). A model deployment's stream writes Passive capture and Active capture, each on or
    off independently; Active capture is a deployment's alone. ``extra="forbid"``: a mistyped field
    is refused here.
    """

    model_config = ConfigDict(extra="forbid")

    #: Write the run as a video, drawn as the workflow's blocks draw - for a stream, saved while
    #: streaming, on the stream's run once the stream ends.
    annotated_video: bool = False
    annotations: WorkflowAnnotationsOutput | None = None
    passive_capture: WorkflowPassiveCaptureOutput | None = None
    active_capture: WorkflowActiveCaptureOutput | None = None
    event_capture: WorkflowEventCaptureOutput | None = None
    webhook: WorkflowWebhookOutput | None = None


class WorkflowWrittenFolder(BaseModel):
    """A folder a run writes into: the dataset (id and name), the folder chosen, and ``folder``,
    where the run writes (the chosen folder, or the run's own folder inside the chosen one)."""

    model_config = ConfigDict(extra="ignore")

    dataset: str
    dataset_name: str = ""
    directory: str = "/"
    new_folder_each_run: bool = False
    folder: str = "/"


class WorkflowWrittenAnnotations(WorkflowWrittenFolder):
    """Where a run writes annotations, and which frames."""

    only_with_detections: bool = True
    min_interval_s: float | None = None


class WorkflowWrittenPassiveCapture(WorkflowWrittenFolder):
    """Where a run writes passive captures, and how often."""

    every_s: float = 10.0


class WorkflowWrittenActiveCapture(WorkflowWrittenFolder):
    """Where a deployment's stream writes active captures, how often, and the classes looked for
    (None: every class)."""

    every_s: float = 10.0
    classes: list[str] | None = None


class WorkflowWrittenEventCapture(WorkflowWrittenFolder):
    """Where a run writes event captures: the events and the capture interval."""

    events: list[str] = Field(default_factory=list)
    min_interval_s: float = 1.0


class WorkflowWrittenWebhook(BaseModel):
    """The webhook endpoint a run sends to, and the events the run sends."""

    model_config = ConfigDict(extra="ignore")

    endpoint: str
    events: list[str] = Field(default_factory=list)


class WorkflowRunWrites(BaseModel):
    """What a run writes beside the log, as resolved when the run started."""

    model_config = ConfigDict(extra="ignore")

    annotated_video: bool = False
    annotations: WorkflowWrittenAnnotations | None = None
    passive_capture: WorkflowWrittenPassiveCapture | None = None
    active_capture: WorkflowWrittenActiveCapture | None = None
    event_capture: WorkflowWrittenEventCapture | None = None
    webhook: WorkflowWrittenWebhook | None = None


class WorkflowRunLiveView(BaseModel):
    """A video, dataset or export run's live view: ``stream`` and ``overlay`` as the run started
    (``watch_run``'s stream switches them), and ``session`` once the run is dispatched."""

    model_config = ConfigDict(extra="ignore")

    stream: bool = False
    overlay: bool = True
    session: str | None = None


class WorkflowRunRecording(BaseModel):
    """A stream run's annotated video: ``state`` is ``"saved"`` (whole), ``"partial"`` (up to where
    the recording stopped) or ``"none"``, with ``detail`` saying why; ``bytes``, ``parts`` and
    ``at`` (when the video was made)."""

    model_config = ConfigDict(extra="ignore")

    state: Literal["saved", "partial", "none"] | str
    bytes: int | None = None
    parts: int | None = None
    at: datetime | None = None
    detail: str | None = None


class WorkflowRun(BaseModel):
    """One execution of a workflow over a source."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    id: str
    organization_id: str
    workflow_id: str
    status: WorkflowRunStatus | str
    progress: float = 0.0
    frames_total: int | None = None
    frames_done: int = 0
    sample_fps: float | None = None
    step_results: dict[str, Any] = Field(default_factory=dict)
    # How each Condition block split the run, by the block's id: ``{passed, failed, combinator, rules}``,
    # or ``{label, passed, failed, cases: [{handle, name, frames}]}`` where a block may have several
    # cases. An Ask block's answers are told the same way (``kind`` "ask", ``label`` its question,
    # ``cases`` its answers and how often each was given). Empty without either block.
    condition_results: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # The run's usage once ended (µUSD): the run's own seconds at the endpoint's rate, and a SAM3
    # block's charge. What is billed is the endpoint's uptime while the run runs, a failed run too.
    final_micro_usd: int | None = None
    error: str | None = None
    # Why a queued run waits ("Waiting: the endpoint is starting."), or what a running one still
    # waits for once every frame is through ("Waiting for 3 answers.": its Ask blocks' questions).
    dispatch_note: str | None = None
    # The endpoint the run was dispatched onto (None while queued, and for a run of before
    # endpoints): a build the run shows (``engine_build``) is that endpoint's, made when the
    # endpoint was deployed.
    endpoint_id: str | None = None
    # Whether the run wrote a log - the frames, events and stats, read with
    # :meth:`~pictograph.resources.workflows.Workflows.logs` (``session=`` the run's id). Every run
    # does, unless the log could not be opened (the run's ``warnings`` say so), or an older run.
    has_log: bool = False
    # What the run ran with: the GPU and the Model blocks' precision.
    compute: WorkflowRunCompute = Field(default_factory=WorkflowRunCompute)
    # The TensorRT engines the endpoint built for the run - a model's first deploy on the endpoint's
    # GPU (None: every engine was stored). While a run is "queued" with
    # ``engine_build.state == "building"``, the endpoint is building those engines; frames follow.
    engine_build: EngineBuild | None = None
    # What the run ran over (None: unknown) - a stream session is a run too, with the session's id
    # in ``stream_session``.
    source: WorkflowRunSource | None = None
    stream_session: str | None = None
    # What the run writes beside the log - the outputs as resolved when the run started (None: the
    # log alone).
    outputs: WorkflowRunWrites | None = None
    # The run's live view - for a video, a dataset or an export (None for an image, and for a
    # stream: a stream is its own live view).
    live_view: WorkflowRunLiveView | None = None
    # A stream run's annotated video, once the parts are made into one video (None while the stream
    # runs, until then, and for a run that asked for none).
    recording: WorkflowRunRecording | None = None
    # A single image's answer: the image's frame (``{"frames": [{"frame", "t", "annotations"}]}``);
    # None for any other run.
    result: dict[str, Any] | None = None
    created_at: datetime | None = None
    completed_at: datetime | None = None


class WorkflowRunSummary(BaseModel):
    """A run as listed by ``client.workflows.list_runs``.

    This is what a run looks like in a listing: status, progress, frame counts, a
    single settled/estimated ``cost_micro_usd``, and the artifact COUNT. A listing
    deliberately omits the bulky ``step_results`` and the per-artifact download
    URLs - call :meth:`~pictograph.resources.workflows.Workflows.get_run` for a
    single run's full :class:`WorkflowRun` record (including signed artifact
    downloads).
    """

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    id: str
    status: WorkflowRunStatus | str
    created_at: datetime | None = None
    completed_at: datetime | None = None
    # Wall-clock seconds from created_at to completed_at, when both are known.
    runtime_seconds: float | None = None
    # The SETTLED measured charge (µUSD) once terminal (``cost_settled`` True),
    # else the un-charged pre-run estimate. Workflows bill once, on success.
    cost_micro_usd: int = 0
    cost_settled: bool = False
    frames_done: int = 0
    frames_total: int | None = None
    progress: float = 0.0
    artifact_count: int = 0
    # Whether the run wrote a log, as on :class:`WorkflowRun`.
    has_log: bool = False
    # What the run ran with, as on :class:`WorkflowRun`.
    compute: WorkflowRunCompute = Field(default_factory=WorkflowRunCompute)
    # The TensorRT engines built for the run, as on :class:`WorkflowRun`.
    engine_build: EngineBuild | None = None
    # What the run ran over, and a stream's session, as on :class:`WorkflowRun`.
    source: WorkflowRunSource | None = None
    stream_session: str | None = None
    # What the run writes beside the log, as on :class:`WorkflowRun`.
    outputs: WorkflowRunWrites | None = None
    # The run's live view, as on :class:`WorkflowRun`.
    live_view: WorkflowRunLiveView | None = None
    # A stream run's annotated video, as on :class:`WorkflowRun`.
    recording: WorkflowRunRecording | None = None
    error: str | None = None


class WorkflowRunCreated(BaseModel):
    """What ``run`` returns at once: the new run's id. The run is billed as the endpoint's uptime;
    the run's share lands on ``final_micro_usd`` when the run ends."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    run_id: str
    # A relative URL to poll for this run (returned by the on-demand ``invoke``
    # endpoint; absent from the plain ``run`` response).
    status_url: str | None = None


WorkflowRunInputKind = Literal["video", "image", "dataset", "export"]
#: The old name of :data:`WorkflowRunInputKind`.
WorkflowInvokeKind = WorkflowRunInputKind


class WorkflowRunInput(BaseModel):
    """What a run of a workflow runs on, for :meth:`~pictograph.resources.workflows.Workflows.run`.

    A workflow's Source block holds no input: every run names an input. Discriminated on
    ``kind``, the input named by the kind's own field:

    - ``"video"`` / ``"image"``: ``video`` / ``image``, the handle
      :meth:`~pictograph.resources.workflows.Workflows.upload_source` returns, OR ``url``: a
      public ``http(s)`` link to the file itself, which Pictograph downloads into your
      organization's storage before the run starts (a video up to 1 GB, an image up to
      25 MB). A video also takes ``sample_fps`` (frames read a second; absent, every frame at the
      video's own rate) and
      ``duration_seconds`` (the video's length: the run's frame total until the video is read).
    - ``"dataset"``: ``dataset`` - a dataset in your organization, by name or id -
      optionally one ``directory`` of that dataset (absent: the whole dataset).
    - ``"export"``: ``export`` - an export in your organization, by name or id: the
      images the export captured.

    ``extra="forbid"``: a mistyped field is refused here, never dropped. ``gcs_uri`` (a
    handle's old name) and ``directory_path`` (``directory``'s) still read.
    """

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    kind: WorkflowRunInputKind
    video: str | None = None
    image: str | None = None
    url: str | None = None
    dataset: str | None = None
    directory: str | None = None
    export: str | None = None
    sample_fps: float | None = None
    duration_seconds: float | None = None

    @model_validator(mode="before")
    @classmethod
    def _old_names(cls, data: Any) -> Any:
        """``gcs_uri`` read as the kind's own field, ``directory_path`` as ``directory``."""
        if not isinstance(data, dict) or not ({"gcs_uri", "directory_path"} & set(data)):
            return data
        out = dict(data)
        if "gcs_uri" in out:
            kind = out.get("kind")
            if kind not in ("video", "image"):
                raise ValueError("gcs_uri is a video's or an image's handle: use video= or image=")
            if out.get(kind) is not None:
                raise ValueError(f"gcs_uri is {kind}'s old name: give one of them")
            out[kind] = out.pop("gcs_uri")
        if "directory_path" in out:
            if out.get("directory") is not None:
                raise ValueError("directory_path is directory's old name: give one of them")
            out["directory"] = out.pop("directory_path")
        return out

    @property
    def handle(self) -> str | None:
        """A video's or an image's upload handle (``None`` for a link or another kind)."""
        return self.video if self.kind == "video" else self.image if self.kind == "image" else None


#: The old name of :class:`WorkflowRunInput`.
WorkflowInvokeSource = WorkflowRunInput


class WorkflowUploadInfo(BaseModel):
    """Response from the workflow upload-url endpoint: a signed PUT URL, and the file's handle once
    uploaded - under the file kind's own name (``video`` / ``image``, what a run's input names), and
    as ``gcs_uri`` (the old name)."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    upload_url: str
    gcs_uri: str
    video: str | None = None
    image: str | None = None

    @property
    def handle(self) -> str:
        """The file's handle: what :class:`WorkflowRunInput` names as ``video`` / ``image``."""
        return self.video or self.image or self.gcs_uri


RunLogStream = Literal["frames", "events", "stats"]
RunLogOrder = Literal["asc", "desc"]


class RunLogRecord(BaseModel):
    """One record of a run's log: a frame, an event (a trigger firing, a capture and its upload) or
    stats.

    Every record carries a time (``ts``) and an identity in the log - ``engine_run`` (the engine
    process that wrote the record), ``seq`` (the record's batch) and ``record_index`` (the place in
    that batch). The rest depends on the stream; a field a stream does not have is ``None``.
    ``pictograph`` (a frame's record as Pictograph JSON) and ``message`` (an event's or stats' whole
    message) come only with ``full=True``.
    """

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    ts: datetime
    engine_run: str
    seq: int
    record_index: int
    # events and stats: "event" | "capture" | "capture_uploaded" | "stats"
    type: str | None = None
    source: str | None = None
    frame: int | None = None
    pts: float | None = None
    image: str | None = None
    image_id: str | None = None
    image_index: int | None = None
    image_width: int | None = None
    image_height: int | None = None
    annotation_count: int | None = None
    classes: list[str] = Field(default_factory=list)
    track_ids: list[str] = Field(default_factory=list)
    # The branch a Workflow's Condition block routed the frame down (on the frame's record and on
    # the records of the frame's events): ``True`` / ``False``; None on a workflow without a
    # Condition block. Filter by branch with ``branch=``.
    condition: bool | None = None
    min_confidence: float | None = None
    max_confidence: float | None = None
    latency_total_ms: float | None = None
    latency_engine_ms: float | None = None
    latency_inference_ms: float | None = None
    model_name: str | None = None
    model_task: str | None = None
    event_id: str | None = None
    trigger: str | None = None
    sequence: int | None = None
    capture_kind: str | None = None
    capture_ok: bool | None = None
    capture_detail: str | None = None
    capture_name: str | None = None
    capture_uri: str | None = None
    capture_bytes: int | None = None
    # A record whose clock the log could not trust is dated by arrival instead.
    clock_suspect: bool | None = None
    rule_values: dict[str, Any] | None = None
    # An event's rule values as words, named by the server ("1 crossed", "Lot: 3 inside · car: 4 in view"); None for
    # a record without values. ``rule_values`` keeps the engine's keys.
    values_text: str | None = None
    sources: list[dict[str, Any]] | None = None
    pictograph: dict[str, Any] | None = None
    tag_confidences: Any = None
    measures: Any = None
    extra: dict[str, Any] | None = None
    message: dict[str, Any] | None = None


class RunLogEventName(BaseModel):
    """What a person reads for a log record's trigger: the event's name and kind
    (``WorkflowLiveEvent``'s)."""

    model_config = ConfigDict(extra="ignore")

    name: str
    kind: str


class RunLogPage(BaseModel):
    """One page of a run's log: the ``records``, and ``next_cursor`` until the last page."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    stream: RunLogStream | str
    order: RunLogOrder | str = "asc"
    records: list[RunLogRecord] = Field(default_factory=list)
    next_cursor: str | None = None
    # False on a plan that logs events and stats only (Free): the frames stream is empty.
    log_frames: bool = True
    # An events page: each event's name by the event record's ``trigger``
    # (``{"crossing-0a1b2c3d": {"name": "Crossing · Gate", "kind": "crossing"}}``) - the run's own
    # graph's, or the live streams' workflow's.
    event_names: dict[str, RunLogEventName] = Field(default_factory=dict)


class RunLogBranchCounts(BaseModel):
    """How a Condition block split a stream's records: ``passed`` (true branch), ``failed`` (false)."""

    model_config = ConfigDict(extra="ignore")

    passed: int = 0
    failed: int = 0


class RunLogStreamSummary(BaseModel):
    """One stream of a run's log: the record count, first and last record times, and with a
    Condition block, each branch's count (``condition``)."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    count: int = 0
    first_ts: datetime | None = None
    last_ts: datetime | None = None
    condition: RunLogBranchCounts | None = None


class RunLogSummary(BaseModel):
    """What a run logged, per stream (``frames`` / ``events`` / ``stats``), counted from the log."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    log_frames: bool = True
    streams: dict[str, RunLogStreamSummary] = Field(default_factory=dict)


class WorkflowEdgeModel(EdgeStreamModel):
    """One model of an edge workflow's stream, in the order of the stream's spec: the model's ONNX
    graph (a URL good for 60 minutes, and the key to cache the graph's bytes by) and the config the
    engine reads the graph by."""


class WorkflowEdgeSession(EdgeStreamSession):
    """A stream of an EDGE workflow
    (:meth:`~pictograph.resources.workflows.Workflows.edge_session`): what a browser - or a client
    of your own - runs the stream with. The session carries the ``spec`` (the compiled workflow,
    whose one source is this session's), each of the ``models``, the ``outputs`` as resolved, the
    session's own ``token`` (good until ``expires_at``: the Bearer of the batches sent to
    ``events_url``), ``events_url`` (a path on the API: where the stream's events, end and reports
    go, as a cloud stream's do), the ``log`` and the watermark (``mark``: base64 bytes, or None).
    The stream runs at most ``max_seconds``; each model's graph URL lapses at
    ``graphs_expire_at``."""

    models: list[WorkflowEdgeModel]  # type: ignore[assignment]
