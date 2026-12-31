"""Workflows resource - the node-graph feature, run over an image / video / dataset, or LIVE.

Build a graph in the app, then drive runs headlessly here: ``create`` → ``run`` on any input (a video or an image -
a file, bytes or a link - a dataset or an export: a workflow's Source block holds none, each run names its own) →
poll ``get_run`` until ``status == "completed"`` (or ``run(..., wait=True)``) and read its ``artifacts``.

A workflow's endpoint is made WITH it (its ``endpoint``: in the region and with the autoscaling ``create`` is
given) and both kinds of work run there: its file and dataset runs - queued until it has room, billed as its uptime -
and its live streams. ``wait_until_live``, then ``connect`` with its endpoint token and ``open_stream`` a camera
through it - every block a frame passes (models, Filter, tracker, lines and zones, Condition) runs on each frame, its
results back as it is processed::

    wf = client.workflows.create("Gate counter", template_key="line_counter", region="auto")
    token = wf.endpoint_token  # on the create's answer once: store it (revealable again in the app)
    wf = client.workflows.wait_until_live(wf)
    with client.workflows.connect(wf, token).open_stream(
        "rtsp://camera.example.com/live"
    ) as stream:
        for frame in stream.frames():
            print(frame.index, frame.measures)  # each line's and zone's counts on this frame
"""

from __future__ import annotations

import time
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal, Union, cast, overload
from urllib.parse import unquote, urlsplit

from pictograph._http.pagination import OffsetPager
from pictograph._image_input import is_url
from pictograph.exceptions import ApiError, ConflictError, PollTimeoutError, job_end_code
from pictograph.models.common import BulkActionResult, BulkDeleteResult
from pictograph.models.live_log import LogSummary
from pictograph.models.local import LocalAccelerator, LocalBundle, LocalPrecision
from pictograph.models.workflow import (
    RunLogOrder,
    RunLogPage,
    RunLogRecord,
    RunLogStream,
    RunLogSummary,
    Workflow,
    WorkflowCompute,
    WorkflowComputeOptions,
    WorkflowEdgeSession,
    WorkflowNodeCatalog,
    WorkflowRun,
    WorkflowRunCreated,
    WorkflowRunInput,
    WorkflowRunInputKind,
    WorkflowRunsKind,
    WorkflowRunSummary,
    WorkflowStatus,
    WorkflowTemplate,
    WorkflowUploadInfo,
    WorkflowValidation,
)
from pictograph.resources import _resolve
from pictograph.resources._base import Resource
from pictograph.resources._deployment_client import DEFAULT_TIMEOUT_S, DeploymentClient
from pictograph.resources._deployment_stream import confidence_value
from pictograph.resources._live_log import (
    CONNECTION_HEADER,
    LIVE_READ_TIMEOUT_S,
    iter_live,
    iter_records,
    log_params,
    log_path,
    summary_params,
    summary_path,
)
from pictograph.resources._local import local_body, local_headers, local_path
from pictograph.resources._outputs import RunOutputs, workflow_outputs_body
from pictograph.resources.jobs import check_wait_args

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from datetime import datetime, timedelta

    from pictograph.models.live_log import LogKind, LogRecord
    from pictograph.resources._deployment_stream import DeploymentStream

_API = "/api/v1/developer/workflows"

#: What :meth:`Workflows.run` takes as its ``source``: a :class:`WorkflowRunInput` (or the same as a dict), a local
#: file's path, an ``http(s)`` link, or the bytes of a video or an image.
RunSource = Union[WorkflowRunInput, "Mapping[str, Any]", str, Path, bytes]


def _runs_params(limit: int, offset: int, kind: WorkflowRunsKind) -> dict[str, Any]:
    """A runs page's query: its page, and its kind when it keeps only streams or only file runs."""
    params: dict[str, Any] = {"limit": limit, "offset": offset}
    if kind != "all":
        params["kind"] = kind
    return params


_DEFAULT_POLL_INTERVAL = 5.0
# How long waiting for a workflow's endpoint takes at most by default: its deploy (a minute or so), after a model's
# first TensorRT engine build on its GPU (a few minutes).
_DEFAULT_LIVE_TIMEOUT = 900.0
_DEFAULT_RUN_TIMEOUT = 3600.0  # 1 hour - matches the workflow runner's own timeout
# How long watching a run waits for its first frames by default: a queued run waits for its endpoint (its start, a
# model's first TensorRT engine build on its GPU).
_DEFAULT_WATCH_TIMEOUT = 900.0
_DEFAULT_WATCH_POLL = 2.0
_RUN_ENDED = ("completed", "error", "cancelled")
# A run on a URL answers once Pictograph has DOWNLOADED the file (it may take up to ten minutes), so that one request
# waits longer than the client's default timeout.
URL_RUN_TIMEOUT_SECONDS = 720.0
#: The old name of :data:`URL_RUN_TIMEOUT_SECONDS`.
URL_INVOKE_TIMEOUT_SECONDS = URL_RUN_TIMEOUT_SECONDS

# A local file's kind and content type, from its extension.
_VIDEO_CONTENT_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".m4v": "video/x-m4v",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
}
_IMAGE_CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
}


def _local_source_kind(path: Path) -> WorkflowRunInputKind:
    """`video` or `image` from a local file's extension."""
    ext = path.suffix.lower()
    if ext in _VIDEO_CONTENT_TYPES:
        return "video"
    if ext in _IMAGE_CONTENT_TYPES:
        return "image"
    raise ValueError(
        f"Can't tell whether {path.name!r} is a video or an image from the name. For a dataset or an export, "
        f'pass source={{"kind": "dataset", "dataset": "..."}} (or a WorkflowRunInput).'
    )


def _content_type_for(path: Path) -> str:
    ext = path.suffix.lower()
    return (
        _VIDEO_CONTENT_TYPES.get(ext) or _IMAGE_CONTENT_TYPES.get(ext) or "application/octet-stream"
    )


def _url_source_kind(url: str) -> WorkflowRunInputKind:
    """`video` or `image` from the file name at the end of a link's path."""
    ext = PurePosixPath(unquote(urlsplit(url).path)).suffix.lower()
    if ext in _VIDEO_CONTENT_TYPES:
        return "video"
    if ext in _IMAGE_CONTENT_TYPES:
        return "image"
    raise ValueError(
        f"Can't tell whether {url!r} is a video or an image from the name. Say which: "
        f'source={{"kind": "video", "url": {url!r}}}.'
    )


# ISO BMFF brands (the `ftyp` box) that are still images, not video.
_STILL_BRANDS = (b"heic", b"heix", b"heim", b"heis", b"mif1", b"msf1", b"avif", b"avis")


def _sniff_media(data: bytes) -> tuple[WorkflowRunInputKind, str, str]:
    """``(kind, filename, content_type)`` of video or image bytes, read from their
    signature (stdin and in-memory bytes have no file name to go by)."""
    head = bytes(data[:64])
    if head.startswith(b"\xff\xd8\xff"):
        return "image", "upload.jpg", "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image", "upload.png", "image/png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image", "upload.gif", "image/gif"
    if head.startswith(b"BM"):
        return "image", "upload.bmp", "image/bmp"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "image", "upload.webp", "image/webp"
    if head.startswith(b"RIFF") and head[8:12] == b"AVI ":
        return "video", "upload.avi", "video/x-msvideo"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        if b"webm" in head:
            return "video", "upload.webm", "video/webm"
        return "video", "upload.mkv", "video/x-matroska"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in _STILL_BRANDS:
            raise ValueError(
                "HEIC and AVIF images are not read here. Convert the image to JPEG or PNG."
            )
        if brand == b"qt  ":
            return "video", "upload.mov", "video/quicktime"
        if brand.startswith(b"M4V"):
            return "video", "upload.m4v", "video/x-m4v"
        return "video", "upload.mp4", "video/mp4"
    raise ValueError(
        "These bytes are not a video or an image this reads (MP4, MOV, M4V, AVI, MKV, "
        "WebM, JPEG, PNG, WebP, BMP or GIF)."
    )


def _run_timeout(source: WorkflowRunInput) -> float | None:
    """A URL source answers only once the file is downloaded: wait for it."""
    return URL_RUN_TIMEOUT_SECONDS if source.url else None


def watchable_session(run: WorkflowRun) -> str | None:
    """A run's live view's session once it can be watched - dispatched, processing, its first frames in (its engine
    serves its live view then) - else None. Raises for a run without one or one that ended (watch_run's refusals)."""
    view = run.live_view
    if view is None:
        raise ConflictError(
            f"Workflow run {run.id} has no live view: a video's, a dataset's or an export's run has one.",
            code="no_live_view",
            fix="A stream session is watched as it is opened: client.workflows.connect(...).open_stream(...).",
        )
    if run.status in _RUN_ENDED:
        raise ConflictError(
            f"Workflow run {run.id} has ended ({run.status}): the live view ended with the run.",
            code="run_ended",
            fix=f'Read what the run found: client.workflows.logs(<workflow>, session="{run.id}").',
        )
    if view.session and run.status == "processing" and run.frames_done > 0:
        return view.session
    return None


#: The inputs whose run has a live view: its frames over time (LOCKSTEP: the API's own, which refuses the rest).
LIVE_VIEW_INPUTS = ("video", "dataset", "export")


def _live_view_fields(
    kind: str | None, stream: bool | None, overlay: bool | None
) -> dict[str, bool]:
    """A run's ``stream`` / ``overlay`` as its body sends them - its live view's Stream and Overlay as it starts; none
    given, none sent (its stream off, its overlay on). Refused here, before any upload, for an input without a live view
    (an image: one frame, answered whole)."""
    if stream is None and overlay is None:
        return {}
    if kind is not None and kind not in LIVE_VIEW_INPUTS:
        raise ValueError(
            "A run's live view is a video's, a dataset's or an export's: an image is one frame, answered whole, "
            "so leave stream and overlay out."
        )
    fields: dict[str, bool] = {}
    if stream is not None:
        fields["stream"] = bool(stream)
    if overlay is not None:
        fields["overlay"] = bool(overlay)
    return fields


def _prepared_kind(
    prepared: WorkflowRunInput | Path | bytes,
    local_kind: WorkflowRunInputKind | None,
    sniffed: tuple[WorkflowRunInputKind, str, str] | None,
) -> str | None:
    """The input kind a prepared source runs as (before its upload)."""
    if isinstance(prepared, WorkflowRunInput):
        return prepared.kind
    return local_kind or (sniffed[0] if sniffed else None)


def _prepare_run_input(source: RunSource) -> WorkflowRunInput | Path | bytes:
    """Normalize a run's ``source`` argument. Returns a ready :class:`WorkflowRunInput` for a dataset, an export, a
    link or a stored handle; or a local ``Path`` / the ``bytes`` the caller must upload first. An ``http(s)://``
    string is a link Pictograph downloads (the kind read from its extension). Any other ``str`` / ``Path`` must be an
    existing file (a dataset or an export needs the explicit dict form, so a typo is never taken for a missing
    upload)."""
    if isinstance(source, WorkflowRunInput):
        return source
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
        if not data:
            raise ValueError("The source bytes are empty.")
        return data
    if is_url(source):
        url = cast("str", source)
        return WorkflowRunInput(kind=_url_source_kind(url), url=url)
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"Source {str(source)!r} is not a local file. For a dataset or an export, pass a source dict, e.g. "
                f'{{"kind": "dataset", "dataset": "..."}}.'
            )
        return path
    return WorkflowRunInput.model_validate(dict(source))


def _with_rate(src: WorkflowRunInput, sample_fps: float | None) -> WorkflowRunInput:
    """``src`` read at ``sample_fps`` frames a second (a video's alone; given once)."""
    if sample_fps is None:
        return src
    if src.kind != "video":
        raise ValueError(
            f"sample_fps is a video's: this source is {'an' if src.kind[0] in 'aeiou' else 'a'} {src.kind}."
        )
    if src.sample_fps is not None and src.sample_fps != sample_fps:
        raise ValueError("Give sample_fps once: in the source, or as run(..., sample_fps=).")
    return src.model_copy(update={"sample_fps": float(sample_fps)})


def _local_input(
    kind: WorkflowRunInputKind, handle: str, sample_fps: float | None
) -> WorkflowRunInput:
    """An uploaded file as a run's input (its rate when it is a video)."""
    return _with_rate(
        WorkflowRunInput(kind=kind, video=handle)
        if kind == "video"
        else WorkflowRunInput(kind=kind, image=handle),
        sample_fps,
    )


def _log_params(
    *,
    stream: RunLogStream,
    limit: int,
    cursor: str | None,
    order: RunLogOrder,
    full: bool,
    class_name: str | None,
    track_id: str | int | None,
    branch: bool | None,
    min_confidence: float | None,
    source: str | None,
    event_type: str | None,
    trigger: str | None,
) -> dict[str, Any]:
    """The query of one page of a run's log (``GET .../runs/{run}/log``): only what is set."""
    params: dict[str, Any] = {"stream": stream, "limit": limit, "order": order}
    if full:
        params["full"] = "true"
    for key, value in (
        ("cursor", cursor),
        ("class", class_name),
        ("track", None if track_id is None else str(track_id)),
        # Spelled out: the route reads "true" / "false" (and False is a filter, never "no filter").
        ("branch", None if branch is None else ("true" if branch else "false")),
        ("min_confidence", min_confidence),
        ("source", source),
        ("type", event_type),
        ("trigger", trigger),
    ):
        if value is not None:
            params[key] = value
    return params


def _compute_body(compute: WorkflowCompute | Mapping[str, Any]) -> dict[str, Any]:
    """A workflow's compute as the API takes it: ``{"gpu"}``."""
    if isinstance(compute, WorkflowCompute):
        return compute.model_dump()
    return {k: v for k, v in dict(compute).items() if v is not None}


# What a workflow's endpoint is made with unless the caller says otherwise (the server's defaults too).
_ENDPOINT_DEFAULTS: dict[str, Any] = {
    "region": "auto",
    "min_containers": 0,
    "max_containers": 1,
    "scaledown_window": 60,
}


# Why an edge workflow has no endpoint to connect to.
EDGE_WORKFLOW_NO_ENDPOINT = (
    "An edge workflow runs in the browser of whoever opens its Run view, on that device's own GPU: there is "
    "no endpoint to connect to. client.workflows.edge_session(...) opens a stream for you to run."
)


def create_body(
    name: str,
    *,
    graph: dict[str, Any] | None,
    readme: str | None,
    description: str | None,
    template_key: str | None,
    compute: WorkflowCompute | Mapping[str, Any] | None,
    region: str,
    min_containers: int,
    max_containers: int,
    scaledown_window: int,
    environment: str,
) -> dict[str, Any]:
    """What :meth:`Workflows.create` sends (and its async twin). An edge workflow sends no compute, region or
    autoscaling - one given is a ``ValueError`` before any request (refused, never ignored)."""
    body: dict[str, Any] = {"name": name}
    if graph is not None:
        body["graph"] = graph
    if readme is not None:
        body["readme"] = readme
    if description is not None:
        body["description"] = description
    if template_key is not None:
        body["template_key"] = template_key
    if environment == "edge":
        given = {
            "region": region,
            "min_containers": min_containers,
            "max_containers": max_containers,
            "scaledown_window": scaledown_window,
        }
        cloud = (["compute"] if compute is not None else []) + [
            k for k, v in given.items() if v != _ENDPOINT_DEFAULTS[k]
        ]
        if cloud:
            raise ValueError(
                "An edge workflow runs in the browser, on the viewer's own GPU: "
                f"{', '.join(cloud)} {'is a cloud setting' if len(cloud) == 1 else 'are cloud settings'}."
            )
        body["environment"] = "edge"
        return body
    if compute is not None:
        body["compute"] = _compute_body(compute)
    body.update(
        endpoint_body(
            region=region,
            min_containers=min_containers,
            max_containers=max_containers,
            scaledown_window=scaledown_window,
        )
    )
    return body


# Why an edge stream takes no annotated_video output (the server's words).
EDGE_STREAM_NOT_RECORDED = (
    "An edge stream is not recorded: its picture never leaves the browser that runs it."
)


def edge_session_body(outputs: RunOutputs | None) -> dict[str, Any]:
    """What :meth:`Workflows.edge_session` sends: its outputs, when given (validated before any request; an
    ``annotated_video`` is a ``ValueError``)."""
    sent = workflow_outputs_body(outputs)
    if sent is None:
        return {}
    if sent.get("annotated_video"):
        raise ValueError(EDGE_STREAM_NOT_RECORDED)
    return {"outputs": sent}


def endpoint_body(
    *, region: str, min_containers: int, max_containers: int, scaledown_window: int
) -> dict[str, Any]:
    """Where a workflow's endpoint runs and its autoscaling, as ``create`` and ``deploy`` send them: only what
    differs from the defaults (the server's own)."""
    given = {
        "region": region,
        "min_containers": min_containers,
        "max_containers": max_containers,
        "scaledown_window": scaledown_window,
    }
    return {k: v for k, v in given.items() if v != _ENDPOINT_DEFAULTS[k]}


def scaling_body(
    min_containers: int | None, max_containers: int | None, scaledown_window: int | None
) -> dict[str, Any]:
    """An endpoint's autoscaling change: only what is given. ValueError for nothing."""
    body = {
        k: v
        for k, v in (
            ("min_containers", min_containers),
            ("max_containers", max_containers),
            ("scaledown_window", scaledown_window),
        )
        if v is not None
    }
    if not body:
        raise ValueError("Give min_containers, max_containers or scaledown_window to change.")
    return body


def with_token(response: Mapping[str, Any]) -> dict[str, Any]:
    """The workflow of an answer, with what the answer says once beside the workflow: its endpoint's token (the
    ``create`` or ``deploy`` that made the endpoint) and the models imported for its template (``create``)."""
    out = dict(response["workflow"])
    for key in ("endpoint_token", "imported_models"):
        if response.get(key):
            out[key] = response[key]
    return out


def not_coming_live(workflow: Workflow) -> ApiError | None:
    """What :meth:`Workflows.wait_until_live` raises when waiting cannot make ``workflow``'s endpoint live - it has
    none, it has nothing to run, it failed, it was paused - else None. The workflow is the error's ``response``."""
    endpoint = workflow.endpoint
    if endpoint is None:
        return ApiError(
            f"Workflow '{workflow.name}' has no endpoint yet.",
            response=workflow.model_dump(mode="json"),
            code="not_deployed",
            fix="Deploy the workflow (client.workflows.deploy(...)), or run it (the first run makes an endpoint), then wait again.",
        )
    if endpoint.status == "failed":
        return ApiError(
            f"Workflow '{workflow.name}' failed to deploy: {endpoint.error_message or 'no message'}",
            response=workflow.model_dump(mode="json"),
            code=job_end_code("failed"),
            fix="Fix what the error names and save the workflow (or deploy again).",
        )
    if endpoint.status == "draft" and endpoint.error_message:
        return ApiError(
            f"Workflow '{workflow.name}' has nothing to run: {endpoint.error_message}",
            response=workflow.model_dump(mode="json"),
            code="workflow_not_runnable",
            fix="Fix what the message names and save the workflow: a workflow deploys once there is something to run.",
        )
    if endpoint.status in ("paused", "terminated"):
        return ApiError(
            f"Workflow '{workflow.name}' is {endpoint.status}.",
            response=workflow.model_dump(mode="json"),
            code=job_end_code("cancelled"),
            fix="Resume the workflow (client.workflows.resume(...)), then wait again.",
        )
    return None


class Workflows(Resource):
    """Manage node-graph workflows, their runs and their live endpoint."""

    def compute_options(self, region: str | None = None) -> WorkflowComputeOptions:
        """The compute a workflow may run with, priced in ``region`` (``"us-east"``, ``"us-west"``; None: the one
        nearest you): each GPU (``t4``, ``l4``) with its memory (``vram_gb``) and its endpoint's container a minute and
        an hour there, each precision a Model block may take (``fp32``, ``fp16`` - set in the block's config), the
        default and every region (``regions``)."""
        params = {"region": region} if region else None
        response = self._transport.request("GET", f"{_API}/compute-options", params=params)
        return self._parse(WorkflowComputeOptions, response)

    def nodes(self) -> WorkflowNodeCatalog:
        """Every block a workflow graph can hold, to write one without guessing: each block's
        ports, its settings (the values each may hold, what the run does without it) and the
        rules the validator holds it to, with how a graph is written. ``.card("measure")`` is one
        block's card."""
        response = self._transport.request("GET", f"{_API}/nodes")
        return self._parse(WorkflowNodeCatalog, response)

    def templates(self) -> Sequence[WorkflowTemplate]:
        """The use cases a workflow starts from - the app's "New workflow" list - each with its
        graph. ``create(name, template_key=key)`` starts one from it. One with a ``sample`` is ready
        to run: it brings a public model (``models``), its lines and zones, and a video."""
        response = self._transport.request("GET", f"{_API}/templates")
        return self._parse_list(WorkflowTemplate, response.get("templates", []))

    def validate(
        self,
        graph: Mapping[str, Any],
        *,
        source: WorkflowRunInput | Mapping[str, Any] | None = None,
        outputs: RunOutputs | None = None,
    ) -> WorkflowValidation:
        """Whether a run of ``graph`` would start, saving and starting nothing: every issue the
        validator, the engine and a run's start would raise - its models and annotations sinks are
        checked in your organization - each on its block (``node_id``). Only the credit balance is
        not asked. ``.valid`` is True when no issue is an error.

        ``source``: the input a run would name (a :class:`WorkflowRunInput` or the same as a
        mapping) - what depends on it is checked too: a single image under a Track or Measure
        block, an annotations output with no dataset on an input that has none. Without one, the
        graph is checked as a save checks it.

        ``outputs``: what the run would write, as :meth:`run` takes them - checked as its start
        checks them (each dataset yours and not cold, each event one the workflow offers, the
        webhook an enabled endpoint). They need a ``source``: without one they are an
        ``outputs_need_source`` issue. A mistyped field raises here, before any request."""
        out_body = workflow_outputs_body(outputs)
        body: dict[str, Any] = {"graph": dict(graph)}
        if source is not None:
            src = (
                source
                if isinstance(source, WorkflowRunInput)
                else WorkflowRunInput.model_validate(dict(source))
            )
            body["source"] = src.model_dump(exclude_none=True)
        if out_body is not None:
            body["outputs"] = out_body
        response = self._transport.request("POST", f"{_API}/validate", json=body)
        return self._parse(WorkflowValidation, response)

    def list(self) -> Sequence[Workflow]:
        """List every workflow in your organization."""
        response = self._transport.request("GET", f"{_API}/")
        return self._parse_list(Workflow, response.get("workflows", []))

    def get(self, workflow: str) -> Workflow:
        """Fetch one workflow, by name or id (includes a ``validation`` list)."""
        workflow_id = _resolve.workflow_id(self._transport, workflow)
        response = self._transport.request("GET", f"{_API}/{workflow_id}")
        return self._parse(Workflow, response["workflow"])

    def logs(
        self,
        workflow: str,
        *,
        live: bool = False,
        since: str | datetime | timedelta | float | None = None,
        until: str | datetime | timedelta | float | None = None,
        kinds: Sequence[LogKind] | None = None,
        classes: Sequence[str] | None = None,
        min_confidence: float | None = None,
        session: str | None = None,
        every: int | None = None,
        cursor: str | None = None,
        order: Literal["oldest", "newest"] = "oldest",
        annotations: bool = True,
        triggers: Sequence[str] | None = None,
        text: str | None = None,
        case: str | None = None,
    ) -> Iterator[LogRecord]:
        """The workflow's Live log: its runs' and its streams' records, from every device - frames, events,
        captures, stats and each stream's status. ``live=True`` gives them as they arrive, for as long as you loop;
        without it, the history, oldest first, read page by page as you loop.

        Example::

            for event in client.workflows.logs(
                "crosswalk", live=True, kinds=["event"], since="10m"
            ):
                print(
                    event.time, event.event.name, event.event.text
                )  # the last 10 minutes, then live

            for record in client.workflows.logs(
                "crosswalk", since="1h", until="now"
            ):  # the history alone
                ...

        The filters are applied by the server: what they leave out is never sent. A live connection is opened
        again from where it stood whenever it drops (or the server ends it, every few minutes): nothing is lost or
        seen twice. A ``gap`` record stands in for records it could not carry: read them from the history with
        its ``gap.backfill`` as ``cursor``, up to its ``time``.

        Args:
            workflow: The workflow's name.
            live: A live connection: the records as they arrive, until you stop looping. With ``since``, the history
                from then first, then live - each record once.
            since: Where the history starts: ``"now"``, a duration ago (``"30s"``, ``"10m"``, ``"1h30m"``,
                ``"2d"``), an ISO 8601 time or date, a Unix time (seconds or milliseconds), a ``datetime`` or a
                ``timedelta`` ago. Default: an hour before ``until`` (with ``live``: no history, only what
                arrives).
            until: Where the history ends (the same forms; not with ``live``). Default: now.
            kinds: Only these kinds: ``"frame"``, ``"event"``, ``"capture"``, ``"stats"``, ``"status"``.
                Default: every kind the organization's plan logs (frames on paid plans).
            classes: Only records with an annotation of these classes - each record carrying those alone.
            min_confidence: Only annotations at least this confident (0 to 1).
            session: One stream's records (the stream's id) or one run's (the run's id).
            every: Every Nth frame of each stream.
            cursor: Where to resume: after a record's ``cursor`` (where an earlier read stopped), or from a
                gap's ``gap.backfill`` (``logs(name, cursor=gap_record.gap.backfill,
                until=gap_record.time)``: what the gap stood for - keep each record once by its ``identity``).

            order: ``"oldest"`` first (the default) or ``"newest"`` first - the latest records at once (the
                history alone: a live connection carries records as they arrive).
            annotations: ``False`` reads each record without its annotations and tags (most of what a frame
                weighs: pages several times lighter and faster), each with its ``summary`` instead - how many
                annotations, which classes, the confidence range. The filters then hold each record whole.
            triggers: Only these triggers' events and captures, as a record's ``event.trigger`` names them.
            text: Only the frames, events and captures of a frame this text was read on. Part of the text is enough;
                case, spaces and marks do not count.
            case: Only the frames, events and captures of a frame one of the workflow's Conditions found to be this
                case: ``"<Condition>:<case>"``, each by name (``"Condition:True"``, ``"Condition 2:Long queue"``).

        Returns:
            An iterator of :class:`~pictograph.models.live_log.LogRecord`.

        Raises:
            NotFoundError: no workflow has that name, or no stream or run that id (raised when the first record
                is read, as every error the API answers is).
            ForbiddenError: ``kinds`` names ``"frame"`` on a plan that logs no frames (``frames_not_logged``), or
                a live connection one past the plan's live connections (``live_connection_limit``).
            PaymentRequiredError: a live connection while this month's Live log is past the plan's allowance
                and the compute budget (``insufficient_credits``: raise the Budget in Settings > Usage).
            ValueError: an argument that cannot be read, before any request.
        """
        params = log_params(
            live=live,
            since=since,
            until=until,
            kinds=kinds,
            classes=classes,
            min_confidence=min_confidence,
            session=session,
            every=every,
            cursor=cursor,
            order=order,
            annotations=annotations,
            triggers=triggers,
            text=text,
            case=case,
        )
        path = log_path(f"{_API}/", workflow)
        if live:
            return iter_live(
                lambda query, last, connection: self._transport.stream_sse(
                    path,
                    params=query,
                    last_event_id=last,
                    headers={CONNECTION_HEADER: connection},
                    read_timeout=LIVE_READ_TIMEOUT_S,
                    positions=True,
                ),
                params,
            )
        return iter_records(
            lambda query: self._transport.request("GET", path, params=query), params
        )

    def logs_summary(
        self,
        workflow: str,
        *,
        since: str | datetime | timedelta | float | None = None,
        until: str | datetime | timedelta | float | None = None,
        interval: str | timedelta | None = None,
        kinds: Sequence[str] | None = None,
        classes: Sequence[str] | None = None,
        min_confidence: float | None = None,
        session: str | None = None,
        triggers: Sequence[str] | None = None,
        text: str | None = None,
        case: str | None = None,
    ) -> LogSummary:
        """The workflow's Live log counted per bucket of time: its runs' and streams' frames and their
        annotations, events, captures and status records, each class's frames and each trigger's events - every
        bucket of the window (the empty ones too, oldest first) and the window's totals. Counted by the server from
        the log's light columns: a day's summary costs about what one page of records does.

        Example::

            summary = client.workflows.logs_summary("crosswalk", since="1d", interval="1h")
            for bucket in summary.buckets:
                print(bucket.start, bucket.events, bucket.triggers)

        Args:
            workflow: The workflow's name.
            since: Where the history starts: ``"now"``, a duration ago (``"30s"``, ``"10m"``, ``"2d"``), an
                ISO 8601 time or date, a Unix time, a ``datetime`` or a ``timedelta`` ago. Default: an hour
                before ``until``.
            until: Where the history ends (the same forms). Default: now.
            interval: Each bucket's length (``"1m"``, ``"15m"``, ``"1h"``, ``"1d"``, or a ``timedelta``).
                Default: the window in about 200 buckets (1m, 5m, 15m, 1h, 6h, 1d or 1w).
            kinds: Only these kinds counted: ``"frame"``, ``"event"``, ``"capture"``, ``"status"``. Default:
                every kind the organization's plan logs.
            classes: Only records with an annotation of these classes - and only these classes counted.
            min_confidence: Only records with an annotation at least this confident (0 to 1).
            session: One stream's records (its id) or one run's (its id).
            triggers: Only these triggers' events and captures.
            text: Only the frames, events and captures of a frame this text was read on. Part of the text is enough;
                case, spaces and marks do not count.
            case: Only the frames, events and captures of a frame one of the workflow's Conditions found to be this
                case: ``"<Condition>:<case>"``, each by name (``"Condition:True"``, ``"Condition 2:Long queue"``).

        Returns:
            A :class:`~pictograph.models.live_log.LogSummary`.

        Raises:
            NotFoundError: no workflow has that name.
            ValidationError: an interval that would make more than 2000 buckets (widen it, or narrow the
                window), or another argument the API refuses.
            ValueError: an argument that cannot be read, before any request.
        """
        params = summary_params(
            since=since,
            until=until,
            interval=interval,
            kinds=kinds,
            classes=classes,
            min_confidence=min_confidence,
            session=session,
            triggers=triggers,
            text=text,
            case=case,
        )
        response = self._transport.request("GET", summary_path(f"{_API}/", workflow), params=params)
        return self._parse(LogSummary, response)

    def create(
        self,
        name: str,
        *,
        graph: dict[str, Any] | None = None,
        readme: str | None = None,
        description: str | None = None,
        template_key: str | None = None,
        compute: WorkflowCompute | Mapping[str, Any] | None = None,
        region: str = "auto",
        min_containers: int = 0,
        max_containers: int = 1,
        scaledown_window: int = 60,
        environment: Literal["cloud", "edge"] = "cloud",
    ) -> Workflow:
        """Create a workflow - and its endpoint with it, where its file runs and its streams run - from a graph
        (``{version, nodes, edges}``), or from a template: ``template_key`` without a graph starts from that template's
        (see :meth:`templates`); with neither, an empty canvas. A template with a ``sample`` is ready to run: its
        public model is imported into your organization (once: ``imported_models`` names what was), and its lines and
        zones are drawn. The workflow's ``validation`` lists what a run would still need.

        The workflow's endpoint is deployed once the workflow has something to run (``endpoint.status``), and
        follows every save. The endpoint's token is on this answer once (``endpoint_token``): store the token to
        stream from code (the app can reveal it again).

        Args:
            name: The workflow's name (deduplicated: ``"Name (2)"``).
            graph: The node graph.
            compute: The GPU its endpoint runs on - ``{"gpu": "l4"}``, see :meth:`compute_options`; without one, a T4.
                A Model block's precision is its own, in the graph: its config's ``"precision": "fp16"`` runs the
                model at half precision (faster, accuracy-equivalent).
            region: Where the endpoint runs: ``"us-east"`` (Virginia), ``"us-west"`` (Oregon), or ``"auto"`` - the
                one nearest where this call is made. Fixed once the endpoint is first deployed.
            min_containers: Containers kept warm for the workflow's streams, 0-5. 0 scales to zero when idle;
                more is billed continuously. Runs always start from zero.
            max_containers: The most that run under load, 1-10: four streams a container, one run a
                container.
            scaledown_window: Seconds a container stays after its last run, 2-3600; after a
                stream, 30 at most.
            environment: Where the workflow runs, fixed now: ``"cloud"`` (the endpoint above) or ``"edge"`` - in the
                browser of whoever opens its Run view, on that device's own GPU: nothing deployed or billed, no token,
                region, GPU or autoscaling (one given is a ``ValueError``); its streams open with
                :meth:`edge_session`, and a file or dataset run is a cloud workflow's.

        Raises:
            PaymentRequiredError: a warm minimum, and no compute credits to spend.
            ValueError: a cloud setting given for an edge workflow.
        """
        body = create_body(
            name,
            graph=graph,
            readme=readme,
            description=description,
            template_key=template_key,
            compute=compute,
            region=region,
            min_containers=min_containers,
            max_containers=max_containers,
            scaledown_window=scaledown_window,
            environment=environment,
        )
        response = self._transport.request("POST", f"{_API}/", json=body)
        return self._parse(Workflow, with_token(response))

    def edge_session(
        self, workflow: str, *, outputs: RunOutputs | None = None
    ) -> WorkflowEdgeSession:
        """Open a stream of an EDGE workflow, to run it yourself: its ``spec`` (the compiled workflow, its one source
        this stream's), each model's ONNX graph (a URL good for 60 minutes, and the key to cache its bytes by) and the
        config its engine reads it by, its ``outputs`` as resolved, its own ``token`` (good until ``expires_at``), where
        its events, its end and its reports go (``events_url``, as a cloud stream's supervisor sends them), its log
        and its watermark. The app's Run view runs it from exactly this.

        Args:
            workflow: The workflow, by name or id - an edge one (a cloud workflow's streams open on its endpoint:
                :meth:`connect`).
            outputs: What the stream writes beside its log, as a run's (``event_capture``, ``passive_capture``,
                ``webhook``; never ``annotated_video``: an edge stream is never recorded). None: its log alone.
                Writing takes a member or above; with none, any role may open one.

        Raises:
            ConflictError: a cloud workflow, or one that cannot run (paused; nothing it can stream).
            ValueError: an ``annotated_video`` output (before any request).
        """
        body = edge_session_body(outputs)
        workflow_id = _resolve.workflow_id(self._transport, workflow)
        response = self._transport.request("POST", f"{_API}/{workflow_id}/edge-sessions", json=body)
        return self._parse(WorkflowEdgeSession, response["session"])

    def local_bundle(
        self,
        workflow: str,
        *,
        accelerator: LocalAccelerator = "silicon",
        precision: LocalPrecision | None = None,
    ) -> LocalBundle:
        """What Pictograph local runs the workflow with on your own device, offline: its compiled spec, each
        model's config and its program for ``accelerator``, its events' and measures' names, THE look's settings.
        ``pictograph local workflows pull`` keeps it.

        Any role may ask; it costs nothing.

        Args:
            workflow: The workflow, by name.
            accelerator: ``silicon`` (Core ML: fp16 on the Neural Engine, fp32 on the GPU) or ``cuda``.
            precision: ``fp16`` or ``fp32``; None: each model block's.

        Raises:
            ConflictError: ``code == "model_preparing"`` while a model's program is being built (a minute or two the
                first time; ask again after ``retry_after`` seconds), ``"model_unavailable"`` when one cannot be.
            ValueError: an accelerator or precision Pictograph local does not know (before any request).
        """
        body = local_body(accelerator, precision)
        response = self._transport.request(
            "POST", local_path(f"{_API}/", workflow), json=body, headers=local_headers(accelerator)
        )
        return self._parse(LocalBundle, response["bundle"])

    def update(
        self,
        workflow: str,
        *,
        name: str | None = None,
        readme: str | None = None,
        description: str | None = None,
        graph: dict[str, Any] | None = None,
        status: WorkflowStatus | None = None,
        compute: WorkflowCompute | Mapping[str, Any] | None = None,
    ) -> Workflow:
        """Update a workflow's name / readme / graph / status / compute.

        ``readme`` is the card the UI renders; ``description`` is deprecated in
        its favour and kept so existing callers keep working. ``compute`` sets the GPU its endpoint
        runs on (the keys given; the rest stay the default): a change deploys its endpoint again on it.
        """
        body: dict[str, Any] = {}
        if compute is not None:
            body["compute"] = _compute_body(compute)
        if readme is not None:
            body["readme"] = readme
        if name is not None:
            body["name"] = name
        if description is not None:
            body["description"] = description
        if graph is not None:
            body["graph"] = graph
        if status is not None:
            body["status"] = status
        workflow_id = _resolve.workflow_id(self._transport, workflow)
        response = self._transport.request("PATCH", f"{_API}/{workflow_id}", json=body)
        return self._parse(Workflow, response["workflow"])

    def deploy(
        self,
        workflow: str,
        *,
        region: str = "auto",
        min_containers: int = 0,
        max_containers: int = 1,
        scaledown_window: int = 60,
    ) -> Workflow:
        """Deploy a workflow's endpoint. A workflow is created with one (deployed once there is something to run);
        this makes one for a workflow made before that - in ``region`` (``"auto"``: the one nearest you) with its
        autoscaling, its token on the answer once (``endpoint_token``): store it, its streams open with it - and
        deploys a failed or draft one again, in its own region.

        Args:
            workflow: Workflow name or id.
            region: Where the workflow is served: ``"us-east"`` (Virginia), ``"us-west"`` (Oregon), or ``"auto"``
                - the one nearest where this call is made. Fixed once the endpoint is first deployed.
            min_containers: Containers kept warm, 0-5. 0 scales to zero when no stream runs; more is billed
                continuously.
            max_containers: The most that run under load, 1-10, four streams each.
            scaledown_window: Seconds a container stays after its last run, 2-3600; after a
                stream, 30 at most.

        Raises:
            ConflictError: ``not_failed`` - a live endpoint: pause, resume or :meth:`update_endpoint` it instead.
            PaymentRequiredError: the organization has no compute credits to spend.
        """
        workflow_id = _resolve.workflow_id(self._transport, workflow)
        body = endpoint_body(
            region=region,
            min_containers=min_containers,
            max_containers=max_containers,
            scaledown_window=scaledown_window,
        )
        response = self._transport.request("POST", f"{_API}/{workflow_id}/deploy", json=body)
        return self._parse(Workflow, with_token(response))

    def pause(self, workflow: str) -> Workflow:
        """Pause a workflow: its endpoint stopped (nothing held, nothing billed), its streams and runs refused
        until it is resumed."""
        workflow_id = _resolve.workflow_id(self._transport, workflow)
        response = self._transport.request("POST", f"{_API}/{workflow_id}/pause")
        return self._parse(Workflow, response["workflow"])

    def resume(self, workflow: str) -> Workflow:
        """Resume a paused workflow: its endpoint deployed again on its graph as it is now - wait with
        :meth:`wait_until_live`."""
        workflow_id = _resolve.workflow_id(self._transport, workflow)
        response = self._transport.request("POST", f"{_API}/{workflow_id}/resume")
        return self._parse(Workflow, response["workflow"])

    def update_endpoint(
        self,
        workflow: str,
        *,
        min_containers: int | None = None,
        max_containers: int | None = None,
        scaledown_window: int | None = None,
    ) -> Workflow:
        """Change a workflow's endpoint's autoscaling (only what is given): a live one takes it at once. Raising the
        minimum keeps containers warm - billed whether or not a stream runs.

        Args:
            workflow: Workflow name or id.
            min_containers: Containers kept warm, 0-5 (0 scales to zero).
            max_containers: The most that run under load, 1-10, four streams each.
            scaledown_window: Seconds a container stays after its last run, 2-3600; after a
                stream, 30 at most.
        """
        workflow_id = _resolve.workflow_id(self._transport, workflow)
        response = self._transport.request(
            "PATCH",
            f"{_API}/{workflow_id}/endpoint",
            json=scaling_body(min_containers, max_containers, scaledown_window),
        )
        return self._parse(Workflow, response["workflow"])

    def wait_until_live(
        self,
        workflow: str | Workflow,
        *,
        timeout: float = _DEFAULT_LIVE_TIMEOUT,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        sleep: Callable[[float], None] | None = None,
    ) -> Workflow:
        """Poll a workflow until its endpoint is ``active`` - its runs and streams start without waiting for a deploy
        (an asleep one starts a container for each, about 20 seconds). One that runs its files but cannot stream as
        saved is live for its runs: ``endpoint.streams`` is False and ``error_message`` says why.

        Raises:
            ApiError: the workflow has no endpoint (``not_deployed``), nothing to run as saved
                (``workflow_not_runnable``), failed to deploy, or was paused. The workflow is the error's
                ``response``.
            PollTimeoutError: ``timeout`` elapsed first; it keeps deploying.
        """
        check_wait_args(poll_interval, timeout)
        workflow_id = (
            workflow.id
            if isinstance(workflow, Workflow)
            else _resolve.workflow_id(self._transport, workflow)
        )
        sleep_fn = sleep if sleep is not None else time.sleep
        deadline = time.monotonic() + timeout
        while True:
            current = self._parse(
                Workflow, self._transport.request("GET", f"{_API}/{workflow_id}")["workflow"]
            )
            if current.endpoint is not None and current.endpoint.status == "active":
                return current
            ended = not_coming_live(current)
            if ended is not None:
                raise ended
            if time.monotonic() >= deadline:
                raise PollTimeoutError(
                    f"Workflow '{current.name}' was not live within {timeout:.0f}s (endpoint: "
                    f"{current.endpoint.status if current.endpoint else 'none'}). Wait again with "
                    "client.workflows.wait_until_live(...)."
                )
            sleep_fn(poll_interval)

    @staticmethod
    def connect(
        workflow: Workflow, *, token: str, timeout: float = DEFAULT_TIMEOUT_S
    ) -> DeploymentClient[Any]:
        """A direct client of a workflow's endpoint - its streams, with its endpoint token (``endpoint_token`` from
        :meth:`deploy`, or revealed in the app): ``.open_stream(source)``, exactly as a
        deployment's. Each frame's ``result`` is typed by the frame's own model (a workflow's first Model block's
        task); ``frame.measures`` is each line's and zone's counts, ``frame.message`` the whole message.

        A workflow's endpoint takes streams, never a single image (``infer`` is refused: ``predict_unavailable``).

        Args:
            workflow: The workflow, as ``get``, ``deploy`` or ``wait_until_live`` answer it: its ``endpoint`` names where its streams open.
            token: The endpoint's ``pk_deploy_`` token (``endpoint_token`` from ``create``, or revealed in the app).
            timeout: Seconds a request to its endpoint may take.
        """
        endpoint = workflow.endpoint
        if endpoint is not None and endpoint.environment == "edge":
            raise ValueError(EDGE_WORKFLOW_NO_ENDPOINT)
        if endpoint is None or not endpoint.endpoint_url:
            raise ValueError(
                "The workflow has no endpoint to connect to: deploy the workflow (client.workflows.deploy(...))."
            )
        return DeploymentClient(endpoint.endpoint_url, token, timeout=timeout)

    def watch_run(
        self,
        run: str,
        *,
        token: str,
        timeout: float = _DEFAULT_WATCH_TIMEOUT,
        poll_interval: float = _DEFAULT_WATCH_POLL,
        sleep: Callable[[float], None] | None = None,
    ) -> DeploymentStream[Any]:
        """Watch a file run's live view as it runs - a video's, a dataset's or an export's run.

        The stream has the frames as the run processes them (``frames()``, each one's ``result`` typed by its first
        Model block's task; ``messages()`` every message), the live view drawn in the workflow's look (``whep_url``:
        any WHEP player, with the token), and its Stream and Overlay switched while it runs (``set_stream`` /
        ``set_overlay``: a run started with ``stream=False`` - the default - draws and encodes nothing until you turn
        it on)::

            created = client.workflows.run("Dock counter", source="dock.mp4")
            with client.workflows.watch_run(created.run_id, token="pk_deploy_...") as live:
                live.set_stream(True)  # its pictures, at whep_url
                for frame in live.frames():
                    print(frame.index, frame.result)

        Waits until the run is dispatched and its first frames are in (a queued run waits for its endpoint), then
        joins its live view on the workflow's endpoint (:meth:`~pictograph.DeploymentClient.join_stream`). The
        stream ends with the run (``ended``: ``"run_completed"``, ``"run_failed"`` or ``"run_cancelled"``);
        ``stop()`` - or leaving a ``with`` block - only stops watching, and closes the connection it opened.

        Args:
            run: The run's id (``run_id`` from :meth:`run`).
            token: The workflow's endpoint token (``pk_deploy_...``: ``endpoint_token`` from :meth:`create`, or
                revealed in the app).
            timeout: Most seconds to wait for its first frames (default 900).
            poll_interval: Seconds between checks meanwhile (default 2).
            sleep: Injectable sleep (tests pass a no-op); defaults to ``time.sleep``.

        Raises:
            ConflictError: ``no_live_view`` - the run has none (an image's, or a stream's: a stream session is
                watched as it is opened, :meth:`connect`); ``run_ended`` - it ended first.
            PollTimeoutError: the run's first frames did not come within ``timeout`` (the run goes on: watch
                it again).
            ValueError: the run's workflow has no endpoint, or ``poll_interval`` or ``timeout`` is not
                positive.
        """
        if poll_interval <= 0:
            raise ValueError(f"poll_interval must be > 0, got {poll_interval}")
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout}")
        sleep_fn = sleep if sleep is not None else time.sleep
        deadline = time.monotonic() + timeout
        while True:
            current = self.get_run(run)
            session = watchable_session(current)
            if session is not None:
                break
            if time.monotonic() >= deadline:
                raise PollTimeoutError(
                    f"Workflow run {run}'s live view was not up within {timeout:.0f}s (status: "
                    f"{current.status}; {current.dispatch_note or 'no frames yet'}). Watch the run again "
                    "with client.workflows.watch_run(...)."
                )
            sleep_fn(poll_interval)
        connection = self.connect(self.get(current.workflow_id), token=token)
        try:
            live = connection.join_stream(session)
        except BaseException:
            connection.close()
            raise
        live._owns(connection.close)
        return live

    def live_log(
        self,
        workflow: str,
        *,
        stream: RunLogStream = "frames",
        limit: int = 50,
        cursor: str | None = None,
        order: RunLogOrder = "desc",
        full: bool = False,
        class_name: str | None = None,
        track: str | int | None = None,
        branch: bool | None = None,
        min_confidence: float | None = None,
        source: str | None = None,
        event_type: str | None = None,
        trigger: str | None = None,
    ) -> RunLogPage:
        """The old name of :meth:`logs`, which reads the log now (every run's and stream's records, history
        or ``live=True``): one page of what the workflow's endpoint logged since its last deploy, newest first by
        default, with :meth:`run_log`'s filters and page shape.

        Args:
            workflow: Workflow name or id.
            stream: ``"frames"`` (default), ``"events"`` or ``"stats"``.
            limit: Records per page, 1-200 (default 50).
            cursor: The previous page's ``next_cursor`` (None: the first page).
            order: ``"desc"`` (newest first, default) or ``"asc"`` (oldest first). A cursor pages only the order
                it was made for.
            full: Also each frame's whole Pictograph record (``pictograph``) / each event's and stats' whole
                message (``message``).
            class_name: Frames and events with an annotation of this class.
            track: Frames and events with this track.
            branch: Frames and events a Condition block routed down this branch (``True`` / ``False``).
            min_confidence: Frames whose best annotation is at least this confident.
            source: One stream's records (each stream logs as its own source).
            event_type: Events of this type (``"event"``, ``"capture"``, ``"capture_uploaded"``).
            trigger: Events of this trigger.

        Raises:
            NotFoundError: the workflow is not deployed (``not_deployed``) or has no live log yet (``no_log``):
                its endpoint's ``logged`` says beforehand (a draft never deployed, or a paused endpoint, has none).
        """
        workflow_id = _resolve.workflow_id(self._transport, workflow)
        params = _log_params(
            stream=stream,
            limit=limit,
            cursor=cursor,
            order=order,
            full=full,
            class_name=class_name,
            track_id=track,
            branch=branch,
            min_confidence=min_confidence,
            source=source,
            event_type=event_type,
            trigger=trigger,
        )
        response = self._transport.request(
            "GET", f"{_API}/{workflow_id}/endpoint/log", params=params
        )
        return self._parse(RunLogPage, response)

    def iter_live_log(
        self,
        workflow: str,
        *,
        stream: RunLogStream = "frames",
        page_size: int = 200,
        order: RunLogOrder = "desc",
        full: bool = False,
        max_total: int | None = None,
        class_name: str | None = None,
        track: str | int | None = None,
        branch: bool | None = None,
        min_confidence: float | None = None,
        source: str | None = None,
        event_type: str | None = None,
        trigger: str | None = None,
    ) -> Iterator[RunLogRecord]:
        """The old name of :meth:`logs`, which reads the log now: every record :meth:`live_log` pages, page
        by page (its filters too); ``max_total`` stops after that many.

        Args:
            workflow: Workflow name or id.
            stream: ``"frames"`` (default), ``"events"`` or ``"stats"``.
            page_size: Records fetched per request, 1-200.
            order: ``"desc"`` (newest first, default) or ``"asc"``.
            full: Also each record's whole Pictograph record or message.
            max_total: Stop after this many records. ``None`` walks the whole stream.
            class_name, track, branch, min_confidence, source, event_type, trigger: :meth:`live_log`'s filters.
        """
        cursor: str | None = None
        seen = 0
        while True:
            page = self.live_log(
                workflow,
                stream=stream,
                limit=page_size,
                cursor=cursor,
                order=order,
                full=full,
                class_name=class_name,
                track=track,
                branch=branch,
                min_confidence=min_confidence,
                source=source,
                event_type=event_type,
                trigger=trigger,
            )
            for record in page.records:
                yield record
                seen += 1
                if max_total is not None and seen >= max_total:
                    return
            if not page.next_cursor:
                return
            cursor = page.next_cursor

    def live_log_summary(self, workflow: str) -> RunLogSummary:
        """The old name of :meth:`logs`: what the workflow's endpoint logged since its last deploy, each
        stream's count and its first and last record's time.

        Raises:
            NotFoundError: the workflow is not deployed (``not_deployed``) or has no live log yet (``no_log``):
                its endpoint's ``logged`` says beforehand.
        """
        workflow_id = _resolve.workflow_id(self._transport, workflow)
        response = self._transport.request("GET", f"{_API}/{workflow_id}/endpoint/log/summary")
        return self._parse(RunLogSummary, response)

    def delete(self, workflow: str) -> None:
        """Delete a workflow and its run history (its live endpoint is stopped first)."""
        workflow_id = _resolve.workflow_id(self._transport, workflow)
        self._transport.request("DELETE", f"{_API}/{workflow_id}")

    def bulk_delete(self, workflows: Sequence[str]) -> BulkDeleteResult:
        """Delete many workflows in one atomic, org-scoped server-side call.

        Issues a single request the backend resolves with chunked,
        organization-scoped deletes, so it never fans out N calls. Requires the
        ``member``, ``admin``, or ``owner`` role (same as :meth:`delete`).

        Args:
            workflows: Names to delete (UUIDs are accepted too).
                Duplicates are ignored; ids that don't resolve in your
                organization are reported in
                :attr:`~pictograph.models.common.BulkDeleteResult.not_found`
                rather than raising, so a re-run still succeeds.

        Returns:
            A :class:`~pictograph.models.common.BulkDeleteResult`.

        Raises:
            ForbiddenError: Your API key role cannot manage workflows.
            ValidationError: ``workflows`` is empty.
        """
        response = self._transport.request(
            "POST",
            f"{_API}/bulk-delete",
            json={"workflows": _resolve.workflow_ids(self._transport, workflows)},
        )
        return self._parse(BulkDeleteResult, response)

    @overload
    def run(
        self,
        workflow: str,
        *,
        source: RunSource,
        sample_fps: float | None = ...,
        outputs: RunOutputs | None = ...,
        stream: bool | None = ...,
        overlay: bool | None = ...,
        confidence: float | None = ...,
        wait: Literal[False] = ...,
        poll_interval: float = ...,
        timeout: float = ...,
    ) -> WorkflowRunCreated: ...

    @overload
    def run(
        self,
        workflow: str,
        *,
        source: RunSource,
        sample_fps: float | None = ...,
        outputs: RunOutputs | None = ...,
        stream: bool | None = ...,
        overlay: bool | None = ...,
        confidence: float | None = ...,
        wait: Literal[True],
        poll_interval: float = ...,
        timeout: float = ...,
    ) -> WorkflowRun: ...

    def run(
        self,
        workflow: str,
        *,
        source: RunSource,
        sample_fps: float | None = None,
        outputs: RunOutputs | None = None,
        stream: bool | None = None,
        overlay: bool | None = None,
        confidence: float | None = None,
        wait: bool = False,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        timeout: float = _DEFAULT_RUN_TIMEOUT,
    ) -> WorkflowRunCreated | WorkflowRun:
        """Run a workflow on an input: a video or an image, a dataset, or an export.

        A workflow's Source block holds no input - every run names its own. The run goes to
        the workflow's endpoint (queued until the endpoint is up and has room: the run's
        ``dispatch_note`` says what it waits for), on the workflow's GPU, each model at its
        block's precision, and is billed as the endpoint's uptime - a failed run too - with a
        SAM3 block's seconds charged once at its end.

        Args:
            workflow: Workflow name or id.
            source: What the run reads. One of:

                - **a local file's path** (``str`` / :class:`~pathlib.Path`) - a video or an
                  image on disk, uploaded (:meth:`upload_source`), then run.
                - **an** ``http(s)://`` **link** (``str``) to a video or an image - Pictograph
                  downloads it, then runs its copy (nothing passes through this machine). The
                  kind is read from the link's extension; for a link without one, use the
                  mapping form with ``"url"``.
                - **bytes** - a video or an image in memory (stdin, a buffer); its kind is read
                  from the bytes, then it is uploaded like a file.
                - a :class:`~pictograph.models.workflow.WorkflowRunInput` or the same as a
                  mapping: ``{"kind": "dataset", "dataset": "<name-or-id>", "directory": "/f"}``
                  (a dataset, or one folder of it), ``{"kind": "export", "export": "<name-or-id>"}``
                  (the images an export captured), ``{"kind": "video", "video": "<handle>"}`` /
                  ``{"kind": "image", "image": "<handle>"}`` (a file :meth:`upload_source`
                  stored), or ``{"kind": "video", "url": "https://..."}``.

                A mistyped mapping field raises here (``extra="forbid"``). A link is downloaded
                before the run starts (a video up to 1 GB, an image up to 25 MB, within ten
                minutes), so that call can take a while to return.
            sample_fps: A video's frames read a second - absent, every frame at the video's own
                rate: for a video given as a file, bytes or a link (or in the mapping, as
                ``sample_fps``).
            outputs: What the run writes beside its log - a
                :class:`~pictograph.models.workflow.WorkflowRunOutputs` or the same as a mapping
                (absent: nothing but its log). A workflow's Sink block holds no settings: a run's
                outputs are its own. ``{"annotated_video": True}`` writes the run as a video drawn
                as its blocks draw it; ``{"annotations": {"dataset": "<name-or-id>", "directory":
                "/drafts"}}`` saves its frames or images with their annotations into that folder
                (no dataset: the one it runs on); ``event_capture`` / ``passive_capture`` save a
                video's frames at the events picked, or every so many seconds; ``webhook``
                (``{"endpoint": "<id>", "events": [...]}``) is sent its events and its end. The
                run's row answers what it wrote (``WorkflowRun.outputs``).
            stream: A video's, a dataset's or an export's run has a live view - its frames shown as it processes them,
                drawn in the workflow's look. ``True`` starts the run with its pictures sent; absent or ``False``,
                none are drawn or encoded until the live view is turned on (:meth:`watch_run`, then
                ``set_stream(True)``) - a run nobody watches spends nothing on a picture. Results go on either way.
            overlay: The live view's overlay as the run starts (absent: on). Neither is given for an
                image.
            confidence: Every whole-frame model's confidence as the run starts, over 0 and at most 1 (absent: each
                Model block's own). A Crop block's models keep theirs, a class with its own threshold keeps it, and a
                Filter block's minimum still applies. Move the confidence while a video's, a dataset's or an export's
                run goes on, through its live view (:meth:`watch_run`, then ``set_confidence``).
            wait: Poll until the run ends and return the whole :class:`WorkflowRun` (raises on
                an error, a cancel or a timeout, as :meth:`wait_for_run`). Else return at once.
            poll_interval: Seconds between checks when ``wait`` (default 5).
            timeout: Most seconds to wait when ``wait`` (default 3600).

        Returns:
            A :class:`WorkflowRunCreated` (``run_id`` + ``status_url``), or with ``wait=True``
            the ended :class:`WorkflowRun`.

        Raises:
            NotFoundError: The workflow, or a dataset or an export it names, is not in your
                organization.
            ValidationError: The input cannot run this graph (400) - a single image under a
                Track or Measure block - or its outputs cannot be written (``invalid_outputs``:
                an output this input does not take, Write annotations with no dataset on an
                input that has none, an event the workflow does not offer), or a handle outside
                your organization, or a link that answered with a web page instead of the file.
                A link larger than its cap is a 413.
            ConflictError: The workflow's endpoint cannot take a run (409: ``workflow_paused``
                - resume the workflow; ``endpoint_failed`` - deploy again;
                ``workflow_not_runnable`` - nothing to run as saved).
            PaymentRequiredError: The organization cannot spend at all (402).
            ValueError: A file, link or bytes whose kind can't be read, a ``sample_fps``
                given for something that is no video, ``stream`` / ``overlay`` given for an
                image, or a ``confidence`` that is not over 0 and at most 1 (raised here, before
                any request).
        """
        # Everything that can be refused here is, before the first request.
        out_body = workflow_outputs_body(outputs)
        prepared = _prepare_run_input(source)
        sniffed = _sniff_media(prepared) if isinstance(prepared, bytes) else None
        local_kind = _local_source_kind(prepared) if isinstance(prepared, Path) else None
        live = _live_view_fields(_prepared_kind(prepared, local_kind, sniffed), stream, overlay)
        asked = confidence_value(confidence)
        if isinstance(prepared, WorkflowRunInput):
            prepared = _with_rate(prepared, sample_fps)
        elif (
            sample_fps is not None and (local_kind or (sniffed[0] if sniffed else None)) != "video"
        ):
            raise ValueError("sample_fps is a video's: this source is an image.")
        workflow_id = _resolve.workflow_id(self._transport, workflow)
        if isinstance(prepared, Path) and local_kind is not None:
            src = _local_input(local_kind, self.upload_source(prepared), sample_fps)
        elif isinstance(prepared, bytes) and sniffed is not None:
            kind, filename, content_type = sniffed
            src = _local_input(
                kind,
                self._upload_data(prepared, filename=filename, content_type=content_type),
                sample_fps,
            )
        else:
            src = cast("WorkflowRunInput", prepared)
        body: dict[str, Any] = {"source": src.model_dump(exclude_none=True), **live}
        if out_body is not None:
            body["outputs"] = out_body
        if asked is not None:
            body["confidence"] = asked
        response = self._transport.request(
            "POST",
            f"{_API}/{workflow_id}/run",
            json=body,
            timeout=_run_timeout(src),
        )
        created = self._parse(WorkflowRunCreated, response)
        if not wait:
            return created
        return self.wait_for_run(created.run_id, poll_interval=poll_interval, timeout=timeout)

    def invoke(
        self,
        workflow: str,
        *,
        source: RunSource,
        sample_fps: float | None = None,
        outputs: RunOutputs | None = None,
        stream: bool | None = None,
        overlay: bool | None = None,
        confidence: float | None = None,
        wait: bool = False,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        timeout: float = _DEFAULT_RUN_TIMEOUT,
    ) -> WorkflowRunCreated | WorkflowRun:
        """The old name of :meth:`run` (it takes the same arguments and does the same)."""
        if wait:
            return self.run(
                workflow,
                source=source,
                sample_fps=sample_fps,
                outputs=outputs,
                stream=stream,
                overlay=overlay,
                confidence=confidence,
                wait=True,
                poll_interval=poll_interval,
                timeout=timeout,
            )
        return self.run(
            workflow,
            source=source,
            sample_fps=sample_fps,
            outputs=outputs,
            stream=stream,
            overlay=overlay,
            confidence=confidence,
            poll_interval=poll_interval,
            timeout=timeout,
        )

    def upload_source(self, file_path: str | Path, *, content_type: str | None = None) -> str:
        """Upload a local video or image to run a workflow on; returns its handle.

        Streams the file straight to object storage (a signed PUT URL - no API hop, so a
        multi-GB video never passes through the API), under your organization's prefix, and
        returns the handle a run's input names (``{"kind": "video", "video": handle}``).
        :meth:`run` calls this for you when given a local path; use it to upload once and run
        several times. Needs a ``member``+ API key.
        """
        path = Path(file_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Source file not found: {path}")
        ct = content_type or _content_type_for(path)
        info = self._parse(
            WorkflowUploadInfo,
            self._transport.request(
                "POST", f"{_API}/upload-url", json={"filename": path.name, "content_type": ct}
            ),
        )
        self._transport.upload_external(info.upload_url, path, content_type=ct)
        return info.handle

    def _upload_data(self, data: bytes, *, filename: str, content_type: str) -> str:
        """:meth:`upload_source` for bytes already in memory (stdin, a buffer)."""
        info = self._parse(
            WorkflowUploadInfo,
            self._transport.request(
                "POST",
                f"{_API}/upload-url",
                json={"filename": filename, "content_type": content_type},
            ),
        )
        self._transport.upload_external(info.upload_url, data, content_type=content_type)
        return info.handle

    def get_run(self, run: str) -> WorkflowRun:
        """Poll a run. When ``status == "completed"`` read ``artifacts`` (signed URLs)."""
        response = self._transport.request("GET", f"{_API}/runs/{run}")
        return self._parse(WorkflowRun, response["run"])

    def run_log(
        self,
        run: str,
        *,
        stream: RunLogStream = "events",
        limit: int = 50,
        cursor: str | None = None,
        order: RunLogOrder = "asc",
        full: bool = False,
        class_name: str | None = None,
        track: str | int | None = None,
        branch: bool | None = None,
        min_confidence: float | None = None,
        source: str | None = None,
        event_type: str | None = None,
        trigger: str | None = None,
    ) -> RunLogPage:
        """The old name of :meth:`logs`, which reads the log now (``session=`` the run's id): one page of a
        run's log, the frames, events or stats the engine logged as it ran.

        Every run writes a log (its :attr:`~pictograph.models.workflow.WorkflowRun.has_log`).
        A run's events (each trigger that fired, each capture and its upload) and stats are
        logged on every plan; every frame is logged on paid plans (``log_frames``).

        Args:
            run: The run's id.
            stream: ``"events"`` (default), ``"frames"`` or ``"stats"``.
            limit: Records per page, 1-200 (default 50).
            cursor: The previous page's ``next_cursor`` (None: the first page).
            order: ``"asc"`` (oldest first, default) or ``"desc"`` (newest first). A
                cursor pages only the order it was made for.
            full: Also each frame's whole Pictograph record (``pictograph``) / each event's
                and stats' whole message (``message``).
            class_name: Frames and events with an annotation of this class.
            track: Frames and events with this track.
            branch: Frames and events a Condition block routed down this branch (``True`` / ``False``).
            min_confidence: Frames whose best annotation is at least this confident.
            source: One source's records.
            event_type: Events of this type (``"event"``, ``"capture"``, ``"capture_uploaded"``).
            trigger: Events of this trigger.

        Returns:
            The page; ``next_cursor`` is None on the last one. :meth:`iter_run_log` pages
            for you.

        Raises:
            NotFoundError: The run is not in your organization, or has no log.
        """
        params = _log_params(
            stream=stream,
            limit=limit,
            cursor=cursor,
            order=order,
            full=full,
            class_name=class_name,
            track_id=track,
            branch=branch,
            min_confidence=min_confidence,
            source=source,
            event_type=event_type,
            trigger=trigger,
        )
        response = self._transport.request("GET", f"{_API}/runs/{run}/log", params=params)
        return self._parse(RunLogPage, response)

    def iter_run_log(
        self,
        run: str,
        *,
        stream: RunLogStream = "events",
        page_size: int = 200,
        order: RunLogOrder = "asc",
        full: bool = False,
        max_total: int | None = None,
        class_name: str | None = None,
        track: str | int | None = None,
        branch: bool | None = None,
        min_confidence: float | None = None,
        source: str | None = None,
        event_type: str | None = None,
        trigger: str | None = None,
    ) -> Iterator[RunLogRecord]:
        """The old name of :meth:`logs` (``session=`` the run's id): every record of a run's log stream,
        page by page (:meth:`run_log`'s filters)::

            for event in client.workflows.iter_run_log(run, stream="events"):
                print(event.ts, event.trigger, event.rule_values)

        ``max_total`` stops after that many records.
        """
        cursor: str | None = None
        seen = 0
        while True:
            page = self.run_log(
                run,
                stream=stream,
                limit=page_size,
                cursor=cursor,
                order=order,
                full=full,
                class_name=class_name,
                track=track,
                branch=branch,
                min_confidence=min_confidence,
                source=source,
                event_type=event_type,
                trigger=trigger,
            )
            for record in page.records:
                yield record
                seen += 1
                if max_total is not None and seen >= max_total:
                    return
            if not page.next_cursor:
                return
            cursor = page.next_cursor

    def run_log_summary(self, run: str) -> RunLogSummary:
        """The old name of :meth:`logs`: what a run logged, each stream's record count (from the log
        itself), its first and last record's time, and whether the plan logs frames (``log_frames``).

        Raises:
            NotFoundError: The run is not in your organization, or has no log.
        """
        response = self._transport.request("GET", f"{_API}/runs/{run}/log/summary")
        return self._parse(RunLogSummary, response)

    def list_runs(
        self, workflow: str, *, limit: int = 50, offset: int = 0, kind: WorkflowRunsKind = "all"
    ) -> Sequence[WorkflowRunSummary]:
        """A single page of a workflow's runs, newest first.

        Each item is a slim :class:`WorkflowRunSummary` (status, progress, frame
        counts, a settled/estimated ``cost_micro_usd``, ``artifact_count``, error)
        - not the bulky per-run record. Call :meth:`get_run` for a single run's
        full :class:`WorkflowRun` (including signed artifact download URLs).

        Args:
            workflow: Workflow name or id.
            limit: Page size, 1-100 (default 50).
            offset: Rows to skip (default 0). A request past the last run returns
                an empty page, not an error.
            kind: ``"all"`` (default), ``"file"`` (a video, image or dataset run) or
                ``"stream"`` - each stream session on the workflow's endpoint is a run of
                it (its ``source.kind`` is ``"stream"``).

        Returns:
            The page of runs. Use :meth:`iter_runs` to page automatically.
        """
        workflow_id = _resolve.workflow_id(self._transport, workflow)
        response = self._transport.request(
            "GET", f"{_API}/{workflow_id}/runs", params=_runs_params(limit, offset, kind)
        )
        return self._parse_list(WorkflowRunSummary, response.get("data", []))

    def iter_runs(
        self,
        workflow: str,
        *,
        page_size: int = 50,
        max_total: int | None = None,
        kind: WorkflowRunsKind = "all",
    ) -> OffsetPager[WorkflowRunSummary]:
        """Auto-paging iterator over every run of a workflow, newest first.

        Resolves ``workflow`` once, then pages ``list_runs`` for you::

            for run in client.workflows.iter_runs("Line counter"):
                print(run.id, run.status, run.cost_micro_usd)
        """
        workflow_id = _resolve.workflow_id(self._transport, workflow)

        def fetch(offset: int, limit: int) -> Mapping[str, Any]:
            return cast(
                "Mapping[str, Any]",
                self._transport.request(
                    "GET",
                    f"{_API}/{workflow_id}/runs",
                    params=_runs_params(limit, offset, kind),
                ),
            )

        return OffsetPager(
            fetch,
            items_key="data",
            page_size=page_size,
            max_total=max_total,
            parse_item=lambda raw: self._parse(WorkflowRunSummary, raw),
        )

    def cancel_run(self, run: str) -> None:
        """Cancel an in-flight run (stops the GPU job). The run is FREE - workflows
        bill on success only, so a cancelled run is never charged (no refund needed)."""
        self._transport.request("POST", f"{_API}/runs/{run}/cancel")

    def bulk_cancel_runs(self, runs: Sequence[str]) -> BulkActionResult:
        """Cancel many in-flight workflow runs in one call.

        Each run is billed as with :meth:`cancel_run`. Duplicate ids are collapsed; an
        id that is not in your organization, or a run already over, lands in
        :attr:`~pictograph.models.common.BulkActionResult.not_found` instead of
        raising. Needs member or above.
        """
        response = self._transport.request(
            "POST", f"{_API}/runs/bulk-cancel", json={"runs": list(runs)}
        )
        return self._parse(BulkActionResult, response)

    def wait_for_run(
        self,
        run: str,
        *,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        timeout: float = _DEFAULT_RUN_TIMEOUT,
        sleep: Callable[[float], None] | None = None,
    ) -> WorkflowRun:
        """Poll a current until it reaches a terminal status, then return it.

        Returns the current on ``completed``. Raises :class:`ApiError` if the current ends
        ``error`` or ``cancelled``, and :class:`PollTimeoutError` if ``timeout``
        elapses first (the current keeps going server-side - re-poll via :meth:`get_run`).

        Args:
            run: The current UUID from :meth:`current`.
            poll_interval: Seconds between checks (default 5s).
            timeout: Max seconds to wait (default 3600, a run's longest).
            sleep: Injectable sleep (tests pass a no-op); defaults to ``time.sleep``.
        """
        if poll_interval <= 0:
            raise ValueError(f"poll_interval must be > 0, got {poll_interval}")
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout}")
        sleep_fn = sleep if sleep is not None else time.sleep
        deadline = time.monotonic() + timeout
        while True:
            current = self.get_run(run)
            if current.status == "completed":
                return current
            if current.status in ("error", "cancelled"):
                raise ApiError(
                    f"Workflow run {run} ended with status '{current.status}': "
                    f"{current.error or 'no error message provided'}",
                    response=current.model_dump(mode="json"),
                    code=job_end_code(current.status),
                )
            if time.monotonic() >= deadline:
                raise PollTimeoutError(
                    f"Workflow run {run} did not complete within {timeout:.0f}s "
                    f"(last status: {current.status}). Fetch later via "
                    f"client.workflows.get_run(...)."
                )
            sleep_fn(poll_interval)
