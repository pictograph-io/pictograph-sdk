"""Deployments resource - manage org-level model inference deployments.

A deployment serves a trained model on a GPU (T4, L4 or A100) as a TensorRT engine of the
model, built for the deployment's GPU at its precision.
:meth:`Deployments.create` answers at once, ``provisioning``; the deployment turns ``active``
when its server is up - about a minute when the model's engine is already built for that GPU
and precision, a few minutes for a model's first deployment there, which builds it first
(``Deployment.engine_build`` shows the build). :meth:`Deployments.wait_until_active` waits for
that; then call the endpoint directly with
:class:`pictograph.resources._deployment_client.DeploymentClient` (see
:meth:`Deployments.connect`). Billing is by uptime and by the data its requests send through
its endpoint (per GiB), not per request; pause a deployment to stop billing, resume to bring
it back. A deployment has no request ceiling unless you set one (``rate_limit_rpm``).
:meth:`Deployments.update` changes its autoscaling, name, README and ceiling after it was
created (a live deployment takes a scaling change at once, with no redeploy).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from pictograph._http.pagination import OffsetPager
from pictograph.exceptions import ApiError, PollTimeoutError, job_end_code
from pictograph.models.common import BulkActionResult, BulkDeleteResult
from pictograph.models.deployment import (
    CreatedDeployment,
    Deployment,
    DeploymentComputeOptions,
    DeploymentEnvironment,
    DeploymentGpuType,
    DeploymentPrecision,
    DeploymentQuote,
    DeploymentStatus,
    EdgeSession,
    EdgeStreamSession,
)
from pictograph.models.live_log import LogSummary
from pictograph.models.local import LocalAccelerator, LocalBundle, LocalPrecision
from pictograph.resources import _resolve
from pictograph.resources._base import Resource
from pictograph.resources._deployment_client import DEFAULT_TIMEOUT_S, DeploymentClient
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
from pictograph.resources._outputs import RunOutputs, deployment_outputs_body
from pictograph.resources.jobs import check_wait_args

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from datetime import datetime, timedelta

    from pictograph.inference.results import (
        AnomalyResult,
        AnyResult,
        ClassificationResult,
        DetectionResult,
        InstanceSegmentationResult,
        KeypointResult,
        SemanticSegmentationResult,
        TaskName,
        TextRecognitionResult,
    )
    from pictograph.models.live_log import LogKind, LogRecord

_API_PATH = "/api/v1/developer/deployments/"

#: How long :meth:`Deployments.wait_until_active` waits by default: a stored engine starts in
#: seconds, and a model's first engine on a GPU builds in a few minutes at most.
_DEFAULT_WAIT_TIMEOUT = 900.0
_DEFAULT_POLL_INTERVAL = 3.0


def not_coming_up(deployment: Deployment) -> ApiError | None:
    """The error :meth:`Deployments.wait_until_active` raises when waiting cannot make
    ``deployment`` active - it failed, or it was paused or terminated - else None.

    The deployment itself is the error's ``response`` (its ``model_dump``), so a caller reads
    its ``id``, ``status`` and ``error_message`` without another request.
    """
    status = deployment.status
    if status == "failed":
        return ApiError(
            f"Deployment '{deployment.name}' failed: "
            f"{deployment.error_message or 'no error message provided'}",
            response=deployment.model_dump(mode="json"),
            code=job_end_code("failed"),
            fix=(
                "Fix what the error names, then delete the deployment and create another "
                "(a failed deployment cannot be resumed)."
            ),
        )
    if status in ("paused", "terminated"):
        fix = (
            "Resume the deployment (client.deployments.resume(...)), then wait again."
            if status == "paused"
            else "Create a new deployment of the model."
        )
        return ApiError(
            f"Deployment '{deployment.name}' is {status}: waiting will not change that.",
            response=deployment.model_dump(mode="json"),
            code=job_end_code("cancelled"),
            fix=fix,
        )
    return None


def still_provisioning(deployment: Deployment, timeout: float) -> PollTimeoutError:
    """The error :meth:`Deployments.wait_until_active` raises when its timeout runs out first."""
    build = deployment.engine_build
    building = (
        ", building the TensorRT engine" if build is not None and build.state == "building" else ""
    )
    return PollTimeoutError(
        f"Deployment '{deployment.name}' did not turn active within {timeout:.0f}s (last "
        f"status: {deployment.status}{building}). The deployment is still provisioning - wait again with "
        "client.deployments.wait_until_active(...)."
    )


# A cloud deployment's settings an edge one does not have, at the defaults ``create`` gives them:
# set otherwise for an edge deployment, ``create`` refuses them (the server would too).
_CLOUD_DEFAULTS: dict[str, Any] = {
    "region": "auto",
    "gpu_type": "t4",
    "min_containers": 0,
    "max_containers": 1,
    "scaledown_window": 60,
    "rate_limit_rpm": None,
}

# Why an edge deployment has no endpoint to connect to.
EDGE_NO_ENDPOINT = (
    "An edge deployment runs in the browser of whoever opens it, on that device's own GPU: it has "
    "no endpoint to call. Run the deployment from the app's Run view; "
    "client.deployments.edge_session(...) reads what the browser runs it with."
)


def create_body(
    model_id: str,
    *,
    name: str | None,
    region: str,
    gpu_type: str,
    precision: str | None,
    min_containers: int,
    max_containers: int,
    scaledown_window: int,
    rate_limit_rpm: int | None,
    inference_config: dict[str, Any] | None,
    environment: str = "cloud",
) -> dict[str, Any]:
    """What :meth:`Deployments.create` sends (and its async twin): the optional values only when
    given - a precision not given is the server's default (``fp16``, in the cloud and on the
    edge). An edge deployment sends its precision alone -
    a cloud setting given for it is a ``ValueError`` before any request (refused, never ignored)."""
    if environment == "edge":
        given = {
            "region": region,
            "gpu_type": gpu_type,
            "min_containers": min_containers,
            "max_containers": max_containers,
            "scaledown_window": scaledown_window,
            "rate_limit_rpm": rate_limit_rpm,
        }
        cloud_only = [k for k, v in given.items() if v != _CLOUD_DEFAULTS[k]]
        if cloud_only:
            raise ValueError(
                "An edge deployment runs in the browser, on the viewer's own GPU: "
                f"{', '.join(cloud_only)} {'is a cloud setting' if len(cloud_only) == 1 else 'are cloud settings'}."
            )
        edge: dict[str, Any] = {
            "model": model_id,
            "environment": "edge",
            "inference_config": inference_config or {},
        }
        if precision is not None:
            edge["precision"] = precision
        if name is not None:
            edge["name"] = name
        return edge
    body: dict[str, Any] = {
        "model": model_id,
        "region": region,
        "gpu_type": gpu_type,
        "min_containers": min_containers,
        "max_containers": max_containers,
        "scaledown_window": scaledown_window,
        "inference_config": inference_config or {},
    }
    if precision is not None:
        body["precision"] = precision
    if name is not None:
        body["name"] = name
    if rate_limit_rpm is not None:
        body["rate_limit_rpm"] = rate_limit_rpm
    return body


def update_changes(
    min_containers: int | None,
    max_containers: int | None,
    scaledown_window: int | None,
    name: str | None = None,
    readme: str | None = None,
    rate_limit_rpm: int | None = None,
) -> dict[str, int | str]:
    """What :meth:`Deployments.update` sends: only the values given (``0`` and ``""`` are
    values, not "not given": an empty ``readme`` clears it, a ``rate_limit_rpm`` of ``0`` removes
    the ceiling). Raises ``ValueError`` when none is, before any request."""
    given: dict[str, int | str | None] = {
        "name": name,
        "readme": readme,
        "min_containers": min_containers,
        "max_containers": max_containers,
        "scaledown_window": scaledown_window,
        "rate_limit_rpm": rate_limit_rpm,
    }
    changes = {key: value for key, value in given.items() if value is not None}
    if not changes:
        raise ValueError(
            "Nothing to change: pass name, readme, min_containers, max_containers, "
            "scaledown_window or rate_limit_rpm."
        )
    return changes


class Deployments(Resource):
    """Operations on model deployments in your organization."""

    def list(
        self,
        *,
        model: str | None = None,
        name: str | None = None,
        status: DeploymentStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Deployment]:
        """Single-page list of deployments in your organization.

        Args:
            model: Only deployments of this model, by name or id.
            name: Exact deployment name.
            status: Only deployments in this state.
            limit: Page size.
            offset: Pagination offset.
        """
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if model is not None:
            params["model"] = _resolve.model_id(self._transport, model)
        if name is not None:
            params["name"] = name
        if status is not None:
            params["status"] = status
        response = self._transport.request("GET", _API_PATH, params=params)
        return self._parse_list(Deployment, response.get("deployments", []))

    def iter(
        self,
        *,
        model: str | None = None,
        name: str | None = None,
        status: DeploymentStatus | None = None,
        page_size: int = 50,
        max_total: int | None = None,
    ) -> OffsetPager[Deployment]:
        """Auto-paging iterator across every deployment in your organization.

        Filters mirror :meth:`list`.
        """
        base: dict[str, Any] = {}
        if model is not None:
            base["model"] = _resolve.model_id(self._transport, model)
        if name is not None:
            base["name"] = name
        if status is not None:
            base["status"] = status

        def fetch(offset: int, limit: int) -> Mapping[str, Any]:
            params = {**base, "offset": offset, "limit": limit}
            return cast(
                "Mapping[str, Any]", self._transport.request("GET", _API_PATH, params=params)
            )

        return OffsetPager(
            fetch,
            items_key="deployments",
            page_size=page_size,
            max_total=max_total,
            parse_item=lambda raw: self._parse(Deployment, raw),
        )

    def get(self, deployment: str) -> Deployment:
        """Fetch one deployment, by name or id."""
        deployment_id = _resolve.deployment_id(self._transport, deployment)
        response = self._transport.request("GET", f"{_API_PATH}{deployment_id}")
        return self._parse(Deployment, response["deployment"])

    def logs(
        self,
        deployment: str,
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
    ) -> Iterator[LogRecord]:
        """The deployment's Live log: every session's and every device's records - its frames, events, captures,
        stats and each stream's status. ``live=True`` gives them as they arrive, for as long as you loop; without it,
        the history, oldest first, read page by page as you loop.

        Example::

            for record in client.deployments.logs("loading-dock", live=True):
                print(record.time, record.kind, [a.name for a in record.annotations])

            for record in client.deployments.logs(
                "loading-dock", live=True, classes=["forklift"], min_confidence=0.6
            ):
                ...

            for record in client.deployments.logs("loading-dock", since="1h"):  # the history alone
                ...

        The filters are applied by the server: what they leave out is never sent. A live connection is opened
        again from where it stood whenever it drops (or the server ends it, every few minutes): nothing is lost or
        seen twice. A ``gap`` record stands in for records it could not carry (it fell more than the live window
        behind): read them from the history with its ``gap.backfill`` as ``cursor``, up to its ``time``.

        Args:
            deployment: The deployment's name.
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
            session: One stream's records: the stream's id.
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

        Returns:
            An iterator of :class:`~pictograph.models.live_log.LogRecord`.

        Raises:
            NotFoundError: no deployment has that name (raised when the first record is read, as every error
                the API answers is).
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
        )
        path = log_path(_API_PATH, deployment)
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
        deployment: str,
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
    ) -> LogSummary:
        """The deployment's Live log counted per bucket of time: its frames and their annotations, its events,
        captures and status records, each class's frames and each trigger's events - every bucket of the window
        (the empty ones too, oldest first) and the window's totals. Counted by the server from the log's light
        columns: a day's summary costs about what one page of records does, never a read of every record.

        Example::

            summary = client.deployments.logs_summary("loading-dock", since="1d", interval="1h")
            for bucket in summary.buckets:
                print(bucket.start, bucket.frames, bucket.classes.get("forklift", 0))
            print(summary.totals.events, summary.totals.triggers)

        Args:
            deployment: The deployment's name.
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
            session: One stream's records: the stream's id.
            triggers: Only these triggers' events and captures.
            text: Only the frames, events and captures of a frame this text was read on. Part of the text is enough;
                case, spaces and marks do not count.

        Returns:
            A :class:`~pictograph.models.live_log.LogSummary`.

        Raises:
            NotFoundError: no deployment has that name.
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
        )
        response = self._transport.request(
            "GET", summary_path(_API_PATH, deployment), params=params
        )
        return self._parse(LogSummary, response)

    def compute_options(self, *, region: str = "auto") -> DeploymentComputeOptions:
        """What a deployment may run with: ``regions``, the regions it can run in (``region`` is
        the one these prices are for); ``options``, the GPU tiers (T4, L4, A100), each with its
        container (GPU memory, CPU cores, memory) and one container's price per minute and per
        hour there; and ``precisions``, each precision its TensorRT engine is built at (``fp16``,
        the default, first; then ``fp32``), in the server's words.

        Args:
            region: A region's id, or ``"auto"`` - the one nearest where this call is made.
        """
        response = self._transport.request(
            "GET", f"{_API_PATH}compute-options", params={"region": region}
        )
        return self._parse(DeploymentComputeOptions, response)

    def quote(
        self,
        *,
        gpu_type: DeploymentGpuType = "t4",
        min_containers: int = 0,
        max_containers: int = 1,
        region: str = "auto",
    ) -> DeploymentQuote:
        """What a deployment costs while it is up (micro-USD), BEFORE creating it.

        The arguments are :meth:`create`'s, so you can quote and then create with the same
        values. ``min_containers=0`` quotes scale-to-zero (billed only while a container is
        up); ``>=1`` keeps that many warm, billed continuously.
        ``cost_per_hour_micro_usd`` is the warm cost (one container's when it scales to zero)
        and ``max_cost_per_hour_micro_usd`` the cost with every container up to
        ``max_containers`` running. ``transfer_per_gib_micro_usd`` is the price of a GiB of its
        requests' data (each image sent through the endpoint and its answer), billed on top of
        the uptime.

        Args:
            gpu_type: ``"t4"`` (16 GB), ``"l4"`` (24 GB) or ``"a100"`` (40 GB).
            min_containers: Containers kept warm (``0`` scales to zero).
            max_containers: Autoscale ceiling.
            region: Where the deployment would run: a region's id, or ``"auto"`` - the
                one nearest where this call is made. A region's price is its own.
        """
        params: dict[str, Any] = {
            "gpu_type": gpu_type,
            "min_containers": min_containers,
            "max_containers": max_containers,
            "region": region,
        }
        response = self._transport.request("GET", f"{_API_PATH}quote", params=params)
        return self._parse(DeploymentQuote, response["quote"])

    def create(
        self,
        model: str,
        *,
        name: str | None = None,
        environment: DeploymentEnvironment = "cloud",
        region: str = "auto",
        gpu_type: DeploymentGpuType = "t4",
        precision: DeploymentPrecision | None = None,
        min_containers: int = 0,
        max_containers: int = 1,
        scaledown_window: int = 60,
        rate_limit_rpm: int | None = None,
        inference_config: dict[str, Any] | None = None,
    ) -> CreatedDeployment:
        """Deploy a trained model to a live inference endpoint, on a GPU - or to the edge.

        ``environment="edge"`` deploys it to run in the browser of whoever opens it, on that device's own
        GPU: it holds nothing and bills nothing, takes only ``precision`` - ``"fp16"`` unless you name
        ``"fp32"`` - and returns no token (``auth_token`` is None); a region, GPU, scaling or request
        ceiling given for it raises ``ValueError``. An edge deployment is ``active`` at once when its
        model has an ONNX graph at that precision; a model's first edge deployment at FP16 has its FP16
        graph built first (a minute or two, never billed), the deployment ``provisioning`` until then
        (``engine_build`` reports it) - wait with :meth:`wait_until_active`. Run the deployment from the
        app's Run view; :meth:`edge_session` reads what the browser runs it with (its ``fallback`` graph
        is what a GPU without 16-bit shaders runs instead of an FP16 one).

        The deployment serves a TensorRT engine of the model, built for ``gpu_type`` at ``precision``. The call answers
        at once with the deployment ``provisioning``, and the deployment turns ``active`` when its server is up - about
        a minute when that engine is already built; a model's first deployment on a GPU at a precision builds it first,
        a few minutes (``deployment.engine_build`` reports the build). Wait with :meth:`wait_until_active`, then call
        the endpoint via :meth:`connect`.

        Returns the deployment plus its plaintext bearer token - store it securely; the API
        never returns it again (a member can reveal it from the deployment's Analytics in the
        app).

        Args:
            model: Trained model by name (status ``ready``); an id also works.
            name: Deployment name, unique among your organization's live deployments; the
                model's name when omitted.
            region: Where the deployment runs - ``"us-east"`` or ``"us-west"``
                (``compute_options().regions``), or ``"auto"``: the region nearest where this
                call is made. Pick the region nearest the callers and cameras; it is set here
                and never changes.
            gpu_type: ``"t4"`` (16 GB), ``"l4"`` (24 GB) or ``"a100"`` (40 GB). There is no
                CPU tier.
            precision: ``"fp16"`` (the default) is faster and accuracy-equivalent, not
                output-identical; ``"fp32"`` serves the model as trained.
            min_containers: Containers kept warm (``0`` scales to zero; at most 5).
            max_containers: Autoscale ceiling (at most 10).
            scaledown_window: Idle seconds before a container scales down; after a stream, 30
                at most.
            rate_limit_rpm: The request ceiling: requests a minute past which its endpoint
                answers 429 (``RateLimitError``, with ``Retry-After``). None, the default, is no
                ceiling: what the deployment costs is bounded by ``max_containers`` and
                your budget.
            inference_config: Defaults for every request, such as ``{"confidence": 0.4}``.
        """
        body = create_body(
            _resolve.model_id(self._transport, model),
            name=name,
            region=region,
            gpu_type=gpu_type,
            precision=precision,
            min_containers=min_containers,
            max_containers=max_containers,
            scaledown_window=scaledown_window,
            rate_limit_rpm=rate_limit_rpm,
            inference_config=inference_config,
            environment=environment,
        )
        response = self._transport.request("POST", _API_PATH, json=body)
        return self._parse(CreatedDeployment, response)

    def edge_session(self, deployment: str) -> EdgeSession:
        """What a browser runs an edge deployment with: its ONNX graph (a URL good for 60 minutes,
        and the key to cache its bytes by), the config its engine reads it by, its inference
        defaults, the look its live view is drawn in, and its log (where to write it, with this
        session's token). The app's Run view runs it from exactly this.

        Any role may ask; it costs nothing. Raises ``ConflictError`` for a cloud deployment or one
        that is not active.
        """
        deployment_id = _resolve.deployment_id(self._transport, deployment)
        response = self._transport.request("POST", f"{_API_PATH}{deployment_id}/edge-session")
        return self._parse(EdgeSession, response["session"])

    def local_bundle(
        self,
        deployment: str,
        *,
        accelerator: LocalAccelerator = "silicon",
        precision: LocalPrecision | None = None,
    ) -> LocalBundle:
        """What Pictograph local runs the deployment with on your own device, offline: its compiled spec, each
        model's config and its program for ``accelerator`` (a Core ML program for Apple silicon, the ONNX graph for
        CUDA), THE look's settings and its inference defaults. ``pictograph local deployments pull`` keeps it.

        Any role may ask; it costs nothing.

        Args:
            deployment: The deployment, by name.
            accelerator: ``silicon`` (Core ML: fp16 on the Neural Engine, fp32 on the GPU) or ``cuda``.
            precision: ``fp16`` or ``fp32``; None: the deployment's.

        Raises:
            ConflictError: ``code == "model_preparing"`` while its program is being built (a minute or two the
                first time; ask again after ``retry_after`` seconds), ``"model_unavailable"`` when it cannot be.
            ValueError: an accelerator or precision Pictograph local does not know (before any request).
        """
        body = local_body(accelerator, precision)
        response = self._transport.request(
            "POST", local_path(_API_PATH, deployment), json=body, headers=local_headers(accelerator)
        )
        return self._parse(LocalBundle, response["bundle"])

    def edge_stream(
        self, deployment: str, *, outputs: RunOutputs | None = None
    ) -> EdgeStreamSession:
        """Open a stream of an EDGE deployment, to run it yourself in the edge engine: its ``spec`` (a cloud
        stream's own session spec, its one source this stream's), its model's ONNX graph (a URL good for 60 minutes,
        and the key to cache its bytes by) and the config its engine reads it by, its ``outputs`` as resolved, its own
        ``token`` (good until ``expires_at``), where its events and its end go (``events_url``) and its log. The app's
        Run view streams it from exactly this; its image test runs on :meth:`edge_session`.

        Args:
            deployment: The deployment, by name or id - an edge one (a cloud deployment streams through its
                endpoint: :meth:`connect` then ``open_stream``).
            outputs: What the stream writes beside its log, its frames and the model's predictions into a dataset
                folder: ``passive_capture`` every ``every_s`` seconds, ``active_capture`` every ``every_s`` seconds
                while any of its ``classes`` is in view (absent: any class), each on its own. A deployment has no
                events to capture or send. None: its log alone. Writing takes a member or above; with none, any role
                may open one.

        Raises:
            ConflictError: a cloud deployment, or one that is not active.
            ValueError: an output a deployment cannot write (before any request).
        """
        sent = deployment_outputs_body(outputs)
        deployment_id = _resolve.deployment_id(self._transport, deployment)
        response = self._transport.request(
            "POST",
            f"{_API_PATH}{deployment_id}/edge-sessions",
            json={"outputs": sent} if sent else {},
        )
        return self._parse(EdgeStreamSession, response["session"])

    def wait_until_active(
        self,
        deployment: str | Deployment,
        *,
        timeout: float = _DEFAULT_WAIT_TIMEOUT,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        sleep: Callable[[float], None] | None = None,
    ) -> Deployment:
        """Poll a deployment until it is ``active``: its server is up and its endpoint answers.

        A deployment is ``provisioning`` after :meth:`create` and :meth:`resume`, and turns
        ``active`` in about a minute when its model's TensorRT engine is already built for its GPU
        and precision; a model's first deployment there builds the engine first, a few minutes
        (``engine_build`` reports the build, with an estimate when there is history). An edge
        deployment waits only on its FP16 graph's build, when its model has none yet.

        Args:
            deployment: Deployment name (an id works too), or the :class:`Deployment` that
                :meth:`create` or :meth:`resume` returned.
            timeout: Seconds to wait before raising ``PollTimeoutError``.
            poll_interval: Seconds between status checks.
            sleep: Override the sleep function (testing hook).

        Returns:
            The :class:`Deployment`, ``active``.

        Raises:
            ApiError: the deployment failed (``code="job_failed"``; its ``error_message`` is in
                the message), or it was paused or terminated while waiting
                (``code="job_cancelled"``). The deployment is the error's ``response``.
            PollTimeoutError: ``timeout`` elapsed first. The deployment keeps provisioning.
        """
        check_wait_args(poll_interval, timeout)
        deployment_id = (
            deployment.id
            if isinstance(deployment, Deployment)
            else _resolve.deployment_id(self._transport, deployment)
        )
        sleep_fn = sleep if sleep is not None else time.sleep
        deadline = time.monotonic() + timeout
        while True:
            response = self._transport.request("GET", f"{_API_PATH}{deployment_id}")
            current = self._parse(Deployment, response["deployment"])
            if current.status == "active":
                return current
            ended = not_coming_up(current)
            if ended is not None:
                raise ended
            if time.monotonic() >= deadline:
                raise still_provisioning(current, timeout)
            sleep_fn(poll_interval)

    def pause(self, deployment: str) -> Deployment:
        """Pause a deployment: its compute stops, and its billing with it."""
        deployment_id = _resolve.deployment_id(self._transport, deployment)
        response = self._transport.request("POST", f"{_API_PATH}{deployment_id}/pause")
        return self._parse(Deployment, response["deployment"])

    def resume(self, deployment: str) -> Deployment:
        """Resume a paused deployment.

        The deployment provisions again, on its model's current version: ``provisioning``
        until its server is up, then ``active`` - wait with :meth:`wait_until_active`.
        """
        deployment_id = _resolve.deployment_id(self._transport, deployment)
        response = self._transport.request("POST", f"{_API_PATH}{deployment_id}/resume")
        return self._parse(Deployment, response["deployment"])

    def update(
        self,
        deployment: str,
        *,
        min_containers: int | None = None,
        max_containers: int | None = None,
        scaledown_window: int | None = None,
        name: str | None = None,
        readme: str | None = None,
        rate_limit_rpm: int | None = None,
    ) -> Deployment:
        """Change a deployment after it was created: its name, its
        README, its autoscaling, its request ceiling.

        Only what you pass changes. An ``active`` deployment takes a scaling change at once,
        with no redeploy and no restart; a ``provisioning`` one takes it when it is up, a
        ``paused`` one when it is resumed. A rename keeps its endpoint and its token; a ceiling
        reaches its endpoint within half a minute. The region, GPU and precision cannot change
        this way: deploy again.

        Args:
            deployment: Deployment name (an id works too).
            min_containers: Containers kept running, and billed, whether or not requests come
                (at most 5). ``0`` lets the deployment scale to zero after
                ``scaledown_window`` idle seconds: nothing is billed while it sleeps, and the
                next request wakes it.
            max_containers: How many containers it scales up to under load (at most 10, and
                never fewer than ``min_containers``).
            scaledown_window: Idle seconds before a container scales down (2 to 3600); after a
                stream, 30 at most.
            name: The new name (unique among the organization's live deployments; at most 100
                characters, no ``/``).
            readme: The README, Markdown (at most 20000 characters); ``""`` clears it.
            rate_limit_rpm: Requests a minute past which its endpoint answers 429
                (``RateLimitError``); ``0`` removes the ceiling (none is the default).

        Returns:
            The :class:`Deployment`, as it is now.

        Raises:
            ValueError: nothing was given to change; no request is sent.
            ValidationError: a value out of its bounds, or a ``max_containers`` below the
                ``min_containers`` (the one you pass, or the deployment's own).
            PaymentRequiredError: ``min_containers`` was raised (more containers kept running,
                billed continuously) and the organization has no spendable compute credit.
            ConflictError: another live deployment of the organization has that ``name``; the
                deployment is ``failed`` or ``terminated``, so its scaling cannot change; or it
                changed while this was saved (try again).
            ServerError: the live deployment's server refused the change, so nothing was
                changed (the SDK retries that ``502`` first).
        """
        body = update_changes(
            min_containers, max_containers, scaledown_window, name, readme, rate_limit_rpm
        )
        deployment_id = _resolve.deployment_id(self._transport, deployment)
        response = self._transport.request("PATCH", f"{_API_PATH}{deployment_id}", json=body)
        return self._parse(Deployment, response["deployment"])

    def delete(self, deployment: str) -> None:
        """Delete a deployment and stop its endpoint."""
        deployment_id = _resolve.deployment_id(self._transport, deployment)
        self._transport.request("DELETE", f"{_API_PATH}{deployment_id}")

    def bulk_pause(self, deployments: Sequence[str]) -> BulkActionResult:
        """Pause many deployments in one org-scoped server-side call.

        One request the backend resolves per item (each deployment's server stopped,
        exactly like :meth:`pause`), instead of fanning out N :meth:`pause` calls.
        Idempotent: duplicate ids are collapsed, and any id that doesn't resolve
        in your org or isn't in a pausable state is reported in
        :attr:`~pictograph.models.common.BulkActionResult.not_found` rather than
        raising. Requires the same role as :meth:`pause` (member+).
        """
        response = self._transport.request(
            "POST",
            f"{_API_PATH}bulk-pause",
            json={"deployments": _resolve.deployment_ids(self._transport, deployments)},
        )
        return self._parse(BulkActionResult, response)

    def bulk_resume(self, deployments: Sequence[str]) -> BulkActionResult:
        """Resume many paused deployments in one org-scoped server-side call.

        Provisions each deployment again, exactly like :meth:`resume` (each is
        ``provisioning`` until its server is up). An id that can't resume - not paused,
        no compute credit, its engine unavailable - is reported in ``not_found``
        instead of aborting the batch. Requires the same role as :meth:`resume`
        (member+). Deployments run on every plan, Free included.
        """
        response = self._transport.request(
            "POST",
            f"{_API_PATH}bulk-resume",
            json={"deployments": _resolve.deployment_ids(self._transport, deployments)},
        )
        return self._parse(BulkActionResult, response)

    def bulk_delete(self, deployments: Sequence[str]) -> BulkDeleteResult:
        """Delete (terminate) many deployments in one org-scoped server-side call.

        Stops each deployment's server (its last minutes are billed as they are
        metered), drops its mirrored workflows key and marks it terminated - exactly
        like :meth:`delete`, per item. Idempotent: an already-terminated or missing id
        is reported in ``not_found``. Requires the same role as :meth:`delete`.
        """
        response = self._transport.request(
            "POST",
            f"{_API_PATH}bulk-delete",
            json={"deployments": _resolve.deployment_ids(self._transport, deployments)},
        )
        return self._parse(BulkDeleteResult, response)

    @overload
    @staticmethod
    def connect(
        deployment: Deployment,
        *,
        api_key: str,
        task: Literal["object_detection"],
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> DeploymentClient[DetectionResult]: ...

    @overload
    @staticmethod
    def connect(
        deployment: Deployment,
        *,
        api_key: str,
        task: Literal["instance_segmentation"],
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> DeploymentClient[InstanceSegmentationResult]: ...

    @overload
    @staticmethod
    def connect(
        deployment: Deployment,
        *,
        api_key: str,
        task: Literal["semantic_segmentation"],
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> DeploymentClient[SemanticSegmentationResult]: ...

    @overload
    @staticmethod
    def connect(
        deployment: Deployment,
        *,
        api_key: str,
        task: Literal["keypoint_detection"],
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> DeploymentClient[KeypointResult]: ...

    @overload
    @staticmethod
    def connect(
        deployment: Deployment,
        *,
        api_key: str,
        task: Literal["classification"],
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> DeploymentClient[ClassificationResult]: ...

    @overload
    @staticmethod
    def connect(
        deployment: Deployment,
        *,
        api_key: str,
        task: Literal["anomaly_detection"],
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> DeploymentClient[AnomalyResult]: ...

    @overload
    @staticmethod
    def connect(
        deployment: Deployment,
        *,
        api_key: str,
        task: Literal["text_recognition"],
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> DeploymentClient[TextRecognitionResult]: ...

    @overload
    @staticmethod
    def connect(
        deployment: Deployment,
        *,
        api_key: str,
        task: None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> DeploymentClient[AnyResult]: ...

    @staticmethod
    def connect(
        deployment: Deployment,
        *,
        api_key: str,
        task: TaskName | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> DeploymentClient[Any]:
        """Build a direct :class:`DeploymentClient` for an active deployment.

        Pass ``task=`` (the deployed model's ``model_type``) to narrow what
        :meth:`DeploymentClient.infer` returns to that task's result class, exactly as
        ``task=`` does on :func:`pictograph.get_model`. Without ``task`` the client is
        un-narrowed and ``infer`` returns
        :data:`~pictograph.inference.results.AnyResult`; either way the runtime object
        is the correct result class for whatever the endpoint serves.

        A deployment has its ``endpoint_url`` from the moment it is created, but the
        endpoint answers only once the deployment is ``active`` (a ``409`` before that):
        wait with :meth:`wait_until_active` first. ``timeout`` is per request; the
        default outlasts the wait of the first request to a scaled-to-zero deployment while its container starts.
        """
        if deployment.environment == "edge":
            raise ValueError(EDGE_NO_ENDPOINT)
        if not deployment.endpoint_url:
            raise ValueError(
                "Deployment has no endpoint_url to connect to; fetch the deployment "
                "again with client.deployments.get(...)."
            )
        return DeploymentClient(
            deployment.endpoint_url,
            api_key,
            task=cast("Any", task),
            timeout=timeout,
        )
