"""Async Deployments resource - manage org-level model inference deployments.

Async twin of :class:`pictograph.resources.deployments.Deployments`; see that module for
how a deployment provisions (``provisioning``, then ``active``). :meth:`connect`
still returns the standalone (sync) :class:`DeploymentClient` - calling a deployed
model's ``/predict`` endpoint is a separate transport with its own ergonomics.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any, Literal, cast, overload

from pictograph._http.pagination import AsyncOffsetPager
from pictograph.aio.resources import _resolve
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
from pictograph.resources._base import AsyncResource
from pictograph.resources._deployment_client import DEFAULT_TIMEOUT_S, DeploymentClient
from pictograph.resources._live_log import (
    CONNECTION_HEADER,
    LIVE_READ_TIMEOUT_S,
    aiter_live,
    aiter_records,
    log_params,
    log_path,
    summary_params,
    summary_path,
)
from pictograph.resources._local import local_body, local_headers, local_path
from pictograph.resources._outputs import RunOutputs, deployment_outputs_body
from pictograph.resources.deployments import (
    _DEFAULT_POLL_INTERVAL,
    _DEFAULT_WAIT_TIMEOUT,
    EDGE_NO_ENDPOINT,
    create_body,
    not_coming_up,
    still_provisioning,
    update_changes,
)
from pictograph.resources.jobs import check_wait_args

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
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


class AsyncDeployments(AsyncResource):
    """Operations on model deployments in your organization (async)."""

    async def list(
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
            model: Only deployments of this model, by name.
            name: Exact deployment name.
            status: Only deployments in this state.
            limit: Page size.
            offset: Pagination offset.
        """
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if model is not None:
            params["model"] = await _resolve.model_id(self._transport, model)
        if name is not None:
            params["name"] = name
        if status is not None:
            params["status"] = status
        response = await self._transport.request("GET", _API_PATH, params=params)
        return self._parse_list(Deployment, response.get("deployments", []))

    def iter(
        self,
        *,
        model: str | None = None,
        name: str | None = None,
        status: DeploymentStatus | None = None,
        page_size: int = 50,
        max_total: int | None = None,
    ) -> AsyncOffsetPager[Deployment]:
        """Auto-paging async iterator across every deployment in your organization.

        Filters mirror :meth:`list`. ``model`` is resolved on the first page, for
        the same reason :meth:`AsyncImages.iter` resolves there.
        """
        base: dict[str, Any] = {}
        if name is not None:
            base["name"] = name
        if status is not None:
            base["status"] = status
        resolved_model: str | None = None

        async def fetch(offset: int, limit: int) -> Mapping[str, Any]:
            nonlocal resolved_model
            if model is not None and resolved_model is None:
                resolved_model = await _resolve.model_id(self._transport, model)
            if resolved_model is not None:
                base["model"] = resolved_model
            params = {**base, "offset": offset, "limit": limit}
            return cast(
                "Mapping[str, Any]",
                await self._transport.request("GET", _API_PATH, params=params),
            )

        return AsyncOffsetPager(
            fetch,
            items_key="deployments",
            page_size=page_size,
            max_total=max_total,
            parse_item=lambda raw: self._parse(Deployment, raw),
        )

    async def get(self, deployment: str) -> Deployment:
        """Fetch one deployment, by name."""
        deployment_id = await _resolve.deployment_id(self._transport, deployment)
        response = await self._transport.request("GET", f"{_API_PATH}{deployment_id}")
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
    ) -> AsyncIterator[LogRecord]:
        """The deployment's Live log, as an async iterator: ``async for record in client.deployments.logs(...,
        live=True)`` on an :class:`~pictograph.aio.AsyncClient` - its records as they arrive, or its history. See
        :meth:`pictograph.resources.deployments.Deployments.logs` - the same arguments, checked when called."""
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
            return aiter_live(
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
        return aiter_records(
            lambda query: self._transport.request("GET", path, params=query), params
        )

    async def logs_summary(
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
        """The deployment's Live log counted per bucket of time, awaited. See
        :meth:`pictograph.resources.deployments.Deployments.logs_summary` - the same arguments, checked when called."""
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
        response = await self._transport.request(
            "GET", summary_path(_API_PATH, deployment), params=params
        )
        return self._parse(LogSummary, response)

    async def compute_options(self, *, region: str = "auto") -> DeploymentComputeOptions:
        """What a deployment may run with: ``regions`` (``region`` is the one these prices are
        for), ``options``, the GPU tiers (T4, L4, A100) with their container and price there,
        and ``precisions``, each precision its engine is built at (the default first).
        ``region``: a region's id, or ``"auto"`` - the one nearest where this call is made."""
        response = await self._transport.request(
            "GET", f"{_API_PATH}compute-options", params={"region": region}
        )
        return self._parse(DeploymentComputeOptions, response)

    async def quote(
        self,
        *,
        gpu_type: DeploymentGpuType = "t4",
        min_containers: int = 0,
        max_containers: int = 1,
        region: str = "auto",
    ) -> DeploymentQuote:
        """What a deployment costs while it is up (µUSD), BEFORE creating it.

        The arguments are :meth:`create`'s. ``min_containers=0`` quotes scale-to-zero;
        ``>=1`` quotes a warm deployment; ``max_cost_per_hour_micro_usd`` is every
        container up to ``max_containers`` running. ``region``: where the deployment
        would run (a region's id, or ``"auto"``); a region's price is its own.
        """
        params: dict[str, Any] = {
            "gpu_type": gpu_type,
            "min_containers": min_containers,
            "max_containers": max_containers,
            "region": region,
        }
        response = await self._transport.request("GET", f"{_API_PATH}quote", params=params)
        return self._parse(DeploymentQuote, response["quote"])

    async def create(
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
        """Deploy a trained model to a live inference endpoint, on a GPU.

        The call answers at once with the deployment ``provisioning``, and the deployment
        turns ``active`` when its server is up: about a minute when the model's TensorRT
        engine is already built for ``gpu_type`` at ``precision``, a few minutes for a
        model's first deployment there (``deployment.engine_build`` reports the build). Wait
        with :meth:`wait_until_active`.

        ``region`` is where it runs - ``"us-east"`` or ``"us-west"``, or ``"auto"``: the region
        nearest where this call is made - set here and never changed. ``rate_limit_rpm`` is its
        request ceiling (requests a minute; none unless given).

        Returns the deployment plus its plaintext bearer token - store it securely; the API
        never returns it again (a member can reveal it from the deployment's Analytics in the
        app).

        ``precision`` not given is ``"fp16"``, in the cloud and on the edge: faster, and accuracy-equivalent to
        ``"fp32"``, which serves the model as trained.

        ``environment="edge"``: the deployment runs in the browser of whoever opens it, on that
        device's own GPU - nothing held or billed, its ``precision`` alone (a cloud setting given
        for it raises ``ValueError``), no token (:meth:`edge_session` is what a page runs it with).
        ``active`` at once when its model has its graph at that precision; else ``provisioning``
        while its FP16 graph is built (never billed) - wait with :meth:`wait_until_active`.
        """
        body = create_body(
            await _resolve.model_id(self._transport, model),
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
        response = await self._transport.request("POST", _API_PATH, json=body)
        return self._parse(CreatedDeployment, response)

    async def edge_session(self, deployment: str) -> EdgeSession:
        """What a browser runs an edge deployment with (see the sync twin): its graph, its config,
        its inference defaults, its look and its log."""
        deployment_id = await _resolve.deployment_id(self._transport, deployment)
        response = await self._transport.request("POST", f"{_API_PATH}{deployment_id}/edge-session")
        return self._parse(EdgeSession, response["session"])

    async def local_bundle(
        self,
        deployment: str,
        *,
        accelerator: LocalAccelerator = "silicon",
        precision: LocalPrecision | None = None,
    ) -> LocalBundle:
        """What Pictograph local runs the deployment with (async twin of
        :meth:`pictograph.resources.deployments.Deployments.local_bundle`)."""
        body = local_body(accelerator, precision)
        response = await self._transport.request(
            "POST", local_path(_API_PATH, deployment), json=body, headers=local_headers(accelerator)
        )
        return self._parse(LocalBundle, response["bundle"])

    async def edge_stream(
        self, deployment: str, *, outputs: RunOutputs | None = None
    ) -> EdgeStreamSession:
        """Open a stream of an EDGE deployment, to run it yourself (async twin of
        :meth:`pictograph.resources.deployments.Deployments.edge_stream`)."""
        sent = deployment_outputs_body(outputs)
        deployment_id = await _resolve.deployment_id(self._transport, deployment)
        response = await self._transport.request(
            "POST",
            f"{_API_PATH}{deployment_id}/edge-sessions",
            json={"outputs": sent} if sent else {},
        )
        return self._parse(EdgeStreamSession, response["session"])

    async def wait_until_active(
        self,
        deployment: str | Deployment,
        *,
        timeout: float = _DEFAULT_WAIT_TIMEOUT,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> Deployment:
        """Poll a deployment until it is ``active`` (async).

        Mirrors :meth:`pictograph.resources.deployments.Deployments.wait_until_active`.

        Raises:
            ApiError: the deployment failed (``code="job_failed"``), or it was paused or
                terminated while waiting (``code="job_cancelled"``).
            PollTimeoutError: ``timeout`` elapsed first. The deployment keeps provisioning.
        """
        check_wait_args(poll_interval, timeout)
        deployment_id = (
            deployment.id
            if isinstance(deployment, Deployment)
            else await _resolve.deployment_id(self._transport, deployment)
        )
        sleep_fn = sleep if sleep is not None else asyncio.sleep
        deadline = time.monotonic() + timeout
        while True:
            response = await self._transport.request("GET", f"{_API_PATH}{deployment_id}")
            current = self._parse(Deployment, response["deployment"])
            if current.status == "active":
                return current
            ended = not_coming_up(current)
            if ended is not None:
                raise ended
            if time.monotonic() >= deadline:
                raise still_provisioning(current, timeout)
            await sleep_fn(poll_interval)

    async def pause(self, deployment: str) -> Deployment:
        """Pause a deployment: its compute stops, and its billing with it."""
        deployment_id = await _resolve.deployment_id(self._transport, deployment)
        response = await self._transport.request("POST", f"{_API_PATH}{deployment_id}/pause")
        return self._parse(Deployment, response["deployment"])

    async def resume(self, deployment: str) -> Deployment:
        """Resume a paused deployment: it provisions again (``provisioning``, then
        ``active`` - wait with :meth:`wait_until_active`)."""
        deployment_id = await _resolve.deployment_id(self._transport, deployment)
        response = await self._transport.request("POST", f"{_API_PATH}{deployment_id}/resume")
        return self._parse(Deployment, response["deployment"])

    async def update(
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
        """Change a deployment after it was created: its name, its README, its autoscaling, its
        request ceiling (only what you pass changes; a ``rate_limit_rpm`` of ``0`` removes it).

        An ``active`` deployment takes a scaling change at once, with no redeploy; a
        ``provisioning`` one when it is up, a ``paused`` one when it is resumed. Mirrors
        :meth:`pictograph.resources.deployments.Deployments.update`, which raises the same
        ``ValueError`` (before any request) when nothing is given.
        """
        body = update_changes(
            min_containers, max_containers, scaledown_window, name, readme, rate_limit_rpm
        )
        deployment_id = await _resolve.deployment_id(self._transport, deployment)
        response = await self._transport.request("PATCH", f"{_API_PATH}{deployment_id}", json=body)
        return self._parse(Deployment, response["deployment"])

    async def delete(self, deployment: str) -> None:
        """Delete a deployment and stop its endpoint."""
        deployment_id = await _resolve.deployment_id(self._transport, deployment)
        await self._transport.request("DELETE", f"{_API_PATH}{deployment_id}")

    async def bulk_pause(self, deployments: Sequence[str]) -> BulkActionResult:
        """Pause many deployments, by name, in one org-scoped server-side call.

        Idempotent: a name no deployment has, or one that cannot be paused, lands in
        ``not_found``.
        """
        response = await self._transport.request(
            "POST",
            f"{_API_PATH}bulk-pause",
            json={"deployments": list(deployments)},
        )
        return self._parse(BulkActionResult, response)

    async def bulk_resume(self, deployments: Sequence[str]) -> BulkActionResult:
        """Resume many paused deployments, by name, in one org-scoped server-side call.

        Provisions each again, like :meth:`resume`. One that can't resume lands in
        ``not_found`` instead of aborting the batch. Deployments run on every plan, Free
        included.
        """
        response = await self._transport.request(
            "POST",
            f"{_API_PATH}bulk-resume",
            json={"deployments": list(deployments)},
        )
        return self._parse(BulkActionResult, response)

    async def bulk_delete(self, deployments: Sequence[str]) -> BulkDeleteResult:
        """Delete (terminate) many deployments, by name, in one org-scoped server-side call.

        Idempotent: a name no deployment has (any more) lands in ``not_found``.
        """
        response = await self._transport.request(
            "POST",
            f"{_API_PATH}bulk-delete",
            json={"deployments": list(deployments)},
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
        """Build a direct (sync) :class:`DeploymentClient` for an active deployment.

        Pass ``task=`` (the deployed model's ``model_type``) to narrow what
        :meth:`DeploymentClient.infer` returns to that task's result class, exactly as
        ``task=`` does on :func:`pictograph.get_model`. Without ``task`` the client is
        un-narrowed and ``infer`` returns
        :data:`~pictograph.inference.results.AnyResult`; either way the runtime object
        is the correct result class for whatever the endpoint serves.

        The endpoint answers only once the deployment is ``active`` (a ``409`` before
        that): wait with :meth:`wait_until_active` first.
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
