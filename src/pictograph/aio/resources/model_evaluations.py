"""Async model-evaluation resource - the async mirror of
:mod:`pictograph.resources.model_evaluations`."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any, Literal, cast

from pictograph._http.pagination import AsyncOffsetPager
from pictograph.exceptions import ApiError, PollTimeoutError, job_end_code
from pictograph.models.evaluation import EvaluationComputeOptions, ModelEvaluation
from pictograph.resources._base import AsyncResource

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

_API_PATH = "/api/v1/developer/model-evaluations"
_DEFAULT_POLL_INTERVAL = 3.0
_DEFAULT_TIMEOUT = 1800.0


class AsyncModelEvaluations(AsyncResource):
    """Create, poll, list, and cancel server-side model evaluations (async)."""

    async def create(
        self,
        model: str,
        *,
        dataset: str,
        export: str,
        iou_threshold: float = 0.5,
        confidence_threshold: float = 0.5,
        precision: Literal["fp32", "fp16"] | None = None,
        gpu: Literal["t4", "l4"] | None = None,
        normal_tags: Sequence[str] | None = None,
        anomalous_tags: Sequence[str] | None = None,
        mask_classes: Sequence[str] | None = None,
    ) -> ModelEvaluation:
        """Start evaluating a model against one of a dataset's exports.

        The export's recorded image set + class filter define exactly which
        images and ground-truth annotations are scored - aligning
        evaluation with training, which also runs off exports."""
        body: dict[str, Any] = {
            "model": model,
            "dataset": dataset,
            "export": export,
            "iou_threshold": iou_threshold,
            "confidence_threshold": confidence_threshold,
        }
        # Sent only when chosen: the server's defaults (fp32 on a T4) otherwise.
        if precision is not None:
            body["precision"] = precision
        if gpu is not None:
            body["gpu"] = gpu
        # An anomaly model's assignment, sent only when given (the server's defaults otherwise; refused for any
        # other model type).
        if normal_tags is not None:
            body["normal_tags"] = list(normal_tags)
        if anomalous_tags is not None:
            body["anomalous_tags"] = list(anomalous_tags)
        if mask_classes is not None:
            body["mask_classes"] = list(mask_classes)
        response = await self._transport.request("POST", _API_PATH, json=body)
        return self._parse(ModelEvaluation, response["evaluation"])

    async def compute_options(self) -> EvaluationComputeOptions:
        """What an evaluation may run on: each GPU (``t4``, ``l4``) with its memory (``vram_gb``) and an hour of it at
        the Compute rate an evaluation is billed at, each precision of the model's TensorRT engine (``fp32``,
        ``fp16``), and the default (fp32 on a T4)."""
        response = await self._transport.request("GET", f"{_API_PATH}/compute-options")
        return self._parse(EvaluationComputeOptions, response)

    async def get(self, evaluation: str) -> ModelEvaluation:
        """Fetch one evaluation by id."""
        response = await self._transport.request("GET", f"{_API_PATH}/{evaluation}")
        return self._parse(ModelEvaluation, response["evaluation"])

    async def list(
        self,
        *,
        model: str | None = None,
        dataset: str | None = None,
        limit: int = 50,
    ) -> list[ModelEvaluation]:
        """List the org's evaluations (newest first), optionally by model / dataset.

        Each carries its metrics. Its ``worst_images`` and ``best_images`` are ``None`` in a
        list (they hold every shape drawn on them): :meth:`get` reads them.
        """
        params = _params(
            model=model,
            dataset=dataset,
            limit=limit,
        )
        response = await self._transport.request("GET", _API_PATH, params=params)
        return self._parse_list(ModelEvaluation, response.get("evaluations", []))

    def iter(
        self,
        *,
        model: str | None = None,
        dataset: str | None = None,
        page_size: int = 50,
    ) -> AsyncOffsetPager[ModelEvaluation]:
        """Auto-paging async iterator over the org's evaluations, each as :meth:`list` gives it."""

        async def fetch(offset: int, limit: int) -> Mapping[str, Any]:
            params = _params(model=model, dataset=dataset, limit=limit, offset=offset)
            return cast(
                "Mapping[str, Any]",
                await self._transport.request("GET", _API_PATH, params=params),
            )

        return AsyncOffsetPager(
            fetch,
            items_key="evaluations",
            page_size=page_size,
            parse_item=lambda raw: self._parse(ModelEvaluation, raw),
        )

    async def cancel(self, evaluation: str) -> ModelEvaluation:
        """Cancel a running / pending evaluation."""
        response = await self._transport.request("POST", f"{_API_PATH}/{evaluation}/cancel")
        return self._parse(ModelEvaluation, response["evaluation"])

    async def report(self, evaluation: str) -> dict[str, Any]:
        """Download a completed evaluation's full metrics as a self-contained report.

        The async mirror of :meth:`pictograph.resources.model_evaluations.ModelEvaluations.report`:
        returns the same canonical JSON-serializable dict (schema-versioned model /
        dataset / metrics / best+worst images / warnings). The evaluation must be
        ``completed`` or a :class:`~pictograph.exceptions.ConflictError` is raised.
        """
        response = await self._transport.request("GET", f"{_API_PATH}/{evaluation}/export")
        return cast("dict[str, Any]", response["report"])

    async def wait_for_completion(
        self,
        evaluation: str,
        *,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        timeout: float = _DEFAULT_TIMEOUT,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> ModelEvaluation:
        """Poll an evaluation until it reaches a terminal status.

        Raises:
            ApiError: the evaluation ``failed`` or was ``cancelled``.
            PollTimeoutError: ``timeout`` elapsed before completion.
        """
        if poll_interval <= 0:
            raise ValueError(f"poll_interval must be > 0, got {poll_interval}")
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout}")
        sleep_fn = sleep if sleep is not None else asyncio.sleep
        deadline = time.monotonic() + timeout
        while True:
            ev = await self.get(evaluation)
            if ev.status == "completed":
                return ev
            if ev.status in ("failed", "cancelled"):
                raise ApiError(
                    f"Model evaluation '{ev.id}' ended with status '{ev.status}': "
                    f"{ev.error_message or 'no error message provided'}",
                    response=ev.model_dump(mode="json"),
                    code=job_end_code(ev.status),
                )
            if time.monotonic() >= deadline:
                raise PollTimeoutError(
                    f"Model evaluation '{ev.id}' did not complete within {timeout:.0f}s "
                    f"(last status: {ev.status}). Fetch later via "
                    f"client.model_evaluations.get(...)."
                )
            await sleep_fn(poll_interval)

    async def evaluate(
        self,
        model: str,
        *,
        dataset: str,
        export: str,
        iou_threshold: float = 0.5,
        confidence_threshold: float = 0.5,
        precision: Literal["fp32", "fp16"] | None = None,
        gpu: Literal["t4", "l4"] | None = None,
        normal_tags: Sequence[str] | None = None,
        anomalous_tags: Sequence[str] | None = None,
        mask_classes: Sequence[str] | None = None,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        timeout: float = _DEFAULT_TIMEOUT,
    ) -> ModelEvaluation:
        """Create an evaluation and await its completion (the one-call path)."""
        created = await self.create(
            model,
            dataset=dataset,
            export=export,
            iou_threshold=iou_threshold,
            confidence_threshold=confidence_threshold,
            precision=precision,
            gpu=gpu,
            normal_tags=normal_tags,
            anomalous_tags=anomalous_tags,
            mask_classes=mask_classes,
        )
        return await self.wait_for_completion(
            created.id, poll_interval=poll_interval, timeout=timeout
        )


def _params(**kw: Any) -> dict[str, Any]:
    """Drop None-valued query params."""
    return {k: v for k, v in kw.items() if v is not None}
