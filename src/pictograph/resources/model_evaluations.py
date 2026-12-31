"""Model-evaluation resource - run + read server-side model diagnostics.

Evaluate a trained model against one of a dataset's exports and read per-class +
overall precision / recall / F1, mAP and a confusion matrix, all computed
server-side without ever mutating your ground truth::

    ev = client.model_evaluations.evaluate(
        "Swift Falcon", dataset="road-signs", export="v1", precision="fp16", gpu="l4"
    )
    print(ev.overall_metrics.f1)
    for c in ev.per_class_metrics or []:
        print(c.class_name, c.precision, c.recall)

This is the server-side companion to the offline :mod:`pictograph.metrics`: the
metric math is identical, but the server runs the inference for you - the model's
TensorRT engine at the precision and on the GPU you choose (the engine a deployment
of it serves), over the export as it was built - billed by the seconds it holds the
GPU. A model's first evaluation on a GPU at a precision builds that engine first
(``engine_build`` shows it; the build is not billed).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Literal, cast

from pictograph._http.pagination import OffsetPager
from pictograph.exceptions import ApiError, PollTimeoutError, job_end_code
from pictograph.models.evaluation import EvaluationComputeOptions, ModelEvaluation
from pictograph.resources._base import Resource

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

_API_PATH = "/api/v1/developer/model-evaluations"
_DEFAULT_POLL_INTERVAL = 3.0
_DEFAULT_TIMEOUT = 1800.0


class ModelEvaluations(Resource):
    """Create, poll, list, and cancel server-side model evaluations."""

    def create(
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
        evaluation with training, which also runs off exports.

        Args:
            model: The model to evaluate: its name (a UUID also works).
            dataset: The dataset the export belongs to.
            export: Completed export whose images + class filter are
                the eval set. An export name is unique within its dataset,
                not globally, so the pair is what identifies it.
            iou_threshold: Min IoU for a prediction to match a ground-truth box.
            confidence_threshold: Min detection confidence to keep a prediction.
            precision: The precision of the model's TensorRT engine it runs on
                (``"fp16"`` / ``"fp32"``; the server's default: fp16).
            gpu: The GPU it runs on (``"t4"`` / ``"l4"``; the server's default: t4).
                :meth:`compute_options` lists both with their prices.
            normal_tags: An anomaly model only: the export's image tags that mark a
                NORMAL image (default: the tag the model trained on, when the export has it).
            anomalous_tags: An anomaly model only: the export's image tags that mark an
                ANOMALOUS image (default: ``"anomalous"``, when the export has it).
            mask_classes: An anomaly model only: classes whose polygons and boxes outline
                the anomalies - the maps are then scored against them pixel by pixel
                (default: the model's anomaly label, else ``"defect"``, when the export has
                it as a class; ``[]`` scores no pixels). The result's
                :attr:`~pictograph.models.evaluation.ModelEvaluation.anomaly_metrics`.

        Returns:
            The created :class:`ModelEvaluation`: ``running``, or ``pending`` while the
            model's engine for that GPU and precision is built (``engine_build``). Poll
            the evaluation with :meth:`wait_for_completion`, or use :meth:`evaluate` to
            do both.
        """
        body: dict[str, Any] = {
            "model": model,
            "dataset": dataset,
            "export": export,
            "iou_threshold": iou_threshold,
            "confidence_threshold": confidence_threshold,
        }
        # Sent only when chosen: the server's defaults (fp16 on a T4) otherwise.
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
        response = self._transport.request("POST", _API_PATH, json=body)
        return self._parse(ModelEvaluation, response["evaluation"])

    def compute_options(self) -> EvaluationComputeOptions:
        """What an evaluation may run on: each GPU (``t4``, ``l4``) with its memory (``vram_gb``) and an hour of it at
        the Compute rate an evaluation is billed at, each precision of the model's TensorRT engine (``fp16``,
        ``fp32``), and the default (fp16 on a T4)."""
        response = self._transport.request("GET", f"{_API_PATH}/compute-options")
        return self._parse(EvaluationComputeOptions, response)

    def get(self, evaluation: str) -> ModelEvaluation:
        """Fetch one evaluation by id."""
        response = self._transport.request("GET", f"{_API_PATH}/{evaluation}")
        return self._parse(ModelEvaluation, response["evaluation"])

    def list(
        self,
        *,
        model: str | None = None,
        dataset: str | None = None,
        limit: int = 50,
    ) -> list[ModelEvaluation]:
        """List the org's evaluations (newest first), optionally by model / dataset.

        Each carries its metrics; ``worst_images`` and ``best_images`` are ``None`` in a
        list (they hold every shape drawn on them): :meth:`get` reads them.
        """
        params = _params(
            model=model,
            dataset=dataset,
            limit=limit,
        )
        response = self._transport.request("GET", _API_PATH, params=params)
        return self._parse_list(ModelEvaluation, response.get("evaluations", []))

    def iter(
        self,
        *,
        model: str | None = None,
        dataset: str | None = None,
        page_size: int = 50,
    ) -> OffsetPager[ModelEvaluation]:
        """Auto-paging iterator over the org's evaluations, each as :meth:`list` gives it."""

        def fetch(offset: int, limit: int) -> Mapping[str, Any]:
            params = _params(model=model, dataset=dataset, limit=limit, offset=offset)
            return cast(
                "Mapping[str, Any]", self._transport.request("GET", _API_PATH, params=params)
            )

        return OffsetPager(
            fetch,
            items_key="evaluations",
            page_size=page_size,
            parse_item=lambda raw: self._parse(ModelEvaluation, raw),
        )

    def cancel(self, evaluation: str) -> ModelEvaluation:
        """Cancel a running / pending evaluation."""
        response = self._transport.request("POST", f"{_API_PATH}/{evaluation}/cancel")
        return self._parse(ModelEvaluation, response["evaluation"])

    def report(self, evaluation: str) -> dict[str, Any]:
        """Download a completed evaluation's full metrics as a self-contained report.

        Returns a plain JSON-serializable dict - the same canonical shape the in-app
        "Download JSON" button produces - bundling the model / dataset / export labels,
        the overall + per-class + COCO mAP + PR-curve + confusion metrics, the
        best/worst-performing images, and any run warnings, under a ``schema_version``.
        Store the report, diff two runs, or feed a report generator. The evaluation must
        be ``completed`` (a running / failed one raises
        :class:`~pictograph.exceptions.ConflictError`).

        Example::

            report = client.model_evaluations.report(ev.id)
            import json, pathlib

            pathlib.Path("eval.json").write_text(json.dumps(report, indent=2))
        """
        response = self._transport.request("GET", f"{_API_PATH}/{evaluation}/export")
        return cast("dict[str, Any]", response["report"])

    def wait_for_completion(
        self,
        evaluation: str,
        *,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        timeout: float = _DEFAULT_TIMEOUT,
        sleep: Callable[[float], None] | None = None,
    ) -> ModelEvaluation:
        """Poll an evaluation until it reaches a terminal status.

        Returns:
            The :class:`ModelEvaluation` in ``completed`` status (with metrics).

        Raises:
            ApiError: the evaluation ``failed`` or was ``cancelled``.
            PollTimeoutError: ``timeout`` elapsed before completion.
        """
        if poll_interval <= 0:
            raise ValueError(f"poll_interval must be > 0, got {poll_interval}")
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout}")
        sleep_fn = sleep if sleep is not None else time.sleep
        deadline = time.monotonic() + timeout
        while True:
            ev = self.get(evaluation)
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
            sleep_fn(poll_interval)

    def evaluate(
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
        """Create an evaluation and block until it completes (the one-call path)."""
        created = self.create(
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
        return self.wait_for_completion(created.id, poll_interval=poll_interval, timeout=timeout)


def _params(**kw: Any) -> dict[str, Any]:
    """Drop None-valued query params."""
    return {k: v for k, v in kw.items() if v is not None}
