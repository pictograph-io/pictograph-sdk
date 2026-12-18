"""Async Auto-annotate resource - SAM3 point / box / text + batch jobs.

Async twin of :class:`pictograph.resources.auto_annotate.AutoAnnotate`.
Single-image prompts are fast; batch kicks off a background job you poll.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from pictograph.aio.resources import _resolve
from pictograph.exceptions import ApiError, PictographError, PollTimeoutError, job_end_code
from pictograph.models.auto_annotate import (
    BatchClass,
    BatchJob,
    BatchJobStatus,
    BatchQuote,
    ProjectedImages,
    PromptResult,
    SimilarOutputType,
    SimilarQuote,
    SimilarScope,
)
from pictograph.resources._base import AsyncResource
from pictograph.resources.auto_annotate import (
    _LIST_PAGE_SIZE,
    _ZERO_SHOT_MODELS,
    AnnotateMode,
    AnnotateReport,
    AnnotationFailure,
    _as_class,
    _check_text_mode,
    _normalize_classes,
    _plan_dataset_run,
    _similar_body,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from pictograph.models.annotation import Annotation

_API_PATH = "/api/v1/developer/auto-annotate"
_DEFAULT_POLL_INTERVAL = 5.0
_DEFAULT_BATCH_TIMEOUT = 1800.0  # 30 minutes - SAM3 batch hard cap
_TERMINAL_STATUSES: frozenset[BatchJobStatus] = frozenset({"completed", "failed", "cancelled"})


class AsyncAutoAnnotate(AsyncResource):
    """SAM3 prompts (point / box / text) + batch jobs (async)."""

    # ───────────── single-image prompts ─────────────

    async def point(
        self,
        dataset: str,
        image: str,
        *,
        x: int,
        y: int,
        name: str = "object",
        positive_points: Sequence[tuple[int, int]] | None = None,
        negative_points: Sequence[tuple[int, int]] | None = None,
        score_threshold: float = 0.75,
    ) -> PromptResult:
        """SAM3 point prompt → single polygon annotation.

        Args:
            dataset: Project name within your org.
            image: The image's path in the dataset: its filename, preceded by its
                directory when it is not at the root (``"val/x.jpg"``).
            x, y: Anchor point coordinates in absolute pixels.
            name: Class label for the resulting annotation.
            positive_points: Extra positive anchors as ``[(x, y), ...]``.
            negative_points: Negative-prompt anchors (excluded regions).
            score_threshold: Minimum SAM3 score to include (0-1).

        Raises:
            NotFoundError: Dataset or image missing.
            PaymentRequiredError: Insufficient credits (3-credit minimum).
        """
        body: dict[str, Any] = {
            "dataset": dataset,
            "image": image,
            "x": x,
            "y": y,
            "name": name,
            "score_threshold": score_threshold,
        }
        if positive_points is not None:
            body["positive_points"] = [list(p) for p in positive_points]
        if negative_points is not None:
            body["negative_points"] = [list(p) for p in negative_points]
        response = await self._transport.request("POST", f"{_API_PATH}/sam3/point", json=body)
        ann = response.get("annotation")
        normalised = {
            "status": response.get("status", "success"),
            "annotations": [ann] if ann else [],
            "score": response.get("score"),
            "inference_time": response.get("inference_time"),
        }
        return self._parse(PromptResult, normalised)

    async def box(
        self,
        dataset: str,
        image: str,
        *,
        box: dict[str, float],
        name: str,
        confidence_threshold: float = 0.5,
        return_polygon: bool = True,
        negative_boxes: Sequence[dict[str, float]] | None = None,
    ) -> PromptResult:
        """SAM3 box prompt → bbox + optional polygon annotation(s).

        Args:
            dataset: Project name.
            image: The image's path in the dataset: its filename, preceded by its
                directory when it is not at the root (``"val/x.jpg"``).
            box: ``{"x", "y", "w", "h"}`` in absolute pixels.
            name: Class label.
            confidence_threshold: Minimum SAM3 confidence to include.
            return_polygon: When ``True`` (default), also include a polygon.
            negative_boxes: Boxes to exclude from segmentation.
        """
        body: dict[str, Any] = {
            "dataset": dataset,
            "image": image,
            "box": box,
            "name": name,
            "confidence_threshold": confidence_threshold,
            "return_polygon": return_polygon,
        }
        if negative_boxes is not None:
            body["negative_boxes"] = [dict(b) for b in negative_boxes]
        response = await self._transport.request("POST", f"{_API_PATH}/sam3/box", json=body)
        return self._parse(
            PromptResult,
            {
                "status": response.get("status", "success"),
                "annotations": response.get("annotations", []),
                "score": response.get("score"),
                "inference_time": response.get("inference_time"),
            },
        )

    async def text(
        self,
        dataset: str,
        image: str,
        *,
        text_prompt: str,
        output_type: str = "polygon",
        confidence_threshold: float = 0.3,
        max_detections: int = 50,
    ) -> PromptResult:
        """SAM3 text prompt → list of detected annotations (sorted by confidence).

        Args:
            dataset, image: As with :meth:`point` / :meth:`box`.
            text_prompt: Natural language description (e.g. ``"red car"``).
            output_type: ``"polygon"`` (default) or ``"bbox"``.
            confidence_threshold: Minimum confidence (0-1).
            max_detections: Cap on result count (1-100).
        """
        body: dict[str, Any] = {
            "dataset": dataset,
            "image": image,
            "text_prompt": text_prompt,
            "output_type": output_type,
            "confidence_threshold": confidence_threshold,
            "max_detections": max_detections,
        }
        response = await self._transport.request("POST", f"{_API_PATH}/sam3/text", json=body)
        return self._parse(
            PromptResult,
            {
                "status": response.get("status", "success"),
                "annotations": response.get("annotations", []),
                "score": None,
                "inference_time": response.get("inference_time"),
            },
        )

    # ───────────── batch ─────────────

    async def batch(
        self,
        dataset: str,
        images: Sequence[str],
        *,
        classes: Sequence[BatchClass | dict[str, Any]],
        confidence_threshold: float = 0.5,
        model: str | None = None,
        top_k: int | None = None,
        sahi: bool = False,
        sahi_slice_size: int = 640,
        wait: bool = True,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        timeout: float = _DEFAULT_BATCH_TIMEOUT,
    ) -> BatchJob:
        """Spawn an auto-annotate batch job over many images.

        Async twin of :meth:`pictograph.resources.auto_annotate.AutoAnnotate.batch`.
        SAM3 (``model=None``) and Nano Banana 3 (``model="gemini-nano-banana-3"``)
        need at least one class, each with an optional ``prompt``; a trained model
        supports classification with empty classes. A Nano Banana 3 job charges each
        search as it answers, never a deposit.

        Args:
            dataset: Project name.
            images: The images to process (1-5000): each its path in the dataset
                (``"val/x.jpg"``) - exactly that image - or a bare filename, the
                image of that name at the dataset root.
            classes: Class configs - :class:`BatchClass` instances or dicts
                (``name``, ``output_type``, optional ``prompt``).
            confidence_threshold: Minimum confidence to include.
            model: Trained model, by name or id; ``"gemini-nano-banana-3"`` for
                Nano Banana 3; or ``None`` (default) for SAM3.
            top_k: Classifier-only - at most this many classes per image land
                as tags. ``None`` (default): every class at or above
                ``confidence_threshold``, or the best one when none is.
            sahi: SAHI sliced inference (SAM3 only).
            sahi_slice_size: SAHI tile edge in source pixels (256-1024).
            wait: Poll until terminal status (default ``True``).
            poll_interval: Seconds between checks (default 5s).
            timeout: Max seconds to wait (default 1800 = 30 min).

        Raises:
            NotFoundError: Dataset or no matching images.
            PaymentRequiredError: Insufficient credits for the estimate.
            ValidationError: SAM3 or Nano Banana 3 with no classes, a prompt or an
                ``obb`` / ``keypoint`` class with a trained model, SAHI with anything
                but SAM3, etc.
            ApiError: Job ended in ``failed`` (when ``wait=True``).
            PollTimeoutError: Deadline elapsed (when ``wait=True``).
        """
        body: dict[str, Any] = {
            "dataset": dataset,
            "images": list(images),
            "classes": [
                c.model_dump(exclude_none=True) if isinstance(c, BatchClass) else dict(c)
                for c in classes
            ],
            "confidence_threshold": confidence_threshold,
        }
        if top_k is not None:
            # Omitted, a classifier tags every class at or above the threshold (or its best one when none is).
            body["top_k"] = top_k
        if model is not None:
            # "sam3" and "gemini-nano-banana-3" are fixed words, not model names: never resolved.
            body["model"] = (
                model
                if model in _ZERO_SHOT_MODELS
                else await _resolve.model_id(self._transport, model)
            )
        if sahi:
            body["sahi_enabled"] = True
            body["sahi_slice_size"] = sahi_slice_size
        response = await self._transport.request("POST", f"{_API_PATH}/batch", json=body)
        job = self._parse(BatchJob, response)
        if not wait:
            return job
        return await self.wait_for_batch(job.job_id, poll_interval=poll_interval, timeout=timeout)

    async def quote(
        self,
        *,
        dataset: str | None = None,
        images: Sequence[str] = (),
        projected: Sequence[ProjectedImages | dict[str, Any]] = (),
        classes: Sequence[BatchClass | dict[str, Any]] = (),
        model: str | None = None,
        sahi: bool = False,
        sahi_slice_size: int = 640,
    ) -> BatchQuote:
        """Ask what a batch job would cost, WITHOUT running it.

        Async twin of :meth:`pictograph.resources.auto_annotate.AutoAnnotate.quote` -
        see it for the full contract. The quote and the charge come from one function on
        the server, so what you are told here is what :meth:`batch` will deduct.

        ``projected`` prices images that don't exist yet, which is how you price a video's
        frames (``floor(duration * fps)``) before uploading it.
        """
        body: dict[str, Any] = {
            "images": list(images),
            "projected": [
                p.model_dump(exclude_none=True) if isinstance(p, ProjectedImages) else dict(p)
                for p in projected
            ],
            "classes": [
                c.model_dump(exclude_none=True) if isinstance(c, BatchClass) else dict(c)
                for c in classes
            ],
        }
        if dataset is not None:
            body["dataset"] = dataset
        if model is not None:
            # "sam3" and "gemini-nano-banana-3" are fixed words, not model names: never resolved.
            body["model"] = (
                model
                if model in _ZERO_SHOT_MODELS
                else await _resolve.model_id(self._transport, model)
            )
        if sahi:
            body["sahi_enabled"] = True
            body["sahi_slice_size"] = sahi_slice_size
        response = await self._transport.request("POST", f"{_API_PATH}/batch/quote", json=body)
        return self._parse(BatchQuote, response)

    async def get_batch(self, job: str) -> BatchJob:
        """Fetch the current status of a batch job."""
        response = await self._transport.request("GET", f"{_API_PATH}/batch/{job}")
        return self._parse(BatchJob, response)

    async def cancel_batch(self, job: str) -> BatchJob:
        """Cancel a pending or running batch job (does NOT refund pre-charge; a Nano
        Banana 3 job has none, and the searches it has not run are never charged)."""
        response = await self._transport.request("POST", f"{_API_PATH}/batch/{job}/cancel")
        return self._parse(BatchJob, response)

    async def wait_for_batch(
        self,
        job: str,
        *,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        timeout: float = _DEFAULT_BATCH_TIMEOUT,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> BatchJob:
        """Poll a batch current until terminal status or timeout."""
        if poll_interval <= 0:
            raise ValueError(f"poll_interval must be > 0, got {poll_interval}")
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout}")
        sleep_fn = sleep if sleep is not None else asyncio.sleep
        deadline = time.monotonic() + timeout
        while True:
            current = await self.get_batch(job)
            if current.status == "completed":
                return current
            if current.status in ("failed", "cancelled"):
                raise ApiError(
                    f"Batch job {job} ended with status '{current.status}': "
                    f"{current.error_message or 'no error message provided'}",
                    response=current.model_dump(mode="json"),
                    code=job_end_code(current.status),
                )
            if time.monotonic() >= deadline:
                raise PollTimeoutError(
                    f"Batch job {job} did not complete within {timeout:.0f}s "
                    f"(last status: {current.status}). Fetch later via "
                    f"client.auto_annotate.get_batch(...)."
                )
            await sleep_fn(poll_interval)

    # ───────────── "Annotate similar" ─────────────

    async def similar(
        self,
        dataset: str,
        image: str,
        *,
        annotations: Sequence[str] = (),
        reference_class: str | None = None,
        scope: SimilarScope = "directory",
        target_class: str | None = None,
        output_type: SimilarOutputType = "polygon",
        confidence: float | None = None,
        wait: bool = True,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        timeout: float = _DEFAULT_BATCH_TIMEOUT,
    ) -> BatchJob:
        """Label every object like your example polygons (the app's "Annotate similar").

        Async twin of :meth:`pictograph.resources.auto_annotate.AutoAnnotate.similar` -
        same arguments, same checks, same job.
        """
        body = _similar_body(
            dataset,
            image,
            annotation_ids=annotations,
            reference_class=reference_class,
            scope=scope,
            target_class=target_class,
            output_type=output_type,
            confidence=confidence,
        )
        response = await self._transport.request("POST", f"{_API_PATH}/similar", json=body)
        job = self._parse(BatchJob, response)
        if not wait:
            return job
        return await self.wait_for_batch(job.job_id, poll_interval=poll_interval, timeout=timeout)

    async def quote_similar(
        self,
        dataset: str,
        image: str,
        *,
        annotations: Sequence[str] = (),
        reference_class: str | None = None,
        scope: SimilarScope = "directory",
        target_class: str | None = None,
        output_type: SimilarOutputType = "polygon",
        confidence: float | None = None,
    ) -> SimilarQuote:
        """What :meth:`similar` would run and cost, WITHOUT running it (async twin of
        :meth:`pictograph.resources.auto_annotate.AutoAnnotate.quote_similar`)."""
        body = _similar_body(
            dataset,
            image,
            annotation_ids=annotations,
            reference_class=reference_class,
            scope=scope,
            target_class=target_class,
            output_type=output_type,
            confidence=confidence,
        )
        response = await self._transport.request("POST", f"{_API_PATH}/similar/quote", json=body)
        return self._parse(SimilarQuote, response)

    # ───────────── whole dataset ─────────────

    async def dataset(
        self,
        dataset: str,
        *,
        classes: Sequence[BatchClass | tuple[str, str] | dict[str, str]],
        mode: AnnotateMode = "batch",
        directory: str | None = None,
        model: str | None = None,
        confidence_threshold: float = 0.5,
        overwrite: bool = False,
        max_images: int | None = None,
        sahi: bool = False,
        sahi_slice_size: int = 640,
        wait: bool = True,
        poll_interval: float = _DEFAULT_POLL_INTERVAL,
        timeout: float = _DEFAULT_BATCH_TIMEOUT,
    ) -> AnnotateReport:
        """Draft annotations for a whole dataset (or one folder of it) and save them.

        The async twin of :meth:`pictograph.resources.auto_annotate.AutoAnnotate.dataset`
        - same arguments, same report; it awaits instead of blocking the event loop
        while the job runs. What it saves are DRAFTS: have a person review them, then
        export the dataset and train on the export.
        """
        from pictograph.aio.resources.annotations import AsyncAnnotations
        from pictograph.aio.resources.images import AsyncImages

        if mode == "text" and (model is not None or sahi):
            raise ValueError("model and sahi apply to mode='batch' only.")
        canonical_classes = _normalize_classes(classes, model)
        if mode == "text":
            _check_text_mode(canonical_classes)
        all_images = [
            img
            async for img in AsyncImages(self._transport).iter(
                dataset, directory=directory, page_size=_LIST_PAGE_SIZE
            )
        ]
        images, report = _plan_dataset_run(
            all_images, dataset=dataset, mode=mode, overwrite=overwrite, max_images=max_images
        )
        if not images:
            return report

        if mode == "batch":
            try:
                job = await self.batch(
                    dataset=dataset,
                    images=[img.id for img in images],
                    classes=canonical_classes,
                    confidence_threshold=confidence_threshold,
                    model=model,
                    sahi=sahi,
                    sahi_slice_size=sahi_slice_size,
                    wait=False,
                )
                report.job_id = job.job_id
                report.job_status = job.status
                if wait:
                    job = await self.wait_for_batch(
                        job.job_id, poll_interval=poll_interval, timeout=timeout
                    )
                    report.job_status = job.status
                report.images_processed = job.processed_images
                report.annotations_added = job.total_annotations_added
                if job.failed_images:
                    report.failures.append(
                        AnnotationFailure(
                            image_filename="<batch>",
                            reason=f"{job.failed_images} images failed during batch processing",
                        )
                    )
            except PictographError as e:
                report.failures.append(AnnotationFailure.from_error("<batch>", e))
                ended = e.response if isinstance(e, ApiError) else None
                if isinstance(ended, dict) and isinstance(ended.get("status"), str):
                    report.job_status = ended["status"]
            return report

        # mode == "text": every class's annotations in ONE save per image (a save
        # replaces the image's annotations, so a save per class would keep only the last).
        annotations_resource = AsyncAnnotations(self._transport)
        for img in images:
            collected: list[Annotation] = []
            per_image_failures: list[str] = []
            for cls in canonical_classes:
                try:
                    result = await self.text(
                        dataset=dataset,
                        image=img.id,
                        text_prompt=cls.prompt or cls.name,
                        output_type=(cls.output_type if cls.output_type != "tag" else "polygon"),
                        confidence_threshold=confidence_threshold,
                    )
                    if result.status == "success" and result.annotations:
                        collected.extend(_as_class(result.annotations, cls))
                except PictographError as e:
                    per_image_failures.append(f"{cls.name}: {e}")
            if collected:
                try:
                    saved = await annotations_resource.save(dataset, img.id, annotations=collected)
                    report.annotations_added += saved.new_count
                except PictographError as e:
                    per_image_failures.append(f"save: {e}")
            if per_image_failures:
                report.failures.append(
                    AnnotationFailure(
                        image_filename=img.filename, reason="; ".join(per_image_failures)
                    )
                )
            else:
                report.images_processed += 1
        return report
