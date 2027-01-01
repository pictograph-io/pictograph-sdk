"""Async Models resource - read, download, delete trained models.

Async twin of :class:`pictograph.resources.models.Models`. Local inference
(``Models.load`` / :func:`pictograph.get_model`) stays synchronous - ONNX
inference is CPU-bound, so there is no async ``load`` here; use the sync client
for local prediction.
"""

from __future__ import annotations

import contextlib
import uuid as _uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import quote, unquote

from pictograph._http.pagination import AsyncOffsetPager
from pictograph._http.streaming import DEFAULT_CHUNK_SIZE
from pictograph._image_input import read_image_async
from pictograph.models.common import BulkDeleteResult
from pictograph.models.local import LocalAccelerator, LocalBundle, LocalPrecision
from pictograph.models.model import (
    Model,
    ModelFileManifest,
    ModelPredictResult,
    ModelStatus,
    ModelType,
    ModelVersionsPayload,
)
from pictograph.resources._base import AsyncResource
from pictograph.resources._local import local_body, local_headers, local_path
from pictograph.resources.models import (
    _check_safetensors,
    _listed_size,
    _predict_params,
    _resolve_manifest_version,
    _single_path,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

_API_PATH = "/api/v1/developer/models/"


class AsyncModels(AsyncResource):
    """Operations on trained CV models in your organization (async)."""

    # ───────────── list / iter ─────────────

    async def list(
        self,
        *,
        name: str | None = None,
        dataset: str | None = None,
        status: ModelStatus | None = None,
        model_type: ModelType | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Model]:
        """Single-page list of models in your organization.

        Args:
            name: Restrict to models with this exact name (org-unique).
            dataset: Restrict to models trained on this dataset.
            status: Restrict to a lifecycle status.
            model_type: Restrict to one of the four model categories.
            limit: Page size (backend cap: 100).
            offset: Page offset for paginating manually.
        """
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if name is not None:
            params["name"] = name
        if dataset is not None:
            params["dataset"] = dataset
        if status is not None:
            params["status"] = status
        if model_type is not None:
            params["model_type"] = model_type
        response = await self._transport.request("GET", _API_PATH, params=params)
        return self._parse_list(Model, response.get("data", []))

    def iter(
        self,
        *,
        dataset: str | None = None,
        status: ModelStatus | None = None,
        model_type: ModelType | None = None,
        page_size: int = 50,
        max_total: int | None = None,
    ) -> AsyncOffsetPager[Model]:
        """Auto-paging async iterator across every model in your organization."""
        base: dict[str, Any] = {}
        if dataset is not None:
            base["dataset"] = dataset
        if status is not None:
            base["status"] = status
        if model_type is not None:
            base["model_type"] = model_type

        async def fetch(offset: int, limit: int) -> Mapping[str, Any]:
            params = {**base, "offset": offset, "limit": limit}
            return cast(
                "Mapping[str, Any]",
                await self._transport.request("GET", _API_PATH, params=params),
            )

        return AsyncOffsetPager(
            fetch,
            items_key="data",
            page_size=page_size,
            max_total=max_total,
            parse_item=lambda raw: self._parse(Model, raw),
        )

    # ───────────── get / update (by name / by id) ─────────────

    async def get(
        self,
        model: str,
    ) -> Model:
        """Fetch a single model by name."""
        response = await self._transport.request("GET", _single_path(model))
        return self._parse(Model, response["data"])

    async def update(
        self,
        model: str,
        *,
        name: str | None = None,
        description: str | None = None,
        readme: str | None = None,
        visibility: Literal["private", "public"] | None = None,
        license: str | None = None,
        license_custom_text: str | None = None,
        hf_publish_enabled: bool | None = None,
    ) -> Model:
        """Update a model's editable fields (only the ones you pass change).

        Member+ API key; ``visibility`` and ``hf_publish_enabled`` require admin+.
        """
        body: dict[str, Any] = {}
        for key, value in (
            ("name", name),
            ("description", description),
            ("readme", readme),
            ("visibility", visibility),
            ("license", license),
            ("license_custom_text", license_custom_text),
            ("hf_publish_enabled", hf_publish_enabled),
        ):
            if value is not None:
                body[key] = value
        if not body:
            raise ValueError("update() requires at least one field to change")
        response = await self._transport.request("PATCH", _single_path(model), json=body)
        return self._parse(Model, response["data"])

    async def predict(
        self,
        model: str,
        *,
        image: str | Path | bytes,
        confidence: float = 0.5,
        top_k: int | None = None,
    ) -> ModelPredictResult:
        """Run ONE image through the model on Pictograph (nothing to install).

        Async twin of :meth:`pictograph.resources.models.Models.predict` -
        hosted test inference (no local ONNX runtime; free on every plan, on
        shared daily capacity; one image per call; member+). ``image`` is a
        path, an ``http(s)://`` URL (fetched here, then uploaded) or bytes.
        """
        data, filename = await read_image_async(image)
        found = await self.get(model)
        response = await self._transport.request(
            "POST",
            f"{_API_PATH}{found.id}/predict",
            params=_predict_params(confidence, top_k),
            files={"file": (filename, data, "application/octet-stream")},
        )
        return self._parse(ModelPredictResult, response["data"])

    async def fork(self, organization: str, model: str, *, name: str | None = None) -> Model:
        """Import (fork) a public model into your organization as a local copy.

        Async twin of :meth:`pictograph.resources.models.Models.fork`: a private
        copy (weights by reference, no byte copy) of a public model, addressed by
        the QUALIFIED PAIR ``organization/model`` - the owner's slug plus the
        model's slug or display name. ``name`` names the copy (default: the
        source's); a name already in use is suffixed (``"Name (2)"``).

        Raises:
            NotFoundError: The source model does not exist, is not public, or is
                not ``ready``.
            ValidationError: The source model has no weights, or ``name`` is
                longer than 100 characters.
            ForbiddenError: Your API key role cannot create models (member+).
        """
        path = f"{_API_PATH}{quote(organization, safe='')}/{quote(model, safe='')}/fork"
        body = {"name": name} if name is not None else None
        response = await self._transport.request("POST", path, json=body)
        return self._parse(Model, response["data"])

    async def local_bundle(
        self,
        model: str,
        *,
        name: str | None = None,
        inference_config: dict[str, Any] | None = None,
        accelerator: LocalAccelerator = "silicon",
        precision: LocalPrecision | None = None,
    ) -> LocalBundle:
        """A model as a deployment, for Pictograph local (async twin of
        :meth:`pictograph.resources.models.Models.local_bundle`)."""
        body = local_body(accelerator, precision, name=name, inference_config=inference_config)
        response = await self._transport.request(
            "POST", local_path(_API_PATH, model), json=body, headers=local_headers(accelerator)
        )
        return self._parse(LocalBundle, response["bundle"])

    async def download(
        self,
        model: str,
        *,
        output_path: str | Path,
        format: Literal["onnx", "pytorch", "safetensors", "pte", "engine"] = "onnx",
        precision: Literal["fp32", "fp16"] | None = None,
        target: str | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        progress: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Download the model's weights file, addressed by name or ``model``.

        Fetched in 8 MiB byte ranges with an atomic ``.part`` rename - see the
        sync twin.

        Args:
            model: The model's name.
            output_path: Local path for the weights file. Parent dirs created.
            format: ``"onnx"`` (default), ``"pytorch"``, ``"safetensors"``,
                ``"pte"`` or ``"engine"``. ``"pytorch"`` raises
                :class:`~pictograph.exceptions.ConflictError` for models trained
                before dual-format export.
            precision: ``"fp32"`` or ``"fp16"``. ``None`` takes the server default.
            target: For ``"engine"``, which built binding to fetch. Omitting ``target``
                on a model with several is a ``ConflictError`` that LISTS the available
                targets - so this argument is what makes that error recoverable.
            chunk_size: How many bytes are read and written at a time (default
                8 MiB). The file itself always comes in 8 MiB ranges.
            progress: Optional ``(bytes_so_far, total_bytes)`` callback;
                ``total_bytes`` is the file's size (``0`` when unknown).

        Returns:
            The output path.

        Raises:
            NotFoundError: No such model, or its weights file is missing.
            ValidationError: Model status is not ``ready``.
            ConflictError: ``format="pytorch"`` for a pre-dual-format model, or an
                ambiguous / not-yet-built ``"engine"`` / ``"pte"`` request.
            ApiError: The transfer failed (the file's server refused it), or
                answered something that is not the file.
            NetworkError: A range of the file never arrived, after the
                client's retries.
        """
        params: dict[str, str] = {"format": format}
        if precision is not None:
            params["precision"] = precision
        if target is not None:
            params["target"] = target
        url_response = await self._transport.request(
            "GET", _single_path(model, "/download"), params=params
        )
        return await self._transport.download_ranged(
            url_response["data"]["download_url"],
            output_path,
            chunk_size=chunk_size,
            progress=progress,
            error_prefix="Model download",
            check=_check_safetensors if format == "safetensors" else None,
        )

    async def files(
        self,
        model: str,
    ) -> ModelFileManifest:
        """The model's version + file manifest - see the sync twin."""
        response = await self._transport.request("GET", _single_path(model, "/files"))
        return self._parse(ModelFileManifest, response["data"])

    async def versions(
        self,
        model: str,
    ) -> ModelVersionsPayload:
        """The model's version list + promote state - see the sync twin."""
        response = await self._transport.request("GET", _single_path(model, "/versions"))
        return self._parse(ModelVersionsPayload, response["data"])

    async def set_current_version(
        self,
        model: str,
        *,
        version: str | None,
    ) -> ModelVersionsPayload:
        """Promote / roll back the model's current version - see the
        sync twin. ``version=None`` clears the pin (follow latest)."""
        response = await self._transport.request(
            "PATCH", _single_path(model, "/current-version"), json={"version": version}
        )
        return self._parse(ModelVersionsPayload, response["data"])

    async def download_file(
        self,
        model: str,
        *,
        filename: str,
        version: str | int | None = None,
        output_path: str | Path,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        progress: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Download one manifest artifact by ``name`` - see the sync twin.

        ``version`` accepts a label, number, or a ``version_id`` from a prior
        :meth:`files` call (used as-is); ``None`` resolves to the model's
        current version. Generated LICENSE.md / README.md arrive as a
        ``data:`` URL and are written directly; stored artifacts come in 8 MiB
        byte ranges with the atomic ``.part`` rename, and when the manifest is
        read to resolve ``version`` the file must be the size it lists.
        """
        version_id: str
        manifest: ModelFileManifest | None = None
        if isinstance(version, str):
            try:
                version_id = str(_uuid.UUID(version))
            except ValueError:
                manifest = await self.files(model)
                version_id = _resolve_manifest_version(manifest, version)
        else:
            manifest = await self.files(model)
            version_id = _resolve_manifest_version(manifest, version)

        url_response = await self._transport.request(
            "GET",
            _single_path(model, "/files/download"),
            params={"version": version_id, "name": filename},
        )
        download_url: str = url_response["data"]["download_url"]

        if download_url.startswith("data:"):
            out = Path(output_path).expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".part")
            _header, _, payload = download_url.partition(",")
            try:
                tmp.write_bytes(unquote(payload).encode("utf-8"))
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp.unlink()
                raise
            tmp.replace(out)
            return out

        return await self._transport.download_ranged(
            download_url,
            output_path,
            chunk_size=chunk_size,
            progress=progress,
            expected_size=_listed_size(manifest, version_id, filename),
            error_prefix="Model file download",
        )

    async def delete(
        self,
        model: str,
    ) -> None:
        """Delete a model by name. Requires admin+."""
        await self._transport.request("DELETE", _single_path(model))

    async def bulk_delete(self, models: Sequence[str]) -> BulkDeleteResult:
        """Delete many models in one atomic, org-scoped, server-side call.

        A single chunked, org-scoped delete (no N-call fan-out, idempotent).
        ``models`` are names. Requires ``admin``/``owner``. A name no model of your
        organization has lands in
        :attr:`~pictograph.models.common.BulkDeleteResult.not_found`.

        Raises:
            ForbiddenError: Your API key role cannot delete models.
            ValidationError: ``models`` is empty.
        """
        response = await self._transport.request(
            "POST", f"{_API_PATH}bulk-delete", json={"models": list(models)}
        )
        return self._parse(BulkDeleteResult, response.get("data", response))
