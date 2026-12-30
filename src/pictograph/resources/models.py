"""Models resource - read, update, download, fork, delete trained models.

Models are produced by the training pipeline; they are never created directly
via this resource. Use :meth:`Training.create` to train one.

Like datasets, models are org-unique by ``name`` and the SDK prefers name-based
addressing: every single-model method takes one ``model`` argument, its name or
its UUID (the API resolves either in the same path slot).

Download fetches the weights (ONNX by default, or native PyTorch via
``format="pytorch"``) from a backend-issued signed URL (60-min TTL) in 8 MiB byte
ranges, the way the API's CDN edge caches a model's file
(:mod:`pictograph._http.ranged`), into a sibling ``.part`` file renamed atomically
once every byte is there, so a failed transfer leaves no partial file at the
destination.
"""

from __future__ import annotations

import contextlib
import uuid as _uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import quote, unquote

from pictograph._http.pagination import OffsetPager
from pictograph._http.streaming import DEFAULT_CHUNK_SIZE
from pictograph._image_input import read_image
from pictograph.exceptions import ApiError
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
from pictograph.resources._base import Resource
from pictograph.resources._local import local_body, local_headers, local_path

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pictograph.inference import AnyModel, Device, TaskName, WeightFormat

_API_PATH = "/api/v1/developer/models/"


def _single_path(model: str, suffix: str = "") -> str:
    """The path of one model: ``/{model}`` takes its name or its UUID in the same
    segment (the API resolves either), so one argument addresses it (REFERENCE_LANGUAGE.md
    R1: never two ways to say one thing). Shared with the async twin."""
    return f"{_API_PATH}{quote(model, safe='')}{suffix}"


def _resolve_manifest_version(manifest: ModelFileManifest, version: str | int | None) -> str:
    """Map a caller's ``version`` (label, number, id, or None=current) to a version_id.

    Shared with the async twin so the resolution contract can't drift.
    """
    if version is None:
        for v in manifest.versions:
            if v.is_latest:
                return v.version_id
        if manifest.versions:
            return manifest.versions[0].version_id
        raise ValueError("The model has no versions in the file manifest")
    want = str(version)
    for v in manifest.versions:
        if want in (v.version_id, v.version_label or "", str(v.version_number)):
            return v.version_id
    known = ", ".join(v.version_label or str(v.version_number) for v in manifest.versions)
    raise ValueError(f"No version {version!r} in manifest (known: {known})")


def _validate_safetensors_header(path: Path) -> None:
    """Parse the safetensors header (8-byte LE length + JSON) and require at
    least one tensor key - the stdlib half of ``safetensors.safe_open``."""
    import json
    import struct

    with Path(path).open("rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise ValueError("file too short for a safetensors header")
        (header_len,) = struct.unpack("<Q", raw)
        if header_len <= 0 or header_len > 100_000_000:
            raise ValueError(f"implausible header length {header_len}")
        header = json.loads(fh.read(header_len).decode("utf-8"))
    keys = [k for k in header if k != "__metadata__"]
    if not keys:
        raise ValueError("no tensor keys in header")


def _check_safetensors(path: Path) -> None:
    """A safetensors fetch is VALIDATED before it lands: the format's own header
    (8-byte little-endian length + JSON) must parse and carry at least one tensor
    key. Dependency-free on purpose - the SDK stays torch-less; ``safetensors.safe_open``
    reads the same header. Shared with the async twin."""
    try:
        _validate_safetensors_header(path)
    except Exception as exc:
        raise ApiError(f"Downloaded safetensors file failed validation: {exc}") from exc


def _listed_size(manifest: ModelFileManifest | None, version_id: str, filename: str) -> int | None:
    """The size the model's file list gives ``filename`` in ``version_id``, when the
    list is in hand: a download of any other size is refused. Shared with the async twin."""
    if manifest is None:
        return None
    sizes = {
        f.size_bytes for f in manifest.files if f.version_id == version_id and f.name == filename
    }
    return sizes.pop() if len(sizes) == 1 else None


def _predict_params(confidence: float, top_k: int | None) -> dict[str, Any]:
    """The hosted predict's query. ``top_k`` is sent only as a cap: omitted, a classifier
    answers every class at or above ``confidence``, best first, or its best one when none is."""
    params: dict[str, Any] = {"confidence_threshold": confidence}
    if top_k is not None:
        params["top_k"] = top_k
    return params


class Models(Resource):
    """Operations on trained CV models in your organization."""

    # ───────────── list / iter ─────────────

    def list(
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
            name: Restrict to models with this exact name (org-unique). Prefer
                :meth:`get` to fetch a single model by name.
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
        response = self._transport.request("GET", _API_PATH, params=params)
        return self._parse_list(Model, response.get("data", []))

    def iter(
        self,
        *,
        dataset: str | None = None,
        status: ModelStatus | None = None,
        model_type: ModelType | None = None,
        page_size: int = 50,
        max_total: int | None = None,
    ) -> OffsetPager[Model]:
        """Auto-paging iterator across every model in your organization.

        Stops on the server-computed ``pagination.has_more`` flag.
        """
        base: dict[str, Any] = {}
        if dataset is not None:
            base["dataset"] = dataset
        if status is not None:
            base["status"] = status
        if model_type is not None:
            base["model_type"] = model_type

        def fetch(offset: int, limit: int) -> Mapping[str, Any]:
            params = {**base, "offset": offset, "limit": limit}
            return cast(
                "Mapping[str, Any]",
                self._transport.request("GET", _API_PATH, params=params),
            )

        return OffsetPager(
            fetch,
            items_key="data",
            page_size=page_size,
            max_total=max_total,
            parse_item=lambda raw: self._parse(Model, raw),
        )

    # ───────────── get (by name / by id) ─────────────

    def get(
        self,
        model: str,
    ) -> Model:
        """Fetch a single model by name.

        Args:
            model: The model's name (its UUID also works).
        """
        response = self._transport.request("GET", _single_path(model))
        return self._parse(Model, response["data"])

    # ───────────── update (by name / by id) ─────────────

    def update(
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

        Rename the model, edit its description or readme, set its license, or flip its
        visibility. A member+ API key is required; changing ``visibility`` (publishing
        to Explore) requires admin+. A ``name`` that collides with another model in your
        org is rejected (400).

        Args:
            model: The model's name (its UUID also works).
            name: A new name for the model.
            description: New description.
            readme: New markdown model card.
            visibility: ``"private"`` or ``"public"`` (admin+).
            license: A ``licenses`` catalog id, or ``"custom"``.
            license_custom_text: License body when ``license == "custom"``.
            hf_publish_enabled: Mirror the model to Pictograph's Hugging Face
                organization while it is public (on by default; admin+).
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
        response = self._transport.request("PATCH", _single_path(model), json=body)
        return self._parse(Model, response["data"])

    def load(
        self,
        model: str,
        *,
        task: TaskName | None = None,
        format: WeightFormat = "onnx",
        precision: Literal["fp32", "fp16"] | None = None,
        target: str | None = None,
        confidence: float = 0.5,
        device: Device = "auto",
        cache_path: str | Path | None = None,
    ) -> AnyModel:
        """Load a model for LOCAL inference, using this client's auth.

        Synchronous-only: there is no ``AsyncClient`` twin. The call builds a local
        inference engine from downloaded weights, and the resulting ``model.predict()``
        is itself synchronous in-process torch/ORT.

        The client-bound twin of the top-level :func:`pictograph.get_model` - same
        arguments, same behaviour, same task classes; see it for the full reference,
        for the ``format=`` table and for how ``task=`` narrows the return type.

        Requires the inference extra::

            pip install "pictograph[inference]"                 # onnx / pytorch / safetensors
            pip install "pictograph[inference,executorch]"      # + pte
            pip install "pictograph[inference,tensorrt]"        # + engine

        Raises:
            ConflictError: The model does not publish ``format``. The message names
                the formats it does publish - a format is never substituted.
            ImportError: The runtime's package (or a model family's framework) is
                not installed. The message carries the exact ``pip install``.
        """
        from pictograph.inference import _load_by_name

        return _load_by_name(  # type: ignore[no-any-return]
            model,
            models=self,
            task=task,
            format=format,
            precision=precision,
            target=target,
            confidence=confidence,
            device=device,
            cache_dir=cache_path,
        )

    def predict(
        self,
        model: str,
        *,
        image: str | Path | bytes,
        confidence: float = 0.5,
        top_k: int | None = None,
    ) -> ModelPredictResult:
        """Run ONE image through the model on Pictograph (nothing to install).

        Hosted test inference - no local ONNX runtime needed (for local
        inference use :meth:`load`). **Free on every plan**: it spends no
        compute credits. The image runs on Pictograph's CPU inference service, whose
        capacity is shared across all users each day - a
        :class:`~pictograph.exceptions.RateLimitError` means it is spent for
        now, and :meth:`load` runs the same model on your machine with no
        limit. One image per call (25 MB). member+ role required.

        Args:
            model: The model's model, unique within your organization.
            image: A path to an image file, an ``http(s)://`` URL (fetched on
                this machine, then uploaded), or raw image bytes.
            confidence: Minimum score for returned predictions (0.05-0.95).
            top_k: Classification models: at most this many classes. ``None``
                (default): every class at or above ``confidence``, best first,
                or the best one when none is.

        Returns:
            :class:`~pictograph.models.model.ModelPredictResult` -
            ``annotations`` (detection/segmentation) or ``tags``
            (classification), plus ``inference_seconds``.
        """
        data, filename = read_image(image)
        found = self.get(model)
        return self._predict_resolved(found.id, data, filename, confidence=confidence, top_k=top_k)

    def _predict_resolved(
        self, model_id: str, data: bytes, filename: str, *, confidence: float, top_k: int | None
    ) -> ModelPredictResult:
        """The hosted call for a model already resolved to its id.

        :meth:`predict` looks the name up on every call. A caller running many
        images through ONE model (the CLI's ``models predict a.jpg b.jpg ...``)
        resolves it once and comes here, so a batch costs one lookup, not one per
        image - and an unknown name fails before the first upload.
        """
        response = self._transport.request(
            "POST",
            f"{_API_PATH}{model_id}/predict",
            params=_predict_params(confidence, top_k),
            files={"file": (filename, data, "application/octet-stream")},
        )
        return self._parse(ModelPredictResult, response["data"])

    def fork(self, organization: str, model: str, *, name: str | None = None) -> Model:
        """Import (fork) a public model into your organization as a local copy.

        The model analog of forking a public dataset: a private copy of a public model
        from ANY organization is created in yours - its weights, classes, metrics,
        training config, precision, license, demo and (when the author wrote one) its
        model card, as version 1 of its own lineage. The copy references the source
        model's weights (no byte copy), so it is immediately usable everywhere your own
        models are - batch auto-annotation, workflows, deployments, evaluation and
        :meth:`download` - however large the model. The fork stays yours if the source
        is later unpublished or deleted, and its name, card, license and visibility are
        editable like any model you own.

        Addressed by the QUALIFIED PAIR ``organization/model`` - the owning
        organization's slug plus the model's slug (as in its public page URL)
        or its display name. A bare name will not do, because names are unique
        only within an organization, and this is the one model call that
        deliberately reaches across them.

        Args:
            organization: Slug of the organization that owns the source model.
            model: Slug or display name of the source **public** model.
            name: Name for the copy in your organization. Defaults to the
                source's name. A name your organization already uses is
                suffixed (``"Name (2)"``), so read the returned model's
                ``name`` for the final one.

        Returns:
            The newly created :class:`~pictograph.models.model.Model` in your
            organization (``visibility="private"``, ``status="ready"``,
            ``forked_from_model_id`` set to the source).

        Raises:
            NotFoundError: The source model does not exist, is not public, or is
                not ``ready`` - one answer for all three.
            ValidationError: The source model has no weights to import, or
                ``name`` is longer than 100 characters.
            ForbiddenError: Your API key role cannot create models
                (requires member, admin, or owner).
        """
        path = f"{_API_PATH}{quote(organization, safe='')}/{quote(model, safe='')}/fork"
        body = {"name": name} if name is not None else None
        response = self._transport.request("POST", path, json=body)
        return self._parse(Model, response["data"])

    def local_bundle(
        self,
        model: str,
        *,
        name: str | None = None,
        inference_config: dict[str, Any] | None = None,
        accelerator: LocalAccelerator = "silicon",
        precision: LocalPrecision | None = None,
    ) -> LocalBundle:
        """A model as a deployment, for Pictograph local - no deployment made anywhere: its compiled spec (a
        deployment's), its config and its program for ``accelerator`` (a Core ML program for Apple silicon, the ONNX
        graph for CUDA), THE look's settings and the inference defaults, at its effective version (the version a
        deployment serves). ``pictograph local deployments create`` keeps it.

        Any role may ask; it costs nothing.

        Args:
            model: The model, by name.
            name: The bundle's name, as a deployment's create names one (1 to 100 characters); None: the model's.
            inference_config: The inference defaults, as a deployment's create takes them (``confidence``, ...).
            accelerator: ``silicon`` (Core ML: fp16 on the Neural Engine, fp32 on the GPU) or ``cuda``.
            precision: ``fp16`` or ``fp32``; None: the edge's default, fp16.

        Raises:
            ConflictError: ``code == "model_preparing"`` while its program is being built (a minute or two the
                first time; ask again after ``retry_after`` seconds), ``"model_unavailable"`` when it cannot be.
            ValueError: an accelerator, precision or name Pictograph local does not take (before any request).
        """
        body = local_body(accelerator, precision, name=name, inference_config=inference_config)
        response = self._transport.request(
            "POST", local_path(_API_PATH, model), json=body, headers=local_headers(accelerator)
        )
        return self._parse(LocalBundle, response["bundle"])

    # ───────────── download (by name / by id) ─────────────

    def download(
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
        """Download one of a model's weight files.

        ``format`` names the file, in the same words :meth:`load` and
        :func:`pictograph.get_model` take. This method only fetches the bytes; to RUN a
        model, use :meth:`load` / :func:`pictograph.get_model`.

        Fetches a signed URL from the backend, then the file from it in 8 MiB
        byte ranges - the first alone, then up to three at a time - each
        request a separate, scoped one that sends NO SDK credentials (the
        authorization is the signature inside the URL). Ranges are what the
        API's CDN edge caches a model's file by, so a file fetched before
        comes from the edge. A range the network drops is asked for again
        under the client's retry policy; one that is not the bytes asked for
        fails the download. Bytes land in a sibling ``.part`` file and are
        renamed atomically on success - failures leave nothing at the
        destination.

        Args:
            model: The model's name (its UUID also works).
            output_path: Local path for the weights file. Parent dirs created.
            format: Weights format to download. ``"onnx"`` (default) returns
                the exported ONNX graph; ``"pytorch"`` returns the native
                PyTorch ``.pth`` checkpoint; ``"safetensors"`` returns the
                raw trained tensors (published only for runs whose
                inference-parity gate passed); ``"pte"`` returns an ExecuTorch
                program and ``"engine"`` a TensorRT plan. ``"pytorch"`` and
                ``"safetensors"`` raise
                :class:`~pictograph.exceptions.ConflictError` (HTTP 409) for
                models trained before the respective export shipped.
            precision: ``"fp32"`` (the server's default) or ``"fp16"``. Only
                meaningful for ``"pte"`` and ``"engine"``, which exist per
                precision - the other formats have exactly one file each.
            target: Which binding to fetch, for the formats that have more than one.
                ``"engine"`` is 1:N - one plan per GPU architecture - so
                ``target="sm75"`` picks the T4 plan; omitting it on a model with several
                returns a 409 that LISTS the targets that exist. For ``"pte"`` this is
                the lowering backend (``"xnnpack"``, the default).
            chunk_size: How many bytes are read and written at a time (default
                8 MiB). The file itself always comes in 8 MiB ranges.
            progress: Optional ``(bytes_so_far, total_bytes)`` callback, called
                from the calling thread. ``total_bytes`` is the file's size, or
                ``0`` when a server that does not serve ranges sends no
                ``Content-Length``.

        Returns:
            The output path.

        Raises:
            NotFoundError: No such model, or its weights file is missing.
            ValidationError: Model status is not ``ready``.
            ConflictError: ``format="pytorch"`` requested for a model trained
                before dual-format export, or an ambiguous / not-yet-built
                ``"engine"`` / ``"pte"`` request. The message states the actual
                reason and, when ambiguous, the targets available.
            ApiError: The transfer failed (the file's server refused it, for
                example an expired link), or answered something that is not
                the file: other bytes than a range asked for, or a file that
                changed while it downloaded.
            NetworkError: A range of the file never arrived, after the
                client's retries.
        """
        params: dict[str, str] = {"format": format}
        if precision is not None:
            params["precision"] = precision
        if target is not None:
            params["target"] = target
        url_response = self._transport.request(
            "GET", _single_path(model, "/download"), params=params
        )
        download_url: str = url_response["data"]["download_url"]
        return self._transport.download_ranged(
            download_url,
            output_path,
            chunk_size=chunk_size,
            progress=progress,
            error_prefix="Model download",
            check=_check_safetensors if format == "safetensors" else None,
        )

    # ──────────────── files manifest + per-file download ────────────────

    def versions(
        self,
        model: str,
    ) -> ModelVersionsPayload:
        """The model's version list + promote state.

        Every entry carries ``version_number`` / ``version_label`` / ``status``
        / ``architecture`` / ``metrics`` / ``precision`` plus ``is_current`` -
        the RESOLVED effective version (the owner-promoted pin first, else the
        newest ready). ``pinned_version_id`` is non-null iff a version was
        explicitly promoted via :meth:`set_current_version`.
        """
        response = self._transport.request("GET", _single_path(model, "/versions"))
        return self._parse(ModelVersionsPayload, response["data"])

    def set_current_version(
        self,
        model: str,
        *,
        version: str | None,
    ) -> ModelVersionsPayload:
        """Promote / roll back: pin the model to one of its READY versions.

        Admin+ API key. The pin decides what the model serves EVERYWHERE -
        downloads, deployments provisioning, auto-annotate selection - and it
        SURVIVES later retrains (that is what makes rollback real). Pass
        ``version=None`` to clear the pin so the model follows its newest
        ready version again.

        Raises:
            NotFoundError: The version does not belong to this model (or the
                model does not exist in your org).
            ValidationError: The version is not ``ready`` - promoting a failed
                version would break every downstream resolver at once.
        """
        response = self._transport.request(
            "PATCH", _single_path(model, "/current-version"), json={"version": version}
        )
        return self._parse(ModelVersionsPayload, response["data"])

    def files(
        self,
        model: str,
    ) -> ModelFileManifest:
        """The model's version + file manifest, addressed by name or ``model``.

        Every version's downloadable artifacts in one list: weights
        (``onnx`` / ``pytorch``), the immutable ``config.json``
        reproducibility artifact (``kind="config"``), and the request-time
        generated ``LICENSE.md`` / ``README.md``. Each file row carries the
        ``version_id`` it belongs to; feed a row's ``name`` (plus an optional
        version) to :meth:`download_file`.

        Returns:
            :class:`~pictograph.models.model.ModelFileManifest` -
            ``versions`` is never empty; a pre-versioning model reports one
            synthetic version whose id equals the model id.
        """
        response = self._transport.request("GET", _single_path(model, "/files"))
        return self._parse(ModelFileManifest, response["data"])

    def download_file(
        self,
        model: str,
        *,
        filename: str,
        version: str | int | None = None,
        output_path: str | Path,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        progress: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Download ONE manifest artifact by its ``name`` (see :meth:`files`).

        Works for every manifest kind: stored artifacts (weights,
        ``config.json``) come from a backend-signed URL in 8 MiB byte ranges
        with the same atomic ``.part`` rename as :meth:`download`; the
        request-time generated ``LICENSE.md`` / ``README.md`` arrive as a
        ``data:`` URL whose payload is written directly (nothing to fetch).
        When the manifest is read to resolve ``version``, the file must be the
        size it lists for it.

        Args:
            model: The model's name (its UUID also works).
            filename: The manifest row's ``name`` (e.g.
                ``"config.json"``).
            version: Which version to take the file from - a version label
                (``"2.0.0"``), a version number (``2``), or a ``version_id``
                from a prior :meth:`files` call (used as-is, no extra
                request). ``None`` (default) resolves to the model's current
                version.
            output_path: Local destination. Parent dirs created.
            chunk_size: How many bytes are read and written at a time (default
                8 MiB). The file itself always comes in 8 MiB ranges.
            progress: Optional ``(bytes_so_far, total_bytes)`` callback for
                fetched artifacts, called from the calling thread.

        Returns:
            The output path.

        Raises:
            NotFoundError: No such model, or ``filename`` is not an artifact
                of the resolved version.
            ValueError: ``version`` does not match any manifest version.
            ApiError: The transfer failed (the file's server refused it), or
                answered something that is not the file: other bytes than a
                range asked for, a file that changed while it downloaded, or
                a size other than the manifest lists.
            NetworkError: A range of the file never arrived, after the
                client's retries.
        """
        version_id: str
        manifest: ModelFileManifest | None = None
        if isinstance(version, str):
            try:
                version_id = str(_uuid.UUID(version))
            except ValueError:
                manifest = self.files(model)
                version_id = _resolve_manifest_version(manifest, version)
        else:
            manifest = self.files(model)
            version_id = _resolve_manifest_version(manifest, version)

        url_response = self._transport.request(
            "GET",
            _single_path(model, "/files/download"),
            params={"version": version_id, "name": filename},
        )
        download_url: str = url_response["data"]["download_url"]

        if download_url.startswith("data:"):
            # Request-time generated content - the URL payload IS the file.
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

        return self._transport.download_ranged(
            download_url,
            output_path,
            chunk_size=chunk_size,
            progress=progress,
            expected_size=_listed_size(manifest, version_id, filename),
            error_prefix="Model file download",
        )

    # ───────────── delete (by name / by id) ─────────────

    def delete(
        self,
        model: str,
    ) -> None:
        """Delete a model by name. Requires admin+.

        Removes the database row immediately. Object-storage cleanup runs as a
        background task - the file may linger briefly after this call returns.
        """
        self._transport.request("DELETE", _single_path(model))

    def bulk_delete(self, models: Sequence[str]) -> BulkDeleteResult:
        """Delete many models in one atomic, org-scoped, server-side call.

        Unlike calling :meth:`delete` in a loop, this issues a single request
        the backend resolves with chunked, organization-scoped deletes, so it
        never fans out N calls or materializes a giant id list on the wire
        (one moving piece, idempotent). Requires the ``admin`` or ``owner``
        role, same as :meth:`delete`.

        Args:
            models: UUIDs of the models to delete. Duplicates are ignored.
                Ids that do not resolve in your organization are reported in
                :attr:`~pictograph.models.common.BulkDeleteResult.not_found`
                rather than raising, so a re-run of a completed delete still
                succeeds.

        Returns:
            A :class:`~pictograph.models.common.BulkDeleteResult` with the ids
            actually deleted (``succeeded``), the ids not found, and the
            deleted ``count``.

        Raises:
            ForbiddenError: Your API key role cannot delete models.
            ValidationError: ``models`` is empty.
        """
        response = self._transport.request(
            "POST", f"{_API_PATH}bulk-delete", json={"models": list(models)}
        )
        return self._parse(BulkDeleteResult, response.get("data", response))
