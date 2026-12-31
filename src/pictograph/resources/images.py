"""Images resource: metadata, streaming download, chunked upload, delete.

Bulk shapes live here too, on the noun they act on: :meth:`Images.upload_from_directory`
walks a local tree and returns a report dataclass rather than raising on a single bad
file, so a partial run is inspectable and retryable.

Upload uses the backend's three-step signed-URL flow (``upload-url`` →
chunked ``PUT`` to storage → ``register``) rather than the convenience
``POST /upload`` endpoint. The three-step path:

- Sends bytes directly to object storage on a separate host, never relayed
  through the Pictograph API (cheaper, faster, and bypasses the 10 MB
  request-body limit).
- Lets us stream chunks with a progress callback.
- Yields the same final result (a registered :class:`Image`) as the
  one-step path - ``register`` returns the full canonical image, so no
  follow-up metadata fetch is needed.

Image dimensions are extracted client-side via Pillow when possible and
sent to ``register`` so the backend doesn't have to re-decode the bytes.
A missing or undecodable file falls through with ``width=None, height=None``
(the backend tolerates this).
"""

from __future__ import annotations

import contextlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

try:
    from PIL import (
        Image as _PILImage,
        ImageOps as _PIL_ImageOps,
        UnidentifiedImageError as _UnidentifiedImageError,
    )

    _PIL_AVAILABLE = True
except ImportError:  # pragma: no cover - Pillow is a base dep, but degrade if absent
    _PIL_AVAILABLE = False

from pictograph._http.pagination import CursorPager
from pictograph._http.streaming import DEFAULT_CHUNK_SIZE
from pictograph.exceptions import (
    ApiError,
    ConflictError,
    NotFoundError,
    PictographError,
)
from pictograph.models.image import (
    BulkCaptionResult,
    BulkTagResult,
    CaptionFailure,
    Image,
    ImageSplit,
    ImageStatus,
)
from pictograph.resources import _resolve
from pictograph.resources._base import Resource

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pictograph.models.annotation import Annotation


_API_PATH = "/api/v1/developer/images"


def _image_route(dataset: str, segment: str, suffix: str = "") -> str:
    """`/images/{dataset}/{directory}/{filename}[/suffix]`.

    The per-image routes fold the directory into a trailing `:path` segment.
    These call sites used to resolve the filename to a UUID and request
    `/images/{uuid}`, which serves GET only - so delete, review and set_split
    were hitting a route that does not accept their verb at all.
    """
    return f"{_API_PATH}/{quote(dataset, safe='')}/{quote(segment, safe='/')}{suffix}"


# Filename suffix → MIME type. Backend accepts anything image/*; an unknown
# suffix falls back to a generic binary type and the backend will reject it,
# which is the right behaviour (don't silently pretend a .txt is an image).
_CONTENT_TYPE_BY_SUFFIX: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
    ".heic": "image/heic",
    ".heif": "image/heif",
}


class BulkUploadFailure(BaseModel):
    """One file that couldn't be registered in a :meth:`Images.bulk_upload` call
    (e.g. a filename that already exists in the target directory)."""

    model_config = ConfigDict(frozen=True)

    filename: str
    error: str
    directory_path: str = "/"


class BulkUploadResult(BaseModel):
    """Outcome of :meth:`Images.bulk_upload`.

    Attributes:
        succeeded: One full :class:`Image` per file that was uploaded AND
            registered (the backend returns the canonical image shape on
            register - no re-fetch needed).
        failed: One :class:`BulkUploadFailure` per file the backend declined: a
            name the folder already holds (live or archived) or repeats in the call
            is refused BEFORE its upload, so nothing is written over the image that
            holds it; any other decline comes from the register step.
    """

    model_config = ConfigDict(frozen=True)

    succeeded: list[Image]
    failed: list[BulkUploadFailure]

    @property
    def count(self) -> int:
        """Number of files successfully uploaded + registered."""
        return len(self.succeeded)


def _bulk_tag_body(
    dataset: str,
    images: Sequence[str],
    tags: Sequence[str],
    add: bool,
    create_classes: bool,
) -> dict[str, Any]:
    """The ``bulk-tag`` body, shared by the async twin. ``create_classes`` is sent only when
    asked, so a plain call's request is exactly what it always was."""
    if create_classes and not add:
        raise ValueError(
            "create_classes=True adds tag classes for tags being added, and does not apply "
            "with add=False."
        )
    body: dict[str, Any] = {
        "dataset": dataset,
        "images": list(images),
        "tags": list(tags),
        "add": add,
    }
    if create_classes:
        body["create_classes"] = True
    return body


#: Captions in one ``bulk-caption`` request (the server's own limit); more go in several.
_CAPTIONS_PER_REQUEST = 1000

CaptionReplace = Literal["all", "model", "none"]
"""Which captions already there :meth:`Images.bulk_caption` may replace: every one (``"all"``),
only those a model wrote (``"model"``), or none, so only images without one get one."""


def _bulk_caption_bodies(
    dataset: str,
    captions: Mapping[str, str | None],
    confidences: Mapping[str, float] | None,
    replace: str,
) -> list[dict[str, Any]]:
    """The ``bulk-caption`` requests, shared by the async twin."""
    unknown = sorted(set(confidences or {}) - set(captions))
    if unknown:
        raise ValueError(f"confidences names an image captions does not: {unknown[0]!r}")
    entries: list[dict[str, Any]] = [
        {
            "image": image,
            "caption": caption,
            **(
                {"caption_confidence": confidences[image]}
                if confidences and image in confidences
                else {}
            ),
        }
        for image, caption in captions.items()
    ]
    return [
        {
            "dataset": dataset,
            "captions": entries[at : at + _CAPTIONS_PER_REQUEST],
            "replace": replace,
        }
        for at in range(0, len(entries), _CAPTIONS_PER_REQUEST)
    ]


def _bulk_caption_result(answers: Sequence[Mapping[str, Any]]) -> BulkCaptionResult:
    """One result for every request of a call."""
    parts = [BulkCaptionResult.model_validate(answer.get("data", answer)) for answer in answers]
    failed: list[CaptionFailure] = [f for part in parts for f in part.failed]
    return BulkCaptionResult(
        processed=sum(part.processed for part in parts),
        kept=sum(part.kept for part in parts),
        failed=failed,
    )


def _bulk_register_annotations(
    annotations: Sequence[Sequence[Annotation]] | None, n_files: int
) -> list[list[dict[str, Any]]] | None:
    """Each file's annotations in the canonical wire shape, for ``bulk-register``.

    One list per file, in ``file_paths`` order (an empty list for a file with
    none). The dump is the same one :meth:`Annotations.save` sends.
    """
    if annotations is None:
        return None
    if len(annotations) != n_files:
        raise ValueError(
            f"annotations has {len(annotations)} entries for {n_files} files: pass one "
            "list per file, in file_paths order (an empty list for a file with none)."
        )
    return [[a.model_dump(mode="json", exclude_none=True) for a in anns] for anns in annotations]


def _bulk_register_body(
    dataset: str,
    metas: Sequence[Mapping[str, Any]],
    directory_path: str,
    dumped: list[list[dict[str, Any]]] | None,
    embed: bool,
) -> dict[str, Any]:
    """The ``bulk-register`` body. ``annotations`` and ``embed`` are sent only when
    used, so a plain upload's request is exactly what it always was."""
    images: list[dict[str, Any]] = []
    for i, m in enumerate(metas):
        item: dict[str, Any] = {
            "filename": m["filename"],
            "directory": directory_path,
            "file_size": m["file_size"],
            "content_type": m["content_type"],
            "width": m["width"],
            "height": m["height"],
        }
        if dumped is not None:
            item["annotations"] = dumped[i]
        if m.get("caption"):
            item["caption"] = m["caption"]
        images.append(item)
    body: dict[str, Any] = {"dataset": dataset, "images": images}
    if not embed:
        body["embed"] = False
    return body


def _bulk_upload_metas(
    file_paths: Sequence[str | Path], captions: Sequence[str | None] | None = None
) -> list[dict[str, Any]]:
    """Each file's upload metadata, every file validated before anything is sent. A file's caption
    travels with it, so one whose upload is refused takes its caption along."""
    paths = [Path(p).expanduser() for p in file_paths]
    if not paths:
        raise ValueError("file_paths must contain at least one file.")
    if captions is not None and len(captions) != len(paths):
        raise ValueError(
            f"captions has {len(captions)} entries for {len(paths)} files: pass one per file, "
            "in file_paths order (None for a file without one)."
        )
    metas: list[dict[str, Any]] = []
    for at, path in enumerate(paths):
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        content_type = _infer_content_type(path.name)
        if content_type == "application/octet-stream":
            raise ValueError(
                f"Could not infer image MIME type from filename '{path.name}'. "
                f"Rename the file with an image extension (e.g. .jpg/.png)."
            )
        width, height = _safe_image_dimensions(path)
        metas.append(
            {
                "path": path,
                "filename": path.name,
                "content_type": content_type,
                "file_size": path.stat().st_size,
                "width": width,
                "height": height,
                "caption": captions[at] if captions is not None else None,
            }
        )
    return metas


def _bulk_upload_url_body(
    dataset: str, metas: Sequence[Mapping[str, Any]], directory_path: str
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "images": [
            {
                "filename": m["filename"],
                "directory": directory_path,
                "content_type": m["content_type"],
            }
            for m in metas
        ],
    }


@dataclass(frozen=True)
class _BulkUploadPlan:
    """What ``bulk-upload-url`` answered, split into the files to upload and the
    files it refused (a name the folder already holds, live or archived, or one the
    call repeats): those get no URL, so nothing is written over the image holding
    the name, and they are reported failed without an upload or a register."""

    metas: list[dict[str, Any]]
    urls: list[str]
    dumped: list[list[dict[str, Any]]] | None
    refused: list[BulkUploadFailure]


def _bulk_upload_plan(
    metas: Sequence[dict[str, Any]],
    upload_urls: Sequence[Mapping[str, Any]],
    dumped: list[list[dict[str, Any]]] | None,
    directory_path: str,
) -> _BulkUploadPlan:
    if len(upload_urls) != len(metas):
        raise ApiError(
            f"bulk-upload-url answered {len(upload_urls)} upload URLs for {len(metas)} files; "
            "nothing was uploaded."
        )
    plan = _BulkUploadPlan(metas=[], urls=[], dumped=None if dumped is None else [], refused=[])
    for i, (meta, entry) in enumerate(zip(metas, upload_urls, strict=True)):
        url = entry.get("upload_url")
        if not url:
            plan.refused.append(
                BulkUploadFailure(
                    filename=str(entry.get("filename") or meta["filename"]),
                    error=str(entry.get("error") or "refused"),
                    directory_path=str(entry.get("directory_path") or directory_path),
                )
            )
            continue
        plan.metas.append(meta)
        plan.urls.append(str(url))
        if plan.dumped is not None and dumped is not None:
            plan.dumped.append(dumped[i])
    return plan


def _bulk_upload_failures(
    result: Mapping[str, Any], plan: _BulkUploadPlan, directory_path: str
) -> list[BulkUploadFailure]:
    """Every file the call did not register: refused before upload, then declined
    at register, in that order."""
    return plan.refused + [
        BulkUploadFailure(
            filename=f["filename"],
            error=str(f.get("error", "")),
            directory_path=f.get("directory_path", directory_path),
        )
        for f in result.get("failed", [])
    ]


def _check_registered_annotations(
    succeeded: Sequence[Image],
    metas: Sequence[Mapping[str, Any]],
    dumped: list[list[dict[str, Any]]] | None,
) -> None:
    """Fail loudly if the server registered images without the annotations sent.

    A server that predates annotations on ``bulk-register`` ignores the field and
    answers success; every registered image then reports a count of 0.
    """
    if dumped is None:
        return
    expected = {m["filename"]: len(d) for m, d in zip(metas, dumped, strict=True)}
    wrong = [
        im.filename
        for im in succeeded
        if im.filename in expected and im.annotation_count != expected[im.filename]
    ]
    if wrong:
        raise ApiError(
            f"{len(wrong)} image(s) were registered without the annotations sent "
            f"(e.g. {wrong[0]!r}): this server does not take annotations on "
            "bulk-register. The images ARE registered; save their annotations with "
            "client.annotations.bulk_save."
        )


# ───────────── directory upload ─────────────

#: Default concurrency for :meth:`Images.upload_from_directory`. Higher values risk
#: tripping the per-org rate limit.
_DEFAULT_FOLDER_WORKERS = 8

#: Suffixes :meth:`Images.upload_from_directory` treats as images. Anything else in
#: the walked tree is ignored rather than uploaded and rejected.
_IMAGE_EXTS = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".heic"}
)


class UploadFailure(BaseModel):
    """One file that failed to upload in :meth:`Images.upload_from_directory`."""

    model_config = ConfigDict(frozen=True)

    path: Path
    reason: str


class UploadReport(BaseModel):
    """Outcome of an :meth:`Images.upload_from_directory` call.

    ``success`` is ``True`` only when every supported file landed. Inspect
    ``failures`` to retry the subset - a partial upload does not raise.
    """

    dataset_name: str
    images_attempted: int = 0
    images_uploaded: int = 0
    images_skipped: int = 0
    failures: list[UploadFailure] = Field(default_factory=list)

    @property
    def success(self) -> bool:
        return not self.failures and self.images_uploaded > 0


def virtual_directory_for(
    relative: Path,
    *,
    organize_by_class: bool,
    preserve_structure: bool,
) -> str:
    """Destination ``virtual_directory_path`` for a file at ``relative`` within the root.

    The single source of truth for directory layout, shared by
    :meth:`Images.upload_from_directory` and its async twin so the two can't drift.

    * ``preserve_structure`` - recreate the FULL directory chain
      (``cars/red/x.jpg`` -> ``/cars/red``). Wins over ``organize_by_class``.
    * ``organize_by_class`` - first level only (``cars/red/x.jpg`` -> ``/cars``), for
      ImageFolder-style datasets where the top directory *is* the class.
    * neither - everything at the root.

    Returns the canonical form the API stores: ``"/"`` or ``"/a/b"``.
    """
    parts = relative.parts[:-1]  # drop the filename
    if not parts:
        return "/"
    if preserve_structure:
        return "/" + "/".join(parts)
    if organize_by_class:
        return "/" + parts[0]
    return "/"


def _assign_splits_body(
    dataset: str,
    train: int | None,
    val: int | None,
    test: int | None,
    seed: int,
    mode: str,
) -> dict[str, Any]:
    """The ``assign-splits`` body: a weight left out is not sent, so the server takes the
    dataset's saved split percentage for it (else 70/20/10). Shared by the async twin."""
    body: dict[str, Any] = {"dataset": dataset, "seed": seed, "mode": mode}
    for key, weight in (("train", train), ("val", val), ("test", test)):
        if weight is not None:
            body[key] = weight
    return body


class Images(Resource):
    """Operations on individual images within a dataset."""

    # ───────────── list / iter ─────────────

    def list(
        self,
        dataset: str,
        *,
        directory: str | None = None,
        filename: str | None = None,
        status: ImageStatus | None = None,
        split: ImageSplit | None = None,
        include_archived: bool = False,
        min_confidence_lt: float | None = None,
        captioned: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Image]:
        """A single page of a dataset's images, newest first.

        For full enumeration prefer :meth:`iter`, which auto-pages.

        Args:
            dataset: Dataset name or id.
            directory: Restrict to one virtual directory (e.g. ``"/train"``).
                ``None`` (default) lists images across every directory.
            status: Restrict to one annotation stage (``"new"`` / ``"annotate"``
                / ``"review"`` / ``"complete"``). ``None`` lists all stages.
            split: Filter to one dataset split (``"train"`` / ``"val"`` /
                ``"test"``). ``None`` (default) lists all splits. Pull a training
                set with ``list("road-signs", split="train")``.
            include_archived: Include soft-deleted (archived) images. Defaults
                to ``False`` - the same set the app's Data tab shows.
            min_confidence_lt: Active-learning filter - keep only images whose
                ``min_confidence`` is below this (0..1). ``None`` (default) applies no
                confidence filter. This pages the model-uncertainty review queue, e.g.
                ``list("road-signs", min_confidence_lt=0.9)``.
            captioned: ``True`` keeps the images with a caption, ``False`` those without
                one. ``None`` (default) lists both.
            limit: Page size (backend cap: 1000).
            offset: Pagination offset.

        Returns:
            Up to ``limit`` :class:`Image` objects. Fewer than ``limit`` means
            the last page.
        """
        response = self._transport.request(
            "GET",
            f"{_API_PATH}/",
            params=_list_params(
                dataset,
                directory,
                status,
                include_archived,
                limit,
                offset,
                min_confidence_lt,
                split,
                filename=filename,
                captioned=captioned,
            ),
        )
        return self._parse_list(Image, response.get("data", []))

    def iter(
        self,
        dataset: str,
        *,
        directory: str | None = None,
        filename: str | None = None,
        status: ImageStatus | None = None,
        split: ImageSplit | None = None,
        include_archived: bool = False,
        min_confidence_lt: float | None = None,
        captioned: bool | None = None,
        page_size: int = 100,
        max_total: int | None = None,
    ) -> CursorPager[Image]:
        """Auto-paging iterator over every image in a dataset, newest first.

        Returns a :class:`CursorPager` - iterate it directly, materialise with
        ``.all()``, or peek the first match with ``.first()``. The iterator pages by
        cursor, so a page costs the same at any depth of a large dataset::

            for img in client.images.iter("road-signs", directory="/train"):
                print(img.filename, img.annotation_count)

        Filters mirror :meth:`list`.

        Args:
            dataset: Dataset name or id.
            directory: Restrict to one virtual directory; ``None`` iterates all.
            status: Restrict to one annotation stage; ``None`` iterates all.
            include_archived: Include archived images (default ``False``).
            min_confidence_lt: Active-learning filter - iterate only images whose
                ``min_confidence`` is below this (0..1); ``None`` iterates all.
            captioned: Iterate only images with (``True``) or without (``False``) a caption.
            page_size: Items fetched per backend round-trip (backend cap: 1000).
            max_total: Stop after this many items, even mid-page. ``None``
                yields every match.
        """

        def fetch(cursor: str | None, limit: int) -> Mapping[str, Any]:
            return cast(
                "Mapping[str, Any]",
                self._transport.request(
                    "GET",
                    f"{_API_PATH}/",
                    params=_list_params(
                        dataset,
                        directory,
                        status,
                        include_archived,
                        limit,
                        None,
                        min_confidence_lt,
                        split,
                        filename=filename,
                        cursor=cursor,
                        captioned=captioned,
                    ),
                ),
            )

        return CursorPager(
            fetch,
            items_key="data",
            page_size=page_size,
            max_total=max_total,
            parse_item=lambda raw: self._parse(Image, raw),
        )

    # ───────────── metadata ─────────────

    def get(self, dataset: str, image: str) -> Image:
        """Fetch metadata for a single image.

        ``image`` is the image's path in the dataset: its filename, preceded by its
        directory when it is not at the root (``"val/x.jpg"``).

        For the actual annotations on the image, use :meth:`Annotations.get` - the SDK
        exposes annotations as a separate resource so the data ownership boundary stays
        clean. The image's tags (whole-image labels, :meth:`bulk_tag`) are on the
        returned image's ``tags``; ``annotation_count`` does not count them.

        Raises:
            NotFoundError: no image at that path. A bare filename that is not at the
                root but is in a directory is answered with the path to use.
        """
        segment = _resolve.image_path(image)
        response = self._transport.request("GET", _image_route(dataset, segment, "/metadata"))
        return self._parse(Image, response.get("data", response))

    # ───────────── download ─────────────

    def download(
        self,
        dataset: str,
        image: str,
        *,
        output_path: str | Path,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> Path:
        """Stream image bytes to ``output_path``; return the path.

        Parent directories are created if missing. Bytes land in a sibling
        ``<name>.part`` file first and are renamed atomically onto
        ``output_path`` only after the transfer completes - a 404 / 5xx /
        network failure mid-download leaves no partial file at the
        destination, so retries are safe with the same call.

        ``image`` is the image's path in the dataset: its filename, preceded by its
        directory when it is not at the root (``"val/x.jpg"``).
        """
        segment = _resolve.image_path(image)
        out = Path(output_path).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part")
        try:
            with tmp.open("wb") as fh:
                for chunk in self._transport.stream_bytes(
                    "GET",
                    _image_route(dataset, segment),
                ):
                    fh.write(chunk)
                    _ = chunk_size  # forward-compat hint; httpx default chunking
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise
        tmp.replace(out)
        return out

    def download_bundle(
        self,
        dataset: str,
        image: str,
        *,
        output_path: str | Path,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> Path:
        """Stream one image's DATA BUNDLE to ``output_path``; return the path.

        The bundle is a zip carrying the original image bytes, its depth map
        (when one has been generated), its annotations as Pictograph JSON, and a
        ``manifest.json`` naming exactly what is and is not inside - the same
        archive the annotation editor's "Image data" button hands over, byte for
        byte, because both are assembled by one server-side builder.

        A missing depth map is not an error: the zip still arrives and the
        manifest records the omission and why.

        Same atomic-write discipline as :meth:`download` - bytes land in a
        sibling ``<name>.part`` and are renamed onto ``output_path`` only once
        the transfer completes, so a failure mid-download leaves no partial zip
        and retrying with the same call is safe.

        ``image`` is the image's path in the dataset: its filename, preceded by its
        directory when it is not at the root (``"val/x.jpg"``).
        """
        segment = _resolve.image_path(image)
        out = Path(output_path).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part")
        try:
            with tmp.open("wb") as fh:
                for chunk in self._transport.stream_bytes(
                    "GET",
                    _image_route(dataset, segment, "/data-bundle"),
                ):
                    fh.write(chunk)
                    _ = chunk_size  # forward-compat hint; httpx default chunking
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise
        tmp.replace(out)
        return out

    # ───────────── upload ─────────────

    def upload(
        self,
        dataset: str,
        *,
        file_path: str | Path,
        directory: str = "/",
        filename: str | None = None,
        content_type: str | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> Image:
        """Upload an image to a dataset via the three-step signed-URL flow.

        Args:
            dataset: Dataset name or id.
            file_path: Local file to upload. Read in chunks; never loaded
                fully into memory.
            directory: Virtual directory within the dataset (created if
                missing). Defaults to root (``"/"``).
            filename: Override the destination filename. Defaults to the
                local file's basename.
            content_type: Override the inferred MIME type. Defaults to a
                lookup by file extension (``.jpg`` → ``image/jpeg``, etc).
            progress: Optional ``(bytes_sent, total_bytes)`` callback fired
                during the upload phase.

        Returns:
            The newly-registered :class:`Image`.

        Raises:
            FileNotFoundError: ``file_path`` does not exist.
            ValueError: ``content_type`` cannot be inferred and was not given.
            ApiError / NetworkError: Per-step backend or transport failures.
        """
        path = Path(file_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")

        resolved_filename = filename or path.name
        resolved_content_type = content_type or _infer_content_type(resolved_filename)
        if resolved_content_type == "application/octet-stream":
            raise ValueError(
                f"Could not infer image MIME type from filename '{resolved_filename}'. "
                f"Pass content_type=... explicitly (e.g. 'image/jpeg')."
            )

        file_size = path.stat().st_size
        width, height = _safe_image_dimensions(path)

        # Step 1 - request a signed upload URL.
        url_response = self._transport.request(
            "POST",
            f"{_API_PATH}/upload-url",
            json={
                "dataset": dataset,
                "filename": resolved_filename,
                "directory": directory,
                "content_type": resolved_content_type,
            },
        )

        # Step 2 - PUT bytes to object storage in chunks (no SDK auth on this URL).
        self._transport.upload_external(
            url_response["data"]["upload_url"],
            path,
            content_type=resolved_content_type,
            progress=progress,
        )

        # Step 3 - register the uploaded blob in the database (JSON body, the
        # same field names step 1 used; the server re-derives storage paths).
        register_response = self._transport.request(
            "POST",
            f"{_API_PATH}/register",
            json={
                "dataset": dataset,
                "filename": resolved_filename,
                "directory": directory,
                "file_size": file_size,
                "content_type": resolved_content_type,
                "width": width,
                "height": height,
            },
        )

        # Register returns the full canonical image - no re-fetch round-trip.
        return self._parse(Image, register_response["data"])

    def bulk_upload(
        self,
        dataset: str,
        *,
        file_paths: Sequence[str | Path],
        directory: str = "/",
        max_workers: int = _DEFAULT_FOLDER_WORKERS,
        progress: Callable[[int, int], None] | None = None,
        annotations: Sequence[Sequence[Annotation]] | None = None,
        captions: Sequence[str | None] | None = None,
        embed: bool = True,
    ) -> BulkUploadResult:
        """Upload many images to one directory with two server round-trips, not N.

        Orchestrates the bulk three-step flow: one ``bulk-upload-url`` call for
        all files, a per-file PUT to storage, then one ``bulk-register`` call. Far
        fewer API round-trips than N :meth:`upload` calls (and it spawns the
        SigLIP2 embedding/auto-tag pass once for the whole batch). Up to 500
        files per call.

        Read ``succeeded`` for the registered images (each a full
        :class:`Image` - the backend returns the canonical shape on register)
        and ``failed`` for any the backend declined. A name the directory already
        holds (live or archived) or that the call repeats is declined before its
        upload, so an existing image's file is never overwritten.

        Args:
            dataset: Dataset name or id.
            file_paths: Local image files (all land in ``directory``). Each is
                read in chunks; never fully loaded into memory.
            directory: Virtual directory within the dataset (created if missing).
            progress: Optional ``(bytes_sent, total_bytes)`` callback, fired
                per file during its upload PUT.
            annotations: Optional: each file's annotations, one list per file in
                ``file_paths`` order. They are written in the SAME insert that
                registers the image (one write per image, instead of a register and
                then :meth:`Annotations.bulk_save`), which halves the database work
                of an import.
            captions: Optional: the text in each file's image, one per file in
                ``file_paths`` order (``None`` for a file without one), written in the
                same insert.
            embed: ``False`` registers the images without starting the SigLIP
                embedding / auto-tag pass; run it later, at your own pace, with
                :meth:`Datasets.backfill_embeddings`. For large imports.

        Returns:
            :class:`BulkUploadResult` (``succeeded`` / ``failed`` / ``count``).

        Raises:
            FileNotFoundError: A path doesn't exist.
            ValueError: ``file_paths`` is empty, a file's MIME type can't be
                inferred from its name, or ``annotations`` is not one list per file.
            ApiError / NetworkError: A backend or upload-PUT failure. A PUT failure
                aborts the batch (already-PUT blobs are left unregistered). Also
                raised when a server registered the images WITHOUT the annotations
                sent (one that predates them on ``bulk-register``), or answered a
                different number of upload URLs than files.
        """
        metas = _bulk_upload_metas(file_paths, captions)
        dumped = _bulk_register_annotations(annotations, len(metas))

        # Step 1 - one signed-URL request for the whole batch. The backend
        # preserves request order, so we match by index (robust to server-side
        # filename sanitisation, which the matching-by-name approach is not). A
        # name it refuses gets no URL and is reported, never uploaded.
        url_response = self._transport.request(
            "POST",
            f"{_API_PATH}/bulk-upload-url",
            json=_bulk_upload_url_body(dataset, metas, directory),
        )
        plan = _bulk_upload_plan(
            metas, url_response["data"].get("upload_urls", []), dumped, directory
        )
        if not plan.metas:
            return BulkUploadResult(succeeded=[], failed=plan.refused)

        # Step 2 - PUT each file's bytes to its signed URL (no SDK auth there).
        # Each PUT is independent and network-bound, so they overlap in a bounded
        # pool (sequential PUTs measured 709ms/image). A failure aborts the batch
        # before anything is registered - the first exception propagates.
        def _put(meta: dict[str, Any], url: str) -> None:
            self._transport.upload_external(
                url, meta["path"], content_type=meta["content_type"], progress=progress
            )

        if max_workers > 1 and len(plan.metas) > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(plan.metas))) as pool:
                for future in [
                    pool.submit(_put, meta, url)
                    for meta, url in zip(plan.metas, plan.urls, strict=True)
                ]:
                    future.result()
        else:
            for meta, url in zip(plan.metas, plan.urls, strict=True):
                _put(meta, url)

        # Step 3 - one register call for the uploaded files. We resend the same
        # filename we sent in step 1, so the backend's identical sanitisation
        # reproduces the same storage path it just minted a URL for.
        register_response = self._transport.request(
            "POST",
            f"{_API_PATH}/bulk-register",
            json=_bulk_register_body(dataset, plan.metas, directory, plan.dumped, embed),
        )
        result = register_response.get("data", register_response)
        succeeded = self._parse_list(Image, result.get("succeeded", []))
        _check_registered_annotations(succeeded, plan.metas, plan.dumped)
        return BulkUploadResult(
            succeeded=succeeded, failed=_bulk_upload_failures(result, plan, directory)
        )

    # ───────────── delete ─────────────

    def delete(self, dataset: str, image: str, *, permanent: bool = False) -> None:
        """Archive (default) or permanently delete an image.

        Archived images survive in the Archive tab and can be restored. A
        ``permanent=True`` delete removes the stored object and the database
        row irreversibly - there is no undo. Requires admin or owner role.

        ``image`` is the image's path in the dataset: its filename, preceded by its
        directory when it is not at the root (``"val/x.jpg"``).
        """
        segment = _resolve.image_path(image)
        params: dict[str, Any] | None = {"permanent": "true"} if permanent else None
        self._transport.request(
            "DELETE",
            _image_route(dataset, segment),
            params=cast("Any", params),
        )

    # ───────────── bulk tagging ─────────────

    def bulk_tag(
        self,
        dataset: str,
        images: Sequence[str],
        *,
        tags: Sequence[str],
        add: bool = True,
        create_classes: bool = False,
    ) -> BulkTagResult:
        """Add or remove tags across many images in ONE server-side call.

        A tag labels a whole image (a classification label); it is stored in the image's
        ``tags``, never in its annotations - ``annotation_count`` and
        :meth:`Annotations.get` do not count it. The op is org-scoped, chunked and
        idempotent: ``add=True`` unions the tags in (re-applying a tag is a no-op),
        ``add=False`` removes them. One request however many images. Member role or higher.

        **Tags and tag classes.** A tag is stored whatever its name, but the app's Tags panel
        lists the dataset's TAG CLASSES (``type="tag"``), each with its count, so a tag no tag
        class is named for is on the image and in every read yet not shown there. When adding,
        the result's ``not_tag_classes`` names such tags; ``create_classes=True`` first adds
        each as a tag class, as the app's Tag picker does. Add one yourself with
        ``pictograph classes add <dataset> <name> --type tag``; list them with
        ``pictograph classes list <dataset> --type tag``.

        These are not the auto-tags (the objects, scenes and attributes the platform reads off
        each image when it is uploaded), which :meth:`Search.by_tag` searches.

        Args:
            dataset: Dataset name or id.
            images: Image ids (an :class:`Image`'s ``id``). An id that is not an image of
                ``dataset`` is reported in ``failed``, not raised.
            tags: Tag names to add or remove.
            add: ``True`` to add the tags (default), ``False`` to remove them.
            create_classes: When adding, first add each tag that is not a tag class of the
                dataset as one, so the app's Tags panel shows it.

        Returns:
            :class:`BulkTagResult` - ``processed``, ``failed`` (each id not tagged, and why),
            ``not_tag_classes`` and ``classes_created``.

        Raises:
            ValueError: ``create_classes=True`` with ``add=False``.
            NotFoundError: ``dataset`` is not in your organization.
        """
        body = _bulk_tag_body(dataset, images, tags, add, create_classes)
        response = self._transport.request("POST", f"{_API_PATH}/bulk-tag", json=body)
        return self._parse(BulkTagResult, response.get("data", response))

    def review(
        self,
        dataset: str,
        image: str,
        *,
        action: Literal["approve", "request_changes"],
        note: str | None = None,
    ) -> ImageStatus:
        """Approve or request changes on an image (the annotation review workflow).

        ``approve`` marks the image ``complete`` and clears any pending review
        note; ``request_changes`` sends it back to ``annotate`` with ``note`` -
        the message the annotator sees in the editor. Enables programmatic QA
        (e.g. auto-approve high-confidence predictions, bounce low-confidence
        ones for a human). Member role or higher.

        Args:
            image: The image's path in the dataset: its filename, preceded by its
                directory when it is not at the root (``"val/x.jpg"``).
            action: ``"approve"`` or ``"request_changes"``.
            note: Optional note surfaced to the annotator on ``request_changes``.

        Returns:
            The image's new status - ``"complete"`` for approve, ``"annotate"``
            for request_changes.
        """
        body: dict[str, Any] = {"action": action}
        if note is not None:
            body["note"] = note
        segment = _resolve.image_path(image)
        response = self._transport.request(
            "POST", _image_route(dataset, segment, "/review"), json=body
        )
        data = response.get("data", response)
        default: ImageStatus = "complete" if action == "approve" else "annotate"
        return cast("ImageStatus", data.get("status", default))

    def set_split(self, dataset: str, image: str, *, split: ImageSplit | None) -> ImageSplit | None:
        """Assign (or clear, ``split=None``) an image's train/val/test dataset split.

        Enables programmatic dataset organization - e.g. deterministically split a
        dataset 80/10/10 for training. Member role or higher. Returns the split
        the image now carries.

        Args:
            image: The image's path in the dataset: its filename, preceded by its
                directory when it is not at the root (``"val/x.jpg"``).
            split: ``"train"`` / ``"val"`` / ``"test"``, or ``None`` to unassign.
        """
        segment = _resolve.image_path(image)
        response = self._transport.request(
            "POST", _image_route(dataset, segment, "/split"), json={"split": split}
        )
        data = response.get("data", response)
        return cast("ImageSplit | None", data.get("split", split))

    def set_caption(self, dataset: str, image: str, *, caption: str | None) -> str | None:
        """Write the text in an image, or clear the caption (``caption=None``).

        A caption is what a text recognition model learns to read: one line of at most 500
        characters. An image has at most one, stored in the image's ``caption``, never in its
        annotations. A line break or a run of spaces becomes one space. Member role or higher.
        Returns the caption the image now carries.

            client.images.set_caption("plates", "train/a.jpg", caption="KA 51-MH 7421")

        Args:
            image: The image's path in the dataset: its filename, preceded by its
                directory when it is not at the root (``"val/x.jpg"``).
            caption: The text in the image, or ``None`` to clear the caption.
        """
        segment = _resolve.image_path(image)
        response = self._transport.request(
            "POST", _image_route(dataset, segment, "/caption"), json={"caption": caption}
        )
        data = response.get("data", response)
        return cast("str | None", data.get("caption"))

    def bulk_caption(
        self,
        dataset: str,
        captions: Mapping[str, str | None],
        *,
        confidences: Mapping[str, float] | None = None,
        replace: CaptionReplace = "all",
    ) -> BulkCaptionResult:
        """Write, replace or clear the captions of many images of a dataset.

            result = client.images.bulk_caption(
                "plates",
                {"train/a.jpg": "KA 51-MH 7421", "train/b.jpg": "DL 8C 1234"},
            )
            print(result.processed, result.failed)

        Member role or higher. Sends 1,000 captions a request.

        Args:
            dataset: Dataset name or id.
            captions: Each image's text, by the image's path in the dataset (or its id);
                ``None`` clears the image's caption.
            confidences: How sure the model was that read each text, 0 to 1, by the same
                path. Leave out for text a person wrote.
            replace: Which captions already there may go: every one (``"all"``), only those
                a model wrote (``"model"``), or none (``"none"``).

        Returns:
            :class:`BulkCaptionResult` - ``processed``, ``kept`` and ``failed`` (each entry
            that names no image of the dataset).

        Raises:
            ValueError: ``confidences`` names an image that ``captions`` does not.
            NotFoundError: ``dataset`` is not in your organization.
        """
        return _bulk_caption_result(
            [
                self._transport.request("POST", f"{_API_PATH}/bulk-caption", json=body)
                for body in _bulk_caption_bodies(dataset, captions, confidences, replace)
            ]
        )

    def assign_splits(
        self,
        dataset: str,
        *,
        train: int | None = None,
        val: int | None = None,
        test: int | None = None,
        seed: int = 42,
        mode: Literal["random", "embedding"] = "random",
    ) -> dict[str, int]:
        """One-click "Rebalance": assign a train/val/test split across the WHOLE
        (non-archived) dataset by ratio.

        The far faster way to organize a dataset than per-image :meth:`set_split`.
        Weights are integer percentages; ``val``/``test`` take their floor and
        ``train`` the remainder, so the counts sum to the total exactly (a ``0``
        weight yields ``0`` images for that bucket, e.g. ``80/20/0``). A weight you
        leave out is the dataset's saved split percentage (chosen in the app's
        split menu), else 70/20/10. The assignment is a deterministic pseudo-random
        shuffle under ``seed``, written in batches of 500 images: a call that fails
        part-way is finished by the same call again. Member role or higher. Pairs
        with :meth:`Exports.create` (``organize_by_split=True``).

        Args:
            dataset: The dataset to rebalance (its name or UUID).
            train: Train weight (%). Omitted: the dataset's saved split (default 70).
            val: Validation weight (%). Omitted: the dataset's saved split (default 20).
            test: Test weight (%). Omitted: the dataset's saved split (default 10).
            seed: Deterministic shuffle seed. Default 42.
            mode: ``"random"`` (default) shuffles the whole dataset once.
                ``"embedding"`` takes the same ratio out of EACH cluster the
                embedding map found, so every visual group of the data is in all
                three splits - a global random split can hand a whole region of the
                distribution to train and leave the evaluation blind to it. Requires
                an embedding map to exist for the dataset; raises
                :class:`~pictograph.exceptions.ConflictError` if none does, rather
                than silently splitting at random.

        Returns:
            The assigned counts, e.g.
            ``{"processed": 100, "train": 70, "val": 20, "test": 10}``. In
            ``"embedding"`` mode also ``clusters`` (how many groups the ratio was
            applied within, the unclustered group included) and ``unclustered``
            (images the map had never seen, split as their own group).

        Example:
            >>> client.images.assign_splits("road-signs", mode="embedding")
            {'processed': 412, 'train': 288, 'val': 82, 'test': 42, 'clusters': 9, 'unclustered': 3}
        """
        response = self._transport.request(
            "POST",
            f"{_API_PATH}/assign-splits",
            json=_assign_splits_body(dataset, train, val, test, seed, mode),
        )
        data = response.get("data", response)
        out = {k: int(data.get(k, 0)) for k in ("processed", "train", "val", "test")}
        # Only present in embedding mode; omitted rather than defaulted to 0, so a
        # caller can tell "no clusters reported" from "zero clusters".
        for extra in ("clusters", "unclustered"):
            if extra in data:
                out[extra] = int(data[extra])
        return out

    # ───────────── directory upload ─────────────

    def upload_from_directory(
        self,
        dataset: str,
        *,
        source_path: str | Path,
        organize_by_class: bool = True,
        preserve_structure: bool = False,
        max_workers: int = _DEFAULT_FOLDER_WORKERS,
        skip_existing: bool = True,
        create_if_missing: bool = True,
        progress: Callable[[int, int, str | None], None] | None = None,
    ) -> UploadReport:
        """Walk ``source_path`` and upload every supported image to ``dataset``.

        The many-files form of :meth:`upload`: it walks a local directory,
        ensures the destination dataset exists, and maps subdirectory names onto
        virtual directories. Partial success does not raise - inspect the report's
        ``failures`` to retry a subset.

        Args:
            dataset: Destination dataset within your org.
            source_path: Local directory to walk. Recursive by default.
            organize_by_class: When ``True`` (default), each first-level
                subdirectory becomes a virtual directory on the destination
                dataset (e.g. ``./images/cars/x.jpg`` lands under ``/cars``).
              **Deeper nesting collapses** - ``./images/cars/red/x.jpg`` also
                lands under ``/cars``. That is intentional for ImageFolder-style
                datasets where the top directory *is* the class; pass
                ``preserve_structure=True`` when you want the whole tree.
                When ``False`` (and ``preserve_structure=False``), all files land
                at root.
            preserve_structure: Recreate the local directory's FULL subdirectory tree on the
                dataset (``./images/cars/red/x.jpg`` -> ``/cars/red``), matching what
                the web app does when you pick or drag a folder. Takes precedence
                over ``organize_by_class``.
            max_workers: Uploads in flight at once (``1`` uploads in turn). Defaults to 8 -
                higher values risk hitting the per-org rate limit.
            skip_existing: When ``True`` (default), conflict errors (image
                with the same filename already exists in the same directory)
                are recorded as ``skipped`` rather than failures.
            create_if_missing: When ``True`` (default), create the dataset
                if it doesn't exist. Pass ``False`` to require the dataset
                to be pre-created (and raise otherwise).
            progress: Optional ``(completed, total, filename)`` callback,
                fired after each file finishes (success or failure).

        Returns:
            :class:`UploadReport` with per-file failure context.

        Raises:
            FileNotFoundError: ``source_path`` doesn't exist or isn't a directory.
            NotFoundError: ``dataset`` missing and ``create_if_missing=False``.

        Example:
            >>> report = client.images.upload_from_directory("road-signs", "./images")
            >>> report.images_uploaded
            412
        """
        from pictograph.resources.datasets import Datasets

        root = Path(source_path).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"Directory not found or not a directory: {root}")

        # Ensure dataset exists; capture the UUID for the per-file upload().
        datasets = Datasets(self._transport)
        try:
            project = datasets.get(dataset)
        except NotFoundError:
            if not create_if_missing:
                raise
            project = datasets.create(dataset)
        # Keep the id: this pre-resolves so the per-file upload() below does not
        # repeat the lookup once per image.
        dataset_id = project.id

        # Discover image files.
        @dataclass(frozen=True)
        class _Task:
            local_path: Path
            virtual_directory_path: str

        tasks: list[_Task] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in _IMAGE_EXTS:
                continue
            virtual = virtual_directory_for(
                path.relative_to(root),
                organize_by_class=organize_by_class,
                preserve_structure=preserve_structure,
            )
            tasks.append(_Task(local_path=path, virtual_directory_path=virtual))

        report = UploadReport(dataset_name=dataset, images_attempted=len(tasks))
        if not tasks:
            return report

        def _upload_one(task: _Task) -> tuple[_Task, str | None, str | None]:
            """Returns (task, status, error). status is "uploaded" / "skipped" / None."""
            try:
                self.upload(
                    dataset=dataset_id,  # a uuid - _resolve passes it straight through
                    file_path=task.local_path,
                    directory=task.virtual_directory_path,
                )
                return task, "uploaded", None
            except ConflictError as e:
                if skip_existing:
                    return task, "skipped", str(e)
                return task, None, f"conflict: {e}"
            except ApiError as e:
                # Backend currently raises 400 (not 409) on duplicate filename in a directory.
                # Treat "already exists" as a conflict for skip_existing purposes so the
                # call stays idempotent across re-runs even before the backend fixes
                # the status code.
                if skip_existing and "already exists" in str(e).lower():
                    return task, "skipped", str(e)
                return task, None, str(e)
            except PictographError as e:
                # Any other SDK-domain error on a single file (NetworkError /
                # RequestTimeoutError from the storage PUT phase, a transient
                # ServerError / RateLimitError, PaymentRequiredError, ...) is recorded
                # as a per-file failure, never an uncaught raise - the report contract
                # is "partial success doesn't raise" (ConflictError / ApiError are
                # handled above). Real Python bugs (not PictographError) still propagate.
                return task, None, str(e)
            except OSError as e:
                return task, None, str(e)

        completed = 0
        if max_workers > 1 and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_upload_one, t) for t in tasks]
                for future in as_completed(futures):
                    task, status, error = future.result()
                    completed += 1
                    if status == "uploaded":
                        report.images_uploaded += 1
                    elif status == "skipped":
                        report.images_skipped += 1
                    else:
                        report.failures.append(
                            UploadFailure(path=task.local_path, reason=error or "unknown")
                        )
                    if progress is not None:
                        progress(completed, len(tasks), task.local_path.name)
        else:
            for task in tasks:
                t, status, error = _upload_one(task)
                completed += 1
                if status == "uploaded":
                    report.images_uploaded += 1
                elif status == "skipped":
                    report.images_skipped += 1
                else:
                    report.failures.append(
                        UploadFailure(path=t.local_path, reason=error or "unknown")
                    )
                if progress is not None:
                    progress(completed, len(tasks), t.local_path.name)

        return report


# ───────────── module-private helpers ─────────────


def _list_params(
    dataset: str,
    directory_path: str | None,
    status: str | None,
    include_archived: bool,
    limit: int,
    offset: int | None,
    min_confidence_lt: float | None = None,
    split: str | None = None,
    filename: str | None = None,
    cursor: str | None = None,
    captioned: bool | None = None,
) -> dict[str, Any]:
    """Query params for the images list endpoint, omitting unset filters.

    ``include_archived`` is sent only when ``True`` (the backend defaults it to
    ``False``), and ``directory_path`` / ``status`` / ``split`` / ``min_confidence_lt``
    are omitted when ``None`` so the backend applies no filter for them.
    """
    # Send the NAME when we have one. The route resolves it server-side,
    # which removes a whole round-trip from every name-addressed call - the SDK
    # used to fetch the dataset just to turn its name into the id it then sent.
    #
    # ONE key, `dataset`, for both forms. This used to pick between `dataset_id`
    # and `dataset_name`; the route now accepts neither, and rejected the request
    # outright with "Unknown query parameter(s)". That broke `images.list` - and
    # with it every method that resolves an image through it.
    params: dict[str, Any] = {"dataset": dataset, "limit": limit}
    # A cursor page and an offset page are two ways in; the route refuses both at once.
    if cursor is not None:
        params["cursor"] = cursor
    elif offset is not None:
        params["offset"] = offset
    if directory_path is not None:
        params["directory"] = directory_path
    if status is not None:
        params["status"] = status
    if split is not None:
        params["split"] = split
    if include_archived:
        params["include_archived"] = "true"
    if min_confidence_lt is not None:
        params["min_confidence_lt"] = min_confidence_lt
    if filename is not None:
        params["filename"] = filename
    if captioned is not None:
        params["captioned"] = "true" if captioned else "false"
    return params


def _infer_content_type(filename: str) -> str:
    """Map a filename suffix to a MIME type.

    Returns ``application/octet-stream`` when the suffix is unrecognised; the
    caller decides whether that's an error (it is, for image upload).
    """
    suffix = Path(filename).suffix.lower()
    return _CONTENT_TYPE_BY_SUFFIX.get(suffix, "application/octet-stream")


def _safe_image_dimensions(path: Path) -> tuple[int | None, int | None]:
    """Extract EXIF-corrected ``(width, height)`` via Pillow without raising.

    Returns ``(None, None)`` when Pillow is not installed, the file is not a
    decodable image, or the dimensions can't be read for any reason. The
    backend tolerates ``None`` and stores ``NULL`` in the column.

    EXIF orientation matters: rotated phone photos store width/height that
    don't match the displayed pixel layout. ImageOps.exif_transpose returns
    the rotated image; reading .size after that gives dims that match every
    downstream consumer (training data-prep, browser <img>, etc.).
    Without this, training pipelines that trust the DB-cached dims fail on
    a dimension mismatch mid-training on rotated images.
    """
    if not _PIL_AVAILABLE:
        return (None, None)
    try:
        with _PILImage.open(path) as img_file:
            # exif_transpose returns a new Image (or None on older PIL);
            # keep the variable typed as the abstract Image to satisfy mypy
            # (ImageFile narrows back to Image on the `or` fallback).
            oriented = _PIL_ImageOps.exif_transpose(img_file) or img_file
            width, height = oriented.size
            return (width, height)
    except (_UnidentifiedImageError, OSError):
        return (None, None)
