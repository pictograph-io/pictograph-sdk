"""Async Batch resource - bulk move / copy / delete / update on images.

Async twin of :class:`pictograph.resources.batch.Batch`. Failures land in
:attr:`BatchResult.failed` per-image; the call doesn't raise on partial failure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pictograph.models.batch import BatchResult, CopyResult, CopyToDatasetResult, DuplicateHandling
from pictograph.resources._base import AsyncResource
from pictograph.resources.batch import _copy_to_dataset_body, _update_body

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from pictograph.models.image import ImageSplit

_API_PATH = "/api/v1/developer/batch/images"


class AsyncBatch(AsyncResource):
    """Bulk image operations on a dataset's virtual filesystem (async)."""

    async def move(
        self,
        dataset: str,
        images: Sequence[str],
        *,
        directory: str = "/",
    ) -> BatchResult:
        """Move images to a different virtual directory (database-only).

        Args:
            dataset: Project name within your org.
            images: Image UUIDs to move (1-10000).
            directory: Destination directory; ``"/"`` for the root.

        Raises:
            NotFoundError: ``dataset`` doesn't exist or no IDs match.
            ForbiddenError: API key lacks member+/admin/owner role.
        """
        body: dict[str, Any] = {
            "dataset": dataset,
            "images": list(images),
            "directory": directory,
        }
        response = await self._transport.request("POST", f"{_API_PATH}/move", json=body)
        return self._parse(BatchResult, response)

    async def copy(
        self,
        dataset: str,
        images: Sequence[str],
        *,
        directory: str = "/",
        duplicate_handling: DuplicateHandling = "rename",
        copy_annotations: bool = False,
    ) -> CopyResult:
        """Copy images to a different virtual directory via a server-side object copy.

        Each copy is a new image that keeps its image's tags and split; its annotations and stage only
        with ``copy_annotations=True`` (:attr:`CopyResult.carried` says which). Async twin of
        :meth:`pictograph.resources.batch.Batch.copy`.

        Args:
            dataset: Project name.
            images: Image UUIDs to copy.
            directory: Destination directory.
            duplicate_handling: Collision policy - ``"rename"`` (default),
                ``"skip"``, or ``"overwrite"``.
            copy_annotations: When ``True``, also copy the annotations and the
                stage. Defaults to ``False`` - copies start at ``new`` with no
                annotations (their tags are copied either way).

        Raises:
            NotFoundError, ForbiddenError as for the sync twin.
        """
        body: dict[str, Any] = {
            "dataset": dataset,
            "images": list(images),
            "directory": directory,
            "duplicate_handling": duplicate_handling,
            "copy_annotations": copy_annotations,
        }
        response = await self._transport.request("POST", f"{_API_PATH}/copy", json=body)
        return self._parse(CopyResult, response)

    async def copy_to_dataset(
        self,
        dataset: str,
        images: Sequence[str],
        *,
        into: str,
        directory: str = "/",
    ) -> CopyToDatasetResult:
        """Copy images into another dataset of your organization - the app's grid Copy/Paste.

        The copies share the stored files and carry their annotations, tags, split and stage;
        a name already in the target folder is renamed ``-{n}``, and the classes their labels
        use that the target dataset lacks are added to it as the source defines them. Async
        twin of :meth:`pictograph.resources.batch.Batch.copy_to_dataset`.

        Args:
            dataset: The dataset the images are in.
            images: Image UUIDs to copy (1-10000).
            into: The dataset to copy into.
            directory: The folder in the target dataset, created if missing;
                ``"/"`` (the default) is its root.

        Raises:
            NotFoundError, ValidationError, ForbiddenError as for the sync twin.
        """
        body = _copy_to_dataset_body(dataset, images, into, directory)
        response = await self._transport.request("POST", f"{_API_PATH}/copy-to-dataset", json=body)
        return self._parse(CopyToDatasetResult, response)

    async def delete(
        self,
        dataset: str,
        images: Sequence[str],
        *,
        permanent: bool = False,
    ) -> BatchResult:
        """Soft-archive (default) or permanently delete images.

        Args:
            dataset: Project name.
            images: Image UUIDs to delete.
            permanent: When ``True``, hard delete (requires admin/owner role).
                Defaults to ``False`` (soft archive).

        Raises:
            NotFoundError: ``dataset`` or no matching images.
            ForbiddenError: ``permanent=True`` without admin/owner role.
        """
        body: dict[str, Any] = {
            "dataset": dataset,
            "images": list(images),
            "permanent": permanent,
        }
        response = await self._transport.request("POST", f"{_API_PATH}/delete", json=body)
        return self._parse(BatchResult, response)

    async def update(
        self,
        dataset: str,
        images: Sequence[str],
        *,
        status: str | None = None,
        display_name: str | None = None,
        is_archived: bool | None = None,
        split: ImageSplit | None = None,
        clear_split: bool = False,
    ) -> BatchResult:
        """Update metadata fields on a batch of images.

        Pass exactly the fields you want to change - ``None`` is omitted.

        Args:
            dataset: Project name.
            images: Image UUIDs to update.
            status: New status - ``"new"``, ``"annotate"``, ``"review"``, ``"complete"``.
            display_name: Display name override.
            is_archived: ``True`` archives, ``False`` restores from Archive.
            split: Assign the images' dataset split - ``"train"``, ``"val"`` or ``"test"``.
            clear_split: ``True`` unassigns the images' split. Not with ``split``.

        Raises:
            NotFoundError: ``dataset`` or no matching images.
            ValidationError: No update fields supplied, or an invalid status or split.
        """
        body = _update_body(
            dataset,
            images,
            status=status,
            display_name=display_name,
            is_archived=is_archived,
            split=split,
            clear_split=clear_split,
        )
        response = await self._transport.request("PATCH", f"{_API_PATH}/update", json=body)
        return self._parse(BatchResult, response)
