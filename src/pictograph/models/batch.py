"""Batch operation Pydantic models - request status + per-failure details.

Returned by every method on :class:`pictograph.resources.batch.Batch`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DuplicateHandling = Literal["rename", "skip", "overwrite"]
"""How copies handle pre-existing filenames in the target directory.

- ``"rename"`` (default): append ``-2``, ``-3``, … to the new filename.
- ``"skip"``: leave the existing image alone, record the source as failed.
- ``"overwrite"``: delete the existing image before inserting the copy."""


class BatchFailure(BaseModel):
    """One image that failed within a batch operation.

    An id that is not an image of the dataset named in the call fails with that reason; when
    the id is an image of ANOTHER dataset of your organization, ``dataset`` and ``path`` say
    where (a copy into another dataset is a new image with a new id, so the source image's id
    misses there).
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    reason: str
    dataset: str | None = Field(
        default=None,
        description=(
            "The dataset the id IS in, when the id is an image of another dataset of your "
            "organization."
        ),
    )
    path: str | None = Field(
        default=None,
        description="The image's path in that dataset: the image's address there.",
    )


class BatchResult(BaseModel):
    """Outcome of a batch operation.

    ``processed`` and ``failed`` partition the input - ``processed`` is the
    count that landed, ``failed`` is the per-image failure list. Inspect
    ``failed`` to retry the subset (or surface to the user).

    On :meth:`~pictograph.resources.batch.Batch.move` and
    :meth:`~pictograph.resources.batch.Batch.copy_to_dataset`, ``renamed`` is how
    many of the images had their filename auto-suffixed ``-{n}`` because a
    same-named image already lived in the target directory - the collision is
    renamed instead of failing. ``0`` for every other operation.

    On :meth:`~pictograph.resources.batch.Batch.delete`, ``operation`` states
    what actually happened: ``"archived"`` (the default - images move to the
    Archive tab, recoverable) or ``"deleted"`` (``permanent=True`` - the stored
    blob is gone, irreversibly). If you meant to hard-delete and see
    ``"archived"``, you forgot ``permanent=True``.
    """

    model_config = ConfigDict(extra="ignore")

    success: bool
    processed: int = Field(ge=0)
    failed: list[BatchFailure] = Field(default_factory=list)
    affected_directories: list[str] = Field(default_factory=list)
    renamed: int = Field(default=0, ge=0)
    operation: str | None = None


class CopyResult(BatchResult):
    """Outcome of :meth:`~pictograph.resources.batch.Batch.copy`.

    ``carried`` names what each copy kept from the source image: ``["tags", "split"]``, plus
    ``"annotations"`` and ``"stage"`` with ``copy_annotations=True``. ``failed`` names each
    requested id that made no copy, with the reason - and, for an id that is an image of another
    dataset of your organization, where that image is.
    """

    carried: list[str] = Field(
        default_factory=list,
        description="What each copy kept from the source image: tags, annotations, split, stage.",
    )


class CopyToDatasetResult(CopyResult):
    """Outcome of :meth:`~pictograph.resources.batch.Batch.copy_to_dataset`.

    ``processed`` is how many images were copied and ``failed`` names each requested id that
    made no copy (not an image of the source dataset), with the reason. ``renamed`` is how
    many copies took a ``-{n}`` suffix because the target folder already had the name;
    ``affected_directories`` is that folder. ``carried`` is always ``annotations``, ``tags``,
    ``split`` and ``stage``. The copies are new images with ids of their own: read them from
    the target dataset (``images.list``), never reuse the source's ids there.

    ``target_dataset`` is the dataset copied into. ``classes_added`` are the classes the copied
    labels use that the target dataset lacked, added there as the source dataset defines them
    (colour, attributes, a keypoint skeleton whose joints the target dataset has) - empty within
    one dataset.
    """

    target_dataset: str
    classes_added: list[str] = Field(default_factory=list)
