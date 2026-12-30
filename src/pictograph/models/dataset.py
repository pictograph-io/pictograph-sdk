"""Dataset Pydantic models - THE typed shape of a Pictograph dataset.

One model per concept: :class:`Dataset` is the single source for the
dataset resource - list rows and detail responses validate against the same
class because the backend serializes both through one serializer. The former
``Project``/``ProjectClass`` models (the same table under a leaked internal
codename) were folded in here for SDK 2.0.

Response models use ``extra="ignore"`` so the SDK is forward-compatible with
backend additions - a new column doesn't break older SDK versions: the column
just isn't surfaced as a typed attribute. Internal storage details (``gcs_path``)
are deliberately not modeled.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from pictograph.models.image import Image

DatasetAnnotationType = Literal["bbox", "box", "polygon", "polyline", "keypoint"]
"""Annotation types supported on a dataset. ``bbox``/``box`` are aliases - the
backend accepts both for legacy frontend compatibility."""


AttributeInputType = Literal["text", "number", "select", "checkbox"]
"""The input control a class-level ontology attribute uses in the app."""


class ClassAttribute(BaseModel):
    """A class-level ONTOLOGY attribute definition.

    Declares an attribute that annotations of the owning class may carry.
    Annotations store the values as a ``{name: value}`` map (exported to
    COCO/CVAT); this model is the *schema* half.
    """

    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=120)
    type: AttributeInputType | str = Field(
        default="text",
        description="Input control: text | number | select | checkbox.",
    )
    values: list[str] | None = Field(
        default=None,
        description="Allowed values for a 'select' attribute.",
    )


class SkeletonJoint(BaseModel):
    """One joint of a keypoint class's template: the joint's own class name, and a
    suggested position on the unit square (where the app places the joint; not a constraint)."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=120)
    x: float = Field(default=0.5, ge=0.0, le=1.0)
    y: float = Field(default=0.5, ge=0.0, le=1.0)


class SkeletonTemplate(BaseModel):
    """A keypoint class's joint template.

    ``nodes`` are the joints, in the canonical order an exported COCO ``[x, y, v]``
    triplet aligns to; ``edges`` connect them as **0-indexed** pairs into ``nodes``
    (COCO's own ``skeleton`` is 1-indexed - that ``+1`` happens once, in the COCO
    export). A keypoint class without one is a standalone landmark class.
    """

    model_config = ConfigDict(extra="ignore")

    nodes: list[SkeletonJoint] = Field(min_length=1)
    edges: list[tuple[int, int]] = Field(default_factory=list)


class DatasetClass(BaseModel):
    """A class definition stored on the dataset's config.

    Every class has a ``color``: one written without a colour is given one from the
    standard class palette (the app's own), so a read always carries the ``color``. On
    writes, supply ``name`` and ``type`` at minimum.

    A ``tag`` class labels whole images. A tag is applied with
    :meth:`~pictograph.resources.images.Images.bulk_tag` (``pictograph images tag``) and
    stored in the image's ``tags`` - never saved as an annotation, which has no ``tag``
    type. The app's Tags panel lists the dataset's tag classes.
    """

    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1, max_length=120)
    type: str | None = Field(
        default=None,
        description=(
            "The annotation type the class is for: bbox, polygon, polyline or keypoint; or "
            "tag, a whole-image label applied with images.bulk_tag."
        ),
    )
    color: str | None = Field(
        default=None,
        description="Hex color, such as '#e6194b'. Omitted on a write, one is assigned from "
        "the class palette.",
    )
    attributes: list[ClassAttribute] | None = Field(
        default=None,
        description="The attributes an annotation of this class may carry.",
    )
    skeleton: SkeletonTemplate | None = Field(
        default=None,
        description="A keypoint class's joint template (nodes and 0-indexed edges).",
    )


# The dataset's `include_images=True` embed and GET /developer/images/ run
# through ONE backend serializer, so ONE model validates both - the
# former separate DatasetImage summary class is now an alias of the full
# :class:`pictograph.models.image.Image` primitive.
DatasetImage = Image


class DatasetSource(BaseModel):
    """Where an imported dataset came from - the dataset's credit line."""

    model_config = ConfigDict(extra="ignore")

    name: str | None = Field(default=None, description="The source dataset's name, e.g. 'A2D2'.")
    url: str | None = Field(default=None, description="Where the original is published.")
    author: str | None = Field(default=None, description="Who made the original.")


class Dataset(BaseModel):
    """A Pictograph dataset - a group of images sharing an annotation config.

    Combines the dataset row + the class config into one surface. Counters
    (``image_count``, ``completed_image_count``, ``archived_image_count``,
    ``total_size``) are denormalized server-side. List rows and detail
    responses share this exact shape (detail may additionally embed
    ``images`` when requested).
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    organization_id: str | None = Field(
        default=None,
        description="The organization that owns the dataset.",
    )
    name: str
    slug: str | None = Field(
        default=None,
        description="The dataset's URL slug: pictograph.io/datasets/<organization>/<slug>.",
    )
    description: str | None = None
    annotation_types: list[str] = Field(default_factory=lambda: ["bbox"])
    classes: list[DatasetClass] = Field(
        default_factory=list,
        description="The dataset's classes; empty until there are any.",
    )
    image_count: int = Field(default=0, ge=0, description="Images, archived ones excluded.")
    completed_image_count: int = Field(
        default=0,
        ge=0,
        description="Images at the complete stage.",
    )
    archived_image_count: int = Field(
        default=0,
        ge=0,
        description="Archived images (restorable).",
    )
    total_size: int = Field(
        default=0,
        ge=0,
        description="Bytes of the dataset's images, archived ones excluded.",
    )
    is_public: bool = Field(default=False, description="Listed on Explore, readable by anyone.")
    #: Dataset-level archive state (hidden from the default list; reversible).
    is_archived: bool = Field(default=False)
    archived_at: datetime | None = None
    storage_class: str = Field(
        default="standard",
        description="Where the dataset's images are stored: standard or coldline (cold storage).",
    )
    license_id: str | None = Field(
        default=None,
        description="The dataset's license, a catalog id such as 'mit' or 'cc-by-4.0' "
        "('custom': the terms are in license_custom_text).",
    )
    license_custom_text: str | None = Field(
        default=None, description="A custom license's terms (on get, not on list rows)."
    )
    readme: str | None = Field(
        default=None, description="The dataset card, in markdown (on get, not on list rows)."
    )
    source: DatasetSource | None = Field(
        default=None,
        description="Where an imported dataset came from (on get, not on list rows).",
    )
    hf_repo: str | None = Field(
        default=None,
        description="The dataset's Hugging Face mirror (e.g. 'pictograph/a2d2') while the "
        "mirror is live (on get, not on list rows).",
    )
    hero_images: list[str] | None = Field(
        default=None,
        description="The paths of the images shown on every card and page of the dataset, in "
        "order; [] = automatic, the best-annotated images (on get, not on list rows).",
    )
    images: list[DatasetImage] | None = Field(
        default=None,
        description="The dataset's images, only from ``datasets.get(..., include_images=True)``.",
    )
    created_at: datetime
    updated_at: datetime | None = None


class DatasetRestoreEstimate(BaseModel):
    """Price quote (integer micro-USD) for restoring a cold dataset.

    The components sum exactly to ``total_micro_usd``. ``early_delete_micro_usd`` covers the remainder of
    cold storage's 90-day minimum storage duration when restoring early.
    """

    model_config = ConfigDict(extra="ignore")

    operation: str = "dataset_restore"
    cold_bytes: int = 0
    cold_image_count: int = 0
    days_in_cold: float = 0.0
    min_storage_days: float = 90.0
    monthly_savings_micro_usd: int = 0
    retrieval_micro_usd: int = 0
    early_delete_micro_usd: int = 0
    operations_micro_usd: int = 0
    total_micro_usd: int = 0


class EmbeddingBackfill(BaseModel):
    """What :meth:`~pictograph.resources.datasets.Datasets.backfill_embeddings` queued.

    ``missing`` counts the dataset's images with no SigLIP embedding (and so no
    auto-tags) when the call was made; ``queued`` were handed to the embedding
    service in that one call; ``remaining`` = ``missing - queued``. The vectors land
    as the service works through the batch, so call again once ``missing`` has
    dropped, never in a tight loop (each call re-reads the same missing images).
    """

    model_config = ConfigDict(extra="ignore")

    queued: int = 0
    missing: int = 0
    remaining: int = 0


class DatasetStorageStatus(BaseModel):
    """Cold-storage state of a dataset (``GET /developer/datasets/{id}/storage``).

    ``storage_class='coldline'`` means the dataset's owned image objects sit
    in cold storage: browsing/annotations keep working, byte-heavy operations
    (uploads, exports, auto-annotation) are paused, and images count at a
    discounted rate toward the org quota. ``restore_estimate`` is present
    only while cold and idle.
    """

    model_config = ConfigDict(extra="ignore")

    storage_class: str = "standard"
    storage_state: str = "idle"
    cold_since: datetime | None = None
    cold_bytes: int = 0
    cold_image_count: int = 0
    storage_job_id: str | None = None
    restore_estimate: DatasetRestoreEstimate | None = None


class DatasetStorageTransition(BaseModel):
    """Acknowledgement that a freeze/restore background job started."""

    model_config = ConfigDict(extra="ignore")

    job_id: str
    storage_state: str
    #: For a restore, the µUSD that WILL be charged when the transition
    #: succeeds - the restore fee is billed on success, not up front, so a
    #: failed or cancelled restore costs nothing. ``None`` for a freeze (free).
    quoted_micro_usd: int | None = None


class DatasetDeleteResult(BaseModel):
    """What ``datasets.delete`` removed."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: str
    name: str
    deleted: bool = True
    images_deleted: int = Field(default=0, description="Images deleted.")
    directories_deleted: int = Field(default=0, description="Directories deleted.")
    files_deleted: int = Field(
        default=0,
        description="Stored files deleted.",
        validation_alias=AliasChoices("files_deleted", "gcs_blobs_deleted"),
    )
    files_kept: int = Field(
        default=0,
        description="Stored files kept because an imported copy of the dataset still uses them.",
        validation_alias=AliasChoices("files_kept", "gcs_blobs_retained_for_forks"),
    )
