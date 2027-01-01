"""Export Pydantic model - represents a generated dataset export.

Returned by every method on the :class:`pictograph.resources.exports.Exports`
resource. Response-side schema (``extra="ignore"``) so backend column
additions don't break callers.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

ExportFormat = Literal[
    "pictograph",
    "darwin",
    "coco",
    "yolo",
    "yolo_obb",
    "yolo_pose",
    "dota",
    "pascal_voc",
    "cvat",
    "labelme",
    "csv",
]
"""Supported export formats. Pin the literal so SDK callers get IDE
autocomplete and the discriminator catches typos at construction time."""

ExportStatus = Literal["pending", "processing", "completed", "failed"]
"""Export lifecycle states reported by the backend."""


class Export(BaseModel):
    """A dataset export - produced asynchronously, downloaded as a ZIP."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: str
    dataset_id: str = Field(validation_alias=AliasChoices("dataset_id", "project_id"))
    dataset_name: str
    name: str
    format: ExportFormat | str
    include_images: bool = False
    class_filter: list[str] | None = Field(
        default=None,
        description="Only these classes' annotations; None for all.",
    )
    status_filter: str | None = Field(
        default=None,
        description="Always None: the stage an export was limited to is not kept.",
    )
    status: ExportStatus | str
    error_message: str | None = Field(
        default=None,
        description="Why the export failed.",
    )
    file_size: int | None = Field(default=None, description="ZIP size in bytes.")
    image_count: int | None = Field(default=None)
    annotation_count: int | None = Field(default=None)
    caption_count: int | None = Field(
        default=None,
        description="How many of the export's images have a caption, the text a text "
        "recognition model learns to read. None for an export made before captions.",
    )
    created_at: datetime
    expires_at: datetime | None = Field(
        default=None,
        description="After this, the ZIP may be deleted.",
    )
    download_url: str | None = Field(
        default=None,
        description="Not filled: ``exports.download`` fetches the ZIP.",
    )
    organization_id: str | None = None
