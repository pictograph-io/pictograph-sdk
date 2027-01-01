"""TrainingRun Pydantic model - represents a single GPU training job.

Returned by every method on :class:`pictograph.resources.training.Training`.
Response-side schema (``extra="ignore"``) so backend column additions don't
break callers.

Lifecycle states (matches the database CHECK constraint):

============   ====================================================
``status``     Meaning
============   ====================================================
``pending``    Just created, not yet submitted to the training service.
``queued``     Submitted, waiting on a GPU.
``running``    A worker is actively training.
``completed``  Finished successfully - model record is created.
``failed``     Stopped with an error; ``error_message`` is populated.
``cancelled``  User aborted via :meth:`Training.cancel`.
============   ====================================================
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PipelineType = Literal[
    "yolox",
    "semantic_segmentation",
    "classification",
    "rfdetr_detection",
    "rfdetr_segmentation",
    "rfdetr_keypoint",
    "kestrl_detection",
    "kestrl_segmentation",
    "patchcore",
    "efficientad",
    "parseq",
]
"""Training pipeline. Each selects a different server-side trainer. ``kestrl_detection`` and
``kestrl_segmentation`` train KESTRL, Pictograph's own networks; ``patchcore`` and
``efficientad`` train anomaly-detection models (anomalib) on the images carrying the config's
``normal_tag``; ``parseq`` trains a text recognition model on the images' captions, and takes no
classes."""

# "auto" resolves server-side at create time to the cheapest tier the run's planned
# peak memory fits - THE VRAM estimate, fit to the platform's measured runs, with the
# export's crowding - which is also the cheapest run; runs always REPORT a concrete
# tier (the resolution decision is instrumented in config["gpu_autoselect"]).
GpuType = Literal["a10g", "a100", "h100", "auto"]
"""GPU tier. Higher tiers cost more credits per minute (see ``client.credits.estimate``)."""

TrainingStatus = Literal["pending", "queued", "running", "completed", "failed", "cancelled"]


class TrainingRunWarning(BaseModel):
    """Something a training run left out or did for itself, and why.

    ``code`` says what:

    - ``"classes_not_trained"``: classes that are not in the model. Each has a ``reason``:
      ``"no_training_data"`` (nothing this pipeline trains on, anywhere in the export),
      ``"not_in_train_split"`` (only in the validation or test split you assigned) or
      ``"covered"`` (segmentation: every object lies wholly under objects of later classes).
    - ``"objects_covered"``: a segmentation class lost more than a tenth of its objects,
      lying wholly under later classes: ``objects``, ``covered`` and ``under``.
      ``run.metrics["covered_objects"]`` counts every class that lost any.
    - ``"splits_assigned"``: images with no split were given one.
    - ``"augmentation_not_applied"``: a flip would have turned a class into its other side.
    - ``"images_deleted"``: images of the export deleted from the dataset since, not trained on.
    - ``"anomaly_selection"``: which normal images an anomaly model was calibrated on.
    - ``"captions_too_long"``, ``"characters_not_in_training"``, ``"rare_characters"``: what a
      text recognition model will not read, or not surely.
    """

    model_config = ConfigDict(extra="ignore")

    code: str = Field(description='What the warning is about, such as "classes_not_trained".')
    message: str = Field(description="The warning, in words.")
    classes: list[dict[str, Any]] = Field(
        default_factory=list,
        description="The classes the warning names: `name`, `reason` and the numbers.",
    )
    unit: str | None = Field(
        default=None,
        description='What the per-split counts are in: "annotations", "pixels" or "images".',
    )


class TrainingRun(BaseModel):
    """A single training job."""

    model_config = ConfigDict(extra="ignore")

    id: str
    organization_id: str
    name: str
    dataset_id: str | None = Field(default=None, description="The dataset the run trained on.")
    export_id: str | None = Field(default=None, description="The export the run trained on.")
    model_id: str | None = Field(
        default=None, description="The model the run made, once completed."
    )
    pipeline_type: str
    """One of ``PipelineType``, or one the platform has added since this SDK was released."""
    gpu_type: GpuType | str | None = None
    status: TrainingStatus | str
    progress: int = Field(default=0, ge=0, le=100, description="0-100 percent.")
    current_epoch: int = 0
    total_epochs: int | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    eta_seconds: int | None = None
    training_time_seconds: int | None = Field(
        default=None,
        description="Seconds of GPU time the run used, once completed.",
    )
    error_message: str | None = None
    warnings: list[TrainingRunWarning] | None = Field(
        default=None,
        description=(
            "What was left out of the model and why, such as a class the train split "
            "doesn't supervise; None when nothing was."
        ),
    )
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime
    created_by: str | None = None


# ─────────────────────────── the quote (B533 #10) ───────────────────────────


class TrainingClassSupportEntry(BaseModel):
    """One class of a run, counted as the trainer will count that class in this export."""

    model_config = ConfigDict(extra="ignore")

    name: str
    support: int = Field(
        default=0, description="Units (``unit``) of this class across the whole export."
    )
    train: int | None = Field(
        default=None,
        description="Units in the train split - only when the images' assigned split is used.",
    )
    val: int | None = None
    test: int | None = None
    trainable: bool = Field(
        description="Whether the run would train the class (a class the train split does not "
        "supervise is left out of the model, or refused for keypoints)."
    )
    reason: str | None = Field(
        default=None,
        description='When not trainable: "no_training_data" or "not_in_train_split".',
    )


class TrainingEstimateData(BaseModel):
    """What a training estimate read of the export: the images, split as the trainer splits them."""

    model_config = ConfigDict(extra="ignore")

    images: int = Field(description="The export's images that still exist.")
    train_images: int
    val_images: int
    mean_megapixels: float | None = Field(
        default=None,
        description="The images' mean native size; ``None`` when no image's size is recorded.",
    )
    annotations_per_image: float = 0.0
    normal_train_images: int | None = Field(
        default=None, description="For an anomaly run: the normal tag's images the run fits on."
    )


class TrainingClassSupport(BaseModel):
    """How much of each class a run would train on."""

    model_config = ConfigDict(extra="ignore")

    pipeline_type: str
    unit: str = Field(description='"annotations", or "images" for classification.')
    trains_on: str = Field(description="What this pipeline trains on, in words.")
    split: str = Field(
        description='"assigned" (the images\' own train/val/test) or "random" (the trainer '
        "makes one)."
    )
    images: int = Field(default=0, description="The export's images that still exist.")
    export_images: int | None = Field(default=None, description="The images the export names.")
    classes: list[TrainingClassSupportEntry] = Field(default_factory=list)
    untrainable: list[str] = Field(default_factory=list)
    multi_tag_images: int = Field(
        default=0,
        description="Classification: images with more than one selected tag (dropped).",
    )
    dataset: TrainingEstimateData | None = Field(
        default=None, description="The export's data, as read for the run's estimate."
    )


class TrainingQuoteTier(BaseModel):
    """One GPU tier a run can use, priced, and whether the config's predicted peak fits."""

    model_config = ConfigDict(extra="ignore")

    gpu_type: str
    total_mib: int
    fits: bool | None = Field(
        default=None,
        description="``None`` when the pipeline has no memory estimate (YOLOX).",
    )
    planned_mib: int | None = Field(
        default=None,
        description="What the run is planned to need on this tier (the run's estimate x margin x "
        "the allocator's fragmentation, plus the card's overhead); ``None`` without an estimate.",
    )
    micro_usd_per_minute: int


class TrainingQuoteEstimate(BaseModel):
    """The run's estimated time and cost; the charge is the GPU time the run uses.

    Made from the export's images (how many train and validate, their native size, their
    annotations) and the run's settings (epochs, model size, resolution, batch, GPU), fit to
    the platform's completed runs.
    """

    model_config = ConfigDict(extra="ignore")

    minutes: int
    low_minutes: int | None = Field(
        default=None,
        description="Most runs like this one take between ``low_minutes`` and ``high_minutes``.",
    )
    high_minutes: int | None = None
    micro_usd_per_minute: int
    total_micro_usd: int
    basis: str | None = Field(
        default=None,
        description='``"data"``: made from the export\'s images; ``"config"``: they could not be '
        "read and typical data was assumed.",
    )
    dataset: TrainingEstimateData | None = None
    note: str = ""


class TrainingQuoteBalance(BaseModel):
    """The org's spendable balance against what starting a run needs."""

    model_config = ConfigDict(extra="ignore")

    budget_remaining_micro_usd: int
    required_to_start_micro_usd: int
    covers_estimate: bool


class TrainingQuoteBlock(BaseModel):
    """Something that keeps a valid run from starting."""

    model_config = ConfigDict(extra="ignore")

    code: str = Field(description='"insufficient_credits", "forbidden" or "key_without_creator".')
    message: str


class TrainingQuote(BaseModel):
    """A training run, checked and priced without being started (:meth:`Training.quote`).

    The quote runs every check :meth:`Training.create` runs on the same arguments, so a
    quote that comes back describes a run ``create`` would accept - apart from what
    ``blocking`` names. Nothing is written and nothing is charged.
    """

    model_config = ConfigDict(extra="ignore")

    dataset_id: str
    dataset_name: str
    export_id: str
    export_name: str
    image_count: int | None = None
    annotation_count: int | None = None
    pipeline_type: str
    """One of ``PipelineType``, or one the platform has added since this SDK was released."""
    requested_gpu_type: str = Field(description='What was asked for, ``"auto"`` included.')
    gpu_type: str = Field(description="The tier the run would use.")
    fits: bool | None = Field(
        default=None,
        description="Whether the config's predicted peak memory fits ``gpu_type``; "
        "``None`` when the pipeline has no estimate.",
    )
    recommended_gpu_type: str | None = Field(
        default=None, description='What ``gpu_type="auto"`` resolves to for this config.'
    )
    gpu_autoselect: dict[str, Any] | None = Field(
        default=None, description="The auto-select decision behind ``recommended_gpu_type``."
    )
    tiers: list[TrainingQuoteTier] = Field(default_factory=list)
    epochs: int
    classes: list[str] = Field(default_factory=list, description="The classes the run would train.")
    class_support: TrainingClassSupport | None = None
    deleted_images: int | None = Field(
        default=None,
        description="Images the export names that were deleted since the export was taken.",
    )
    estimate: TrainingQuoteEstimate
    balance: TrainingQuoteBalance
    can_start: bool
    blocking: list[TrainingQuoteBlock] = Field(default_factory=list)
    config: dict[str, Any] = Field(
        default_factory=dict, description="The config the run would be stored with."
    )


class AugmentationFrameworkSetting(BaseModel):
    """One of a pipeline's own augmentation settings (``config["augmentation"]["framework"]``)."""

    model_config = ConfigDict(extra="ignore")

    key: str
    default: float
    min: float
    max: float
    label: str = ""
    step: float | None = None


class AugmentationProfile(BaseModel):
    """What one pipeline's ``config["augmentation"]`` takes, and what the pipeline applies by
    default."""

    model_config = ConfigDict(extra="ignore")

    available_ops: list[str] = Field(
        default_factory=list, description="The ops the pipeline takes."
    )
    default_ops: list[dict[str, Any]] = Field(
        default_factory=list, description="The ops the pipeline applies when a run sends none."
    )
    framework: list[AugmentationFrameworkSetting] = Field(
        default_factory=list, description="The pipeline's own settings, with their ranges."
    )
    note: str = ""


class AugmentationProfiles(BaseModel):
    """Every pipeline's training-time augmentation (``training.augmentation_profiles``)."""

    model_config = ConfigDict(extra="ignore")

    profiles: dict[str, AugmentationProfile] = Field(
        default_factory=dict, description="By `pipeline_type`."
    )
