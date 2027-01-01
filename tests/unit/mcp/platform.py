"""The platform as the tools meet it in a test: every call is checked against the SDK's real signature, a call a test did
not expect fails it, and every answer is one of the SDK's own models - so a tool that names a field no model has fails
here, not in front of an agent."""

from __future__ import annotations

import datetime as dt
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import create_autospec

from PIL import Image as PILImages

from pictograph import Client
from pictograph.exceptions import NotFoundError
from pictograph.models.annotation import BBoxAnnotation
from pictograph.models.common import BoundingBox
from pictograph.models.dataset import Dataset
from pictograph.models.deployment import Deployment, DeploymentQuote
from pictograph.models.export import Export
from pictograph.models.image import Image
from pictograph.models.job import Job
from pictograph.models.model import Model
from pictograph.models.organization import Organization
from pictograph.models.workflow import Workflow

NOW = dt.datetime(2026, 12, 22, 21, 0, tzinfo=dt.timezone.utc)
ORG = "00000000-0000-4000-8000-0000000000aa"
JOB = "1a2b3c4d-0000-4000-8000-000000000001"
_RESOURCES = (
    "alert_channels",
    "annotations",
    "auto_annotate",
    "credits",
    "datasets",
    "deployments",
    "explore",
    "exports",
    "images",
    "jobs",
    "model_evaluations",
    "models",
    "organizations",
    "sam3",
    "search",
    "training",
    "video",
    "workflows",
)


def platform() -> Any:
    """A client that answers what a test tells it to (:func:`answer`), and nothing else."""
    real = Client(api_key="pk_live_" + "x" * 40)
    out = SimpleNamespace()
    for name in _RESOURCES:
        kind = type(getattr(real, name))
        double = create_autospec(kind, instance=True)
        for method in (m for m in dir(kind) if not m.startswith("_")):
            if callable(getattr(kind, method)):
                getattr(double, method).side_effect = _unexpected(f"{name}.{method}")
        setattr(out, name, double)
    real.close()
    answer(out.organizations.me, organization())
    return out


def _unexpected(what: str) -> Any:
    def refuse(*a: Any, **kw: Any) -> Any:
        raise AssertionError(f"{what}{a}{kw} was not expected")

    return refuse


def answer(method: Any, value: Any) -> None:
    """What a call answers: a value, an exception to raise, or a function of the call's own arguments."""
    if isinstance(value, Exception) or callable(value):
        method.side_effect = value
    else:
        method.side_effect = lambda *_a, **_kw: value


def deployed(there: Any, *rows: Deployment) -> None:
    """What is deployed, listed by name as the platform lists it: a deleted one's name is on its row still."""

    def listed(*, name: str | None = None, **_kw: Any) -> list[Deployment]:
        return [row for row in rows if name in (None, row.name)]

    there.deployments.list.side_effect = listed


def missing(*_a: Any, **_kw: Any) -> Any:
    raise NotFoundError("There is nothing by that name.", status_code=404)


# ------------------------------------------------------------------------------------------------------------- answers


def organization(**more: Any) -> Organization:
    row = {
        "id": ORG,
        "name": "Acme",
        "slug": "acme",
        "subscription_tier": "pro",
        "credits_remaining": 0,
        "credits_monthly_allowance": 0,
        "max_users": 5,
        "max_images": 1000,
        "max_storage_bytes": 1,
        "member_count": 1,
        "pending_invite_count": 0,
        "created_at": NOW,
        "updated_at": NOW,
    }
    return Organization.model_validate({**row, **more})


def dataset(name: str = "yard", *classes: str, images: int = 3, **more: Any) -> Dataset:
    row = {
        "id": f"id-{name}",
        "name": name,
        "created_at": NOW,
        "image_count": images,
        "classes": [{"name": c, "type": "bbox", "color": "#ff0000"} for c in classes],
    }
    return Dataset.model_validate({**row, **more})


def image(path: str = "a.jpg", *, annotations: int = 0, status: str = "new", **more: Any) -> Image:
    row = {
        "id": f"id-{path}",
        "filename": Path(path).name,
        "path": path,
        "directory_path": "/",
        "created_at": NOW,
        "status": status,
        "annotation_count": annotations,
        "width": 200,
        "height": 100,
    }
    return Image.model_validate({**row, **more})


def box(name: str, x: float, y: float, w: float, h: float, confidence: float = 1.0) -> Any:
    return BBoxAnnotation(
        name=name, confidence=confidence, bounding_box=BoundingBox(x=x, y=y, w=w, h=h)
    )


def model(name: str = "yard nano", **more: Any) -> Model:
    row = {
        "id": f"id-{name}",
        "organization_id": ORG,
        "name": name,
        "model_type": "object_detection",
        "visibility": "private",
        "status": "ready",
        "created_at": NOW,
        "updated_at": NOW,
    }
    return Model.model_validate({**row, **more})


def deployment(name: str, status: str = "active", **more: Any) -> Deployment:
    row = {
        "id": f"id-{name}",
        "organization_id": ORG,
        "model_id": "id-yard nano",
        "name": name,
        "status": status,
        "min_containers": 0,
        "max_containers": 1,
        "scaledown_window": 60,
    }
    return Deployment.model_validate({**row, **more})


def price(hour: int = 3_990_000) -> DeploymentQuote:
    return DeploymentQuote(
        rate_per_min_micro_usd=hour // 60,
        cost_per_hour_micro_usd=hour,
        cost_per_day_micro_usd=hour * 24,
        scale_to_zero=True,
        billing_note="",
    )


def workflow(
    name: str, graph: dict[str, Any], environment: str = "edge", status: str = "active", **more: Any
) -> Workflow:
    endpoint = {
        "id": f"endpoint-{name}",
        "status": status,
        "environment": environment,
        **more,
    }
    row = {"id": f"id-{name}", "organization_id": ORG, "name": name, "graph": graph}
    return Workflow.model_validate({**row, "endpoint": endpoint})


def export(name: str, of: str = "yard", images: int = 3, status: str = "completed") -> Export:
    row = {
        "id": f"id-{name}",
        "dataset_id": f"id-{of}",
        "dataset_name": of,
        "name": name,
        "format": "pictograph",
        "status": status,
        "created_at": NOW,
        "image_count": images,
    }
    return Export.model_validate(row)


def job(kind: str = "training", status: str = "running", **more: Any) -> Job:
    row = {"id": JOB, "type": kind, "status": status}
    if status in ("queued", "running") and not kind.endswith("_import"):
        row["cancel_path"] = f"/developer/{kind}/{JOB}/cancel"  # an import ends on its own
    return Job.model_validate({**row, **more})


def picture(width: int = 200, height: int = 100, color: str = "#406080") -> bytes:
    out = io.BytesIO()
    PILImages.new("RGB", (width, height), color).save(out, "JPEG")
    return out.getvalue()


def downloads(jpeg: bytes) -> Any:
    """``images.download``: the file written where it was asked for."""

    def download(_dataset: str, _image: str, *, output_path: Any, **_kw: Any) -> Path:
        path = Path(output_path)
        path.write_bytes(jpeg)
        return path

    return download
