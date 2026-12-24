"""What the local UI's Add window lists while connected: the organization's models, and Explore - a search over every public
model and the organization's own - each saying whether it is on this device.

Read only when a person asks, and only while connected (:meth:`LocalHome.require_connected`): offline, nothing is sent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

from pictograph.local import _doctor
from pictograph.local._bundle import MODEL
from pictograph.local._errors import LocalInputError

T = TypeVar("T")

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pictograph.client import Client
    from pictograph.local._bundle import Bundle
    from pictograph.local._store import LocalHome
    from pictograph.models.explore import PublicModel
    from pictograph.models.model import Model

#: What the registry lists, as the page asks for it.
REGISTRY_KINDS = ("models", "explore")
#: A page as the platform answers it (it refuses more than 100), and the most rows the registry reads in all.
PAGE = 100
REGISTRY_LIMIT = 1000


def _paged(read: Callable[[int, int], Sequence[T]]) -> list[T]:
    """Every row a paged list gives (``read(limit, offset)``), a page of PAGE at a time, up to REGISTRY_LIMIT."""
    out: list[T] = []
    while len(out) < REGISTRY_LIMIT:
        page = list(read(PAGE, len(out)))
        out.extend(page)
        if len(page) < PAGE:
            break
    return out[:REGISTRY_LIMIT]


def _here(home: LocalHome) -> dict[str, str]:
    """Each model added for this device, by its platform id: its name here. (One kept for another kind of device, to carry to
    it, is not here to run.)"""
    own = _doctor.device_accelerator()
    return {
        str(m["model_id"]): b.name
        for b in home.bundles(MODEL)
        for m in b.models
        if m.get("model_id") and own in (None, b.accelerator)
    }


def _classes(mapping: dict[str, Any] | None) -> list[str]:
    raw = (mapping or {}).get("classes")
    return [
        str(c.get("name") if isinstance(c, dict) else c)
        for c in (raw if isinstance(raw, list) else [])
    ]


def _poses(training: dict[str, Any] | None) -> dict[str, Any] | None:
    """A pose model's skeletons, by the name each pose is found under."""
    found = (training or {}).get("keypoint_templates")
    return found if isinstance(found, dict) and found else None


def _metrics(found: dict[str, Any] | None) -> dict[str, float]:
    """Its scores: the numbers alone."""
    return {
        k: float(v)
        for k, v in (found or {}).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }


def _row(m: Model | PublicModel) -> dict[str, Any]:
    return {
        "id": m.id,
        "name": m.name,
        "model_type": str(m.model_type),
        "architecture": m.architecture,
        "classes": _classes(m.class_mapping),
        "keypoint_templates": _poses(m.training_config),
        "metrics": _metrics(m.metrics),
        "created_at": m.created_at.isoformat() if m.created_at else None,
    }


def _own(m: Model, here: dict[str, str]) -> dict[str, Any]:
    return {"type": MODEL, "ref": m.name, "organization": None, **_row(m), "local": here.get(m.id)}


def own_models(client: Client) -> list[Model]:
    """The organization's models that are ready to run, newest first."""
    found = _paged(lambda limit, offset: client.models.list(limit=limit, offset=offset))
    return [m for m in found if str(getattr(m.status, "value", m.status)) == "ready"]


def _matches(row: dict[str, Any], search: str) -> bool:
    """Whether a search finds an organization's model: in its name, its architecture, a class or a pose (Explore's own is the
    platform's)."""
    q = search.casefold()
    said = (row["name"], row["architecture"], *row["classes"], *(row["keypoint_templates"] or ()))
    return any(q in str(x or "").casefold() for x in said)


def registry(
    client: Client, home: LocalHome, kind: str, *, search: str | None = None
) -> list[dict[str, Any]]:
    """``models``: the organization's, newest first. ``explore``: every public model ``search`` finds, then the
    organization's own it finds. Each row's ``local`` is what it is called on this device (null: it is not here). A public
    model the organization has a copy of says the copy's name (``copy``), which is what adding it then brings."""
    if kind not in REGISTRY_KINDS:
        raise LocalInputError("The registry lists models or explore.", code="invalid_kind")
    home.require_connected("Reading your organization's models")
    here = _here(home)
    own = own_models(client)
    mine = [_own(m, here) for m in own]
    wanted = (search or "").strip()
    if kind == "models":
        return [r for r in mine if not wanted or _matches(r, wanted)]
    copies = {m.forked_from_model_id: m for m in reversed(own) if m.forked_from_model_id}
    rows: list[dict[str, Any]] = []
    shown: set[str] = set()
    for pm in client.explore.models(search=wanted or None, limit=PAGE):
        org = pm.organization.slug if pm.organization is not None else None
        if not org:
            continue
        copy = copies.get(pm.id)
        if copy is not None:
            shown.add(copy.id)
        mine_already = next(
            (m for m in own if m.id == pm.id), None
        )  # the organization's own public model
        rows.append(
            {
                "type": "public_model",
                "ref": f"{org}/{pm.slug or pm.name}",
                "organization": (pm.organization.name if pm.organization else None) or org,
                **_row(pm),
                "copy": copy.name
                if copy is not None
                else mine_already.name
                if mine_already
                else None,
                "local": here.get(copy.id) if copy is not None else here.get(pm.id),
            }
        )
        shown.add(pm.id)
    return rows + [r for r in mine if r["id"] not in shown and (not wanted or _matches(r, wanted))]


def own_copy(client: Client, organization: str, model: str) -> str:
    """The organization's own copy of a public model, by name: the one it has, else one made now (a taken name is suffixed);
    the model itself when it is the organization's."""
    public = client.explore.model(f"{organization}/{model}")
    for own in own_models(client):
        if public.id in (own.id, own.forked_from_model_id):
            return own.name
    return client.models.fork(organization, model).name


def refresh_target(bundle: Bundle) -> dict[str, Any]:
    """What pulling ``bundle`` again asks the platform for: its source, by name, as the bundle's kind - a model kept as
    a deployment pulls the model again (its effective version) under the bundle's own name. A bundle made on the
    device (the bench's, a workflow built here) has no source and cannot be refreshed."""
    source = bundle.source
    kind, name = source.get("type"), source.get("name")
    if not kind or not name:
        raise LocalInputError(
            f"{bundle.name} was not pulled from the platform: there is nothing to refresh it from.",
            code="no_source",
        )
    return {
        "kind": bundle.kind if kind == MODEL else str(kind),
        "ref": str(name),
        "model": kind == MODEL,
        "name": bundle.name,
        "accelerator": bundle.accelerator,
        "precision": bundle.precision,
    }


__all__ = [
    "PAGE",
    "REGISTRY_KINDS",
    "REGISTRY_LIMIT",
    "own_copy",
    "own_models",
    "refresh_target",
    "registry",
]
