"""Your organization's registry as Pictograph local reads it while connected (the local UI's "Add from your
organization"): its models, deployments and workflows, each with the local bundle made from it, if one is here.

Read only when a person asks, and only while connected (:meth:`LocalHome.require_connected`): offline, nothing is sent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

from pictograph.local._errors import LocalInputError

T = TypeVar("T")

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pictograph.client import Client
    from pictograph.local._bundle import Bundle
    from pictograph.local._store import LocalHome

#: What the registry lists, as the page asks for it: the organization's own, and Explore's public models.
REGISTRY_KINDS = ("models", "deployments", "workflows", "explore")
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


def _local(home: LocalHome) -> dict[tuple[str, str], dict[str, str]]:
    """Each local bundle by what it was made from (``(type, id)``): its kind and local name."""
    out: dict[tuple[str, str], dict[str, str]] = {}
    for bundle in home.bundles():
        source = bundle.source
        if source.get("type") and source.get("id"):
            out[(str(source["type"]), str(source["id"]))] = {
                "kind": bundle.kind,
                "name": bundle.name,
            }
    return out


def registry(
    client: Client, home: LocalHome, kind: str, *, search: str | None = None
) -> list[dict[str, Any]]:
    """The organization's ``kind`` (``models``, ``deployments`` or ``workflows``), newest first as the platform lists
    them, each row's ``local`` the bundle made from it here (``{kind, name}``) or null."""
    if kind not in REGISTRY_KINDS:
        raise LocalInputError(
            "The registry lists models, deployments, workflows or explore.", code="invalid_kind"
        )
    home.require_connected("Reading your organization's registry")
    here = _local(home)
    rows: list[dict[str, Any]] = []
    if kind == "models":
        for m in _paged(lambda limit, offset: client.models.list(limit=limit, offset=offset)):
            rows.append(
                {
                    "type": "model",
                    "id": m.id,
                    "name": m.name,
                    "model_type": str(m.model_type),
                    "architecture": m.architecture,
                    "status": str(m.status),
                    "local": here.get(("model", m.id)),
                }
            )
    elif kind == "deployments":
        for d in _paged(lambda limit, offset: client.deployments.list(limit=limit, offset=offset)):
            rows.append(
                {
                    "type": "deployment",
                    "id": d.id,
                    "name": d.name,
                    "status": str(d.status),
                    "environment": d.environment,
                    "local": here.get(("deployment", d.id)),
                }
            )
    elif kind == "explore":
        # Explore's public models (any organization's): added here by forking one into the organization (its copy
        # references the source's weights: no bytes copied) and pulling the copy - `ref` is `organization/model`
        for pm in client.explore.models(search=search or None, limit=PAGE):
            org = pm.organization.slug if pm.organization is not None else None
            if not org:
                continue
            rows.append(
                {
                    "type": "public_model",
                    "id": pm.id,
                    "name": pm.name,
                    "ref": f"{org}/{pm.slug or pm.name}",
                    "organization": org,
                    "model_type": str(pm.model_type),
                    "architecture": pm.architecture,
                    "status": None,
                    "local": None,
                }
            )
    else:
        for w in client.workflows.list():
            rows.append(
                {
                    "type": "workflow",
                    "id": w.id,
                    "name": w.name,
                    "status": str(w.status),
                    "local": here.get(("workflow", w.id)),
                }
            )
    return rows


def refresh_target(bundle: Bundle) -> dict[str, Any]:
    """What pulling ``bundle`` again asks the platform for: its source, by name, as the bundle's kind - a model kept as
    a deployment pulls the model again (its effective version) under the bundle's own name. A bundle made on the
    machine (the bench's) has no source and cannot be refreshed."""
    source = bundle.source
    kind, name = source.get("type"), source.get("name")
    if not kind or not name:
        raise LocalInputError(
            f"{bundle.name} was not pulled from the platform: there is nothing to refresh it from.",
            code="no_source",
        )
    return {
        "kind": "deployment" if kind == "model" else str(kind),
        "ref": str(name),
        "model": kind == "model",
        "name": bundle.name,
        "accelerator": bundle.accelerator,
        "precision": bundle.precision,
    }


__all__ = ["PAGE", "REGISTRY_KINDS", "REGISTRY_LIMIT", "refresh_target", "registry"]
