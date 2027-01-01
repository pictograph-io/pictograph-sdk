"""The models on this device: each added once, then ready for any deployment and any workflow made here, offline too.

A model is kept as a deployment is (:mod:`pictograph.local._versions`: ``models/<name>/``, its versions beside each other) -
the platform's own answer for it, its program checked by its SHA-256 - and runs nothing itself. A deployment is made from it
by linking its files, and a workflow's Model block names it by its platform id. Neither asks the platform for anything, and
neither prepares the program again: the engines keep one a model, by its content.

What a deployment or a workflow brought with it when it was pulled counts too: its model is here, so a workflow may use it.
"""

from __future__ import annotations

import datetime as _dt
import shutil
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pictograph.local import _doctor
from pictograph.local._artifacts import link_or_copy_tree
from pictograph.local._bundle import (
    BUNDLE_VERSION,
    KINDS,
    MAX_NAME,
    MODEL,
    Bundle,
    check_name,
    default_name,
    inside,
    write_json,
)
from pictograph.local._compiler import compile_deployment
from pictograph.local._errors import LocalConflictError, LocalNotFoundError
from pictograph.local._versions import Versions, keep_version, staging

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from pictograph.local._store import LocalHome


@dataclass(frozen=True)
class KeptModel:
    """One model on the device: its entry in the manifest of the bundle that holds its files, its ``config.json`` and its
    look. ``added``: it was added as a model, rather than having come with a deployment or a workflow."""

    bundle: Bundle
    entry: dict[str, Any]
    config: dict[str, Any] = field(repr=False)
    look: dict[str, Any] = field(repr=False)

    @property
    def added(self) -> bool:
        return self.bundle.kind == MODEL

    @property
    def id(self) -> str:
        """Its platform id: what a workflow's Model block names it by."""
        return str(self.entry.get("model_id") or "")

    @property
    def name(self) -> str:
        """What it is called here."""
        return self.bundle.name if self.added else str(self.entry.get("name") or self.bundle.name)

    @property
    def source(self) -> dict[str, Any]:
        """Where it came from on the platform: what a refresh of a deployment made of it asks for."""
        if self.added:
            return dict(self.bundle.source)
        return {"type": MODEL, "id": self.id, "name": self.entry.get("name")}

    @property
    def precision(self) -> str:
        return str(self.entry.get("precision") or "fp16")

    @property
    def sha256(self) -> str:
        return str(self.entry.get("sha256") or "").lower()

    @property
    def folder(self) -> Path:
        """Its program's folder, inside the bundle that holds it."""
        return inside(self.bundle.dir, str(self.entry.get("dir") or ""))

    def for_compiler(self) -> dict[str, Any]:
        """What the workflow compiler reads of it (:mod:`pictograph.local._compiler`)."""
        return {
            "entry": {**self.entry, "name": self.name},
            "config": self.config,
            "look": self.look,
        }


def _held_by(bundle: Bundle) -> list[KeptModel]:
    configs = bundle.configs()
    look = bundle.visualization() or {}
    return [
        KeptModel(bundle, entry, configs[i] if i < len(configs) else {}, look)
        for i, entry in enumerate(bundle.models)
        if entry.get("model_id")
    ]


def models(home: LocalHome, *, accelerator: str | None = None) -> list[KeptModel]:
    """Every model on the device (for ``accelerator``), once each: those added, newest first, then those that came with a
    deployment or a workflow and were not added themselves (of one that came at both precisions, FP16, the default). An
    older version of a model that was added is that model's."""
    newest = sorted(home.bundles(MODEL), key=lambda b: b.pulled_at or "", reverse=True)
    came = sorted(home.bundles(), key=lambda b: b.pulled_at or "", reverse=True)
    out: dict[tuple[str, str], KeptModel] = {}
    for bundle in [*newest, *came]:
        if accelerator is not None and bundle.accelerator != accelerator:
            continue
        for model in _held_by(bundle):
            first = out.setdefault((model.id, bundle.accelerator), model)
            same = first.entry.get("version") == model.entry.get("version") and not first.added
            if same and model.precision == "fp16" != first.precision:
                out[model.id, bundle.accelerator] = model
    return list(out.values())


def programs_offered(home: LocalHome, accelerator: str) -> dict[tuple[str, str], KeptModel]:
    """Every program here of the models :func:`models` offers, by the model's id and its precision. One that came at both, in
    the same version, is here at both: a Model block that names one of them runs that one."""
    offered = models(home, accelerator=accelerator)
    out = {(m.id, m.precision): m for m in offered}
    versions = {m.id: m.entry.get("version") for m in offered}
    for bundle in [*home.bundles(MODEL), *home.bundles()]:
        if bundle.accelerator == accelerator:
            for model in _held_by(bundle):
                if model.entry.get("version") == versions.get(model.id):
                    out.setdefault((model.id, model.precision), model)
    return out


def find(home: LocalHome, ref: str) -> KeptModel:
    """The model named ``ref`` here, or with that platform id: one that was added before one that came with something, and
    this device's before one kept for another kind of device."""
    own = _doctor.device_accelerator()
    for model in sorted(models(home), key=lambda m: m.bundle.accelerator != own):
        if ref in (model.id, model.name):
            return model
    raise LocalNotFoundError(
        f"There is no model named {ref!r} on this device.",
        fix="`pictograph local models list` shows what is here; `pictograph local models add NAME` brings one.",
    )


def used_by(home: LocalHome) -> dict[str, list[dict[str, str]]]:
    """What runs each model here, by its platform id: ``[{kind, name}]``."""
    out: dict[str, list[dict[str, str]]] = {}
    for bundle in home.bundles():
        for mid in dict.fromkeys(str(m.get("model_id") or "") for m in bundle.models):
            if mid:
                out.setdefault(mid, []).append({"kind": bundle.kind, "name": bundle.name})
    return out


def summary(
    model: KeptModel, used: dict[str, list[dict[str, str]]], preparing: frozenset[str] = frozenset()
) -> dict[str, Any]:
    """A model as the page reads it: what it is, its classes in their colours, what it finds as a person picks it, and what
    here runs it. ``added`` is false for one that came with a deployment or a workflow."""
    bundle, entry = model.bundle, model.entry
    block = (
        model.config.get("_pictograph") if isinstance(model.config.get("_pictograph"), dict) else {}
    )
    training = (
        model.config.get("training") if isinstance(model.config.get("training"), dict) else {}
    )
    mapping = (block or {}).get("class_mapping")
    classes = (mapping.get("classes") if isinstance(mapping, dict) else None) or (block or {}).get(
        "class_names"
    )
    colors = model.look.get("class_colors")
    colors = colors if isinstance(colors, dict) else {}
    names = [c for c in classes if isinstance(c, str)] if isinstance(classes, list) else []
    return {
        "name": model.name,
        "model_id": model.id,
        "model_type": entry.get("model_type"),
        "architecture": entry.get("architecture"),
        "version": entry.get("version"),
        "precision": model.precision,
        "accelerator": bundle.accelerator,
        "compute_units": bundle.runs_on(entry),
        "bytes": entry.get("bytes"),
        "classes": [{"name": c, "color": colors.get(c)} for c in names],
        "class_colors": {k: v for k, v in colors.items() if isinstance(v, str)},
        "keypoint_templates": (training or {}).get("keypoint_templates"),
        "added": model.added,
        "added_at": bundle.pulled_at,
        "source": model.source,
        "used_by": used.get(model.id, []),
        "preparing": model.sha256 in preparing,
    }


def programs(home: LocalHome) -> dict[str, Path]:
    """Each program on the device by its SHA-256, whichever bundle holds it: one that is here is linked, never fetched."""
    out: dict[str, Path] = {}
    for kind in (MODEL, *KINDS):
        for bundle in home.bundles(kind):
            for sha, folder in Versions(bundle.dir, kind).models_by_sha256().items():
                out.setdefault(sha, folder)
    return out


def free_name(home: LocalHome, kind: str, wanted: str) -> str:
    """``wanted``, or the first of ``wanted (2)``, ``wanted (3)``, ... that nothing of ``kind`` here has."""
    base = default_name(wanted)
    name, n = base, 2
    while home.bundle_dir(kind, name).exists():
        name = check_name(f"{base[: MAX_NAME - 8].rstrip()} ({n})")
        n += 1
    return name


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z")


def write_version(
    staged: Path,
    *,
    kind: str,
    name: str,
    made: dict[str, Any],
    models: Sequence[tuple[str, KeptModel]],
    accelerator: str,
    source: dict[str, Any],
    mark: tuple[bytes, str] | None = None,
    graph: dict[str, Any] | None = None,
) -> None:
    """A version made on this device, written into ``staged`` in the shape a pull writes one (``_pull._write``): ``made``, what
    the device's compiler answered, over ``models`` (each with its id in the spec), linked from where they are kept."""
    from pictograph.local._pull import model_dirs

    entries: list[dict[str, Any]] = []
    (staged / "models").mkdir()
    folders = model_dirs([m.name for _, m in models])
    for (spec_id, model), folder in zip(models, folders, strict=True):
        link_or_copy_tree(model.folder, staged / "models" / folder)
        entry = {**model.entry, "id": spec_id, "dir": f"models/{folder}"}
        for key in ("coreml", "onnx"):
            if isinstance(entry.get(key), str):
                entry[key] = f"models/{folder}/{entry[key].rsplit('/', 1)[-1]}"
        entries.append(entry)
    drawn = None
    if mark is not None:
        data, content_type = mark
        file = f"mark.{'jpg' if content_type == 'image/jpeg' else content_type.rsplit('/', 1)[-1]}"
        (staged / file).write_bytes(data)
        drawn = {"file": file, "content_type": content_type, "bytes": len(data)}
    write_json(staged / "spec.json", made["spec"])
    write_json(staged / "configs.json", [m.config for _, m in models])
    write_json(staged / "visualization.json", made.get("visualization") or {})
    if graph is not None:
        write_json(staged / "graph.json", graph)
    write_json(
        staged / "bundle.json",
        {
            "version": BUNDLE_VERSION,
            "kind": kind,
            "name": name,
            "spec": "spec.json",
            "configs": "configs.json",
            "models": entries,
            "visualization": "visualization.json",
            "settings": "settings.json",
            "accelerator": accelerator,
            "precision": entries[0].get("precision") if entries else None,
            "source": source,
            "inference_config": {},
            "events": made.get("events") or [],
            "measures": made.get("measures") or [],
            "mark": drawn,
            **({"graph": "graph.json"} if graph is not None else {}),
            "made_at": _now(),
            "pulled_at": _now(),
        },
    )


def deploy(
    home: LocalHome,
    model: KeptModel,
    name: str | None = None,
    *,
    prepare: Callable[[Bundle], Any] | None = None,
) -> Bundle:
    """A deployment of a model that is here, named ``name`` (default: the model's own, numbered when taken), as the platform
    would hand it out. Nothing is asked of the platform and nothing copied where the disk can link."""
    if name is not None and home.bundle_dir("deployment", check_name(name)).exists():
        raise LocalConflictError(
            f"A deployment named {check_name(name)!r} is on this device already.", code="name_taken"
        )
    local = check_name(name) if name is not None else free_name(home, "deployment", model.name)
    accelerator = model.bundle.accelerator
    made = compile_deployment(model)
    staged = staging(home, "deployment", local)
    try:
        write_version(
            staged,
            kind="deployment",
            name=local,
            made=made,
            models=[("model", model)],
            accelerator=accelerator,
            source=model.source,
        )
        return keep_version(home, "deployment", local, staged, how="create", prepare=prepare).bundle
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise


__all__ = [
    "KeptModel",
    "deploy",
    "find",
    "free_name",
    "models",
    "programs",
    "programs_offered",
    "summary",
    "used_by",
    "write_version",
]
