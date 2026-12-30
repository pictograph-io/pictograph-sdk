"""Bringing a bundle from the platform, once: ``pictograph local deployments pull | create`` and ``workflows pull``.

The platform is asked for the bundle (``client.deployments.local_bundle`` and its twins). While a model's program is
being built - its version's first ask for this accelerator and precision, a minute or two - the platform answers 409
``model_preparing`` with ``Retry-After``: the pull waits that long and asks again, until ``timeout``. A model whose
program cannot be built is ``model_unavailable``, in the platform's own words. Each request - every ask, each program's
download - goes only while the device is connected (``require_connected``), and a download under way stops at its next
progress report once it is not: a device switched offline mid-pull sends nothing more, and the pull fails saying so.

The bundle is then made as a new VERSION (pictograph.local._versions), in a hidden folder beside its place
(``.<name>.pull-<random>``) - spec.json, configs.json, visualization.json, each model's program fetched from its
capability URL in byte ranges, checked by its size and SHA-256 (refused, nothing installed, when it is not the
platform's or the platform named none) and unpacked into ``models/<name>/``, then bundle.json - and moved into place
whole: a new bundle's folder, or ``versions/<id>`` of the bundle already here, prepared there while the bundle still
runs the version before, then switched to (its service started again on it) and the versions past ``keep`` removed.
Nothing a running engine may hold is removed or rewritten; the bundle's settings, secrets and outputs are its own, every
version's. A model whose program did not change is linked from the version that has it (its compiled Core ML program
with it), not fetched again.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import datetime as _dt
import re
import shlex
import shutil
import time
from typing import TYPE_CHECKING, Any

from pictograph.exceptions import ConflictError, PollTimeoutError
from pictograph.local._artifacts import link_or_copy_tree, require_sha256, unpack
from pictograph.local._bundle import (
    BUNDLE_VERSION,
    MODEL,
    Bundle,
    check_name,
    default_name,
    write_json,
)
from pictograph.local._errors import LocalConflictError, LocalInputError
from pictograph.local._library import free_name, programs
from pictograph.local._versions import check_keep, keep_version, staging
from pictograph.resources._local import MODEL_PREPARING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from pictograph import Client
    from pictograph.local._service import Services
    from pictograph.local._store import LocalHome
    from pictograph.local._versions import Switched
    from pictograph.models.local import (
        LocalAccelerator,
        LocalBundle,
        LocalPrecision,
    )

#: How long a pull waits for a model's program to be built by default.
DEFAULT_PREPARE_TIMEOUT = 30 * 60.0
#: How long it waits between asks when the platform names no Retry-After.
DEFAULT_RETRY_S = 15.0
#: The longest wait between two asks.
MAX_RETRY_S = 120.0

#: Where a model's program runs when its artifact names nothing: fp16 on the Neural Engine, fp32 on the GPU.
COMPUTE_UNITS = {"fp16": "cpuAndNeuralEngine", "fp32": "cpuAndGPU"}
KNOWN_COMPUTE_UNITS = ("cpuAndNeuralEngine", "cpuAndGPU", "all")


def request_bundle(
    fetch: Callable[[], LocalBundle],
    *,
    timeout: float = DEFAULT_PREPARE_TIMEOUT,
    on_wait: Callable[[float, float, str], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> LocalBundle:
    """``fetch()``'s bundle, asking again while the platform prepares a model's program (409 ``model_preparing``):
    after its ``Retry-After`` each time, until ``timeout`` seconds have passed. ``on_wait(delay, waited, message)`` is
    told before each wait. Raises :class:`PollTimeoutError` when the time runs out; any other failure as it came."""
    started = clock()
    while True:
        try:
            return fetch()
        except ConflictError as e:
            if e.code != MODEL_PREPARING:
                raise
            waited = clock() - started
            delay = min(
                MAX_RETRY_S,
                max(1.0, e.retry_after if e.retry_after is not None else DEFAULT_RETRY_S),
            )
            if waited + delay > timeout:
                raise PollTimeoutError(
                    f"The model's program is still being built after {int(waited)} s: pull again in a minute "
                    "(the platform goes on building it).",
                    fix="Pull again; the program the platform builds is kept, so the next ask is answered at once.",
                ) from e
            if on_wait is not None:
                on_wait(delay, waited, e.message)
            sleep(delay)


def model_dirs(named: Sequence[str | None]) -> list[str]:
    """Each model's folder under ``models/``: its name made a folder's, each once."""
    out: list[str] = []
    for i, called in enumerate(named):
        base = re.sub(r"[^A-Za-z0-9._ -]+", "-", called or "").strip(" .-") or f"model-{i + 1}"
        name, n = base[:120], 2
        while name in out:
            name = f"{base[:110]}-{n}"
            n += 1
        out.append(name)
    return out


def _program(folder: Path) -> str | None:
    """The Core ML program an unpacked artifact holds (``model.mlpackage``, else a compiled ``model.mlmodelc``)."""
    for candidate in ("model.mlpackage", "model.mlmodelc"):
        if (folder / candidate).is_dir():
            return candidate
    return None


def _existing(home: LocalHome, kind: str, name: str) -> Bundle | None:
    try:
        return home.bundle(kind, name)
    except Exception:
        return None


def _same_source(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (a.get("type"), a.get("id")) == (b.get("type"), b.get("id"))


def _name_for(
    home: LocalHome, kind: str, name: str | None, answer: LocalBundle, source: dict[str, Any]
) -> str:
    """What a pull is called here: ``name``, else the platform's - for a model, which is on a device once, the name it has
    here already, else its own, numbered when another model has it (nobody is asked for a name as they add one)."""
    if kind != MODEL:
        return check_name(name) if name else default_name(answer.name)
    here = next(
        (
            b.name
            for b in home.bundles(MODEL)
            if b.accelerator == answer.accelerator and _same_source(b.source, source)
        ),
        None,
    )
    if here is not None and name and check_name(name) != here:
        raise LocalConflictError(
            f"{answer.name} is on this device already, as {here!r}.",
            code="already_here",
            fix=f"Add the model without --name for the newest version, or `pictograph local models delete {shlex.quote(here)}` first.",
        )
    return here or (check_name(name) if name else free_name(home, MODEL, answer.name))


def check_name_free(
    home: LocalHome, kind: str, local: str, source: dict[str, Any]
) -> Bundle | None:
    """The bundle ``local`` here already (None: none), when a new version of ``source`` may join it: a bundle of that
    name made from something else is refused (``--name`` keeps both). A pull's and an import's rule alike."""
    existing = _existing(home, kind, local)
    if (
        existing is not None
        and not _same_source(existing.source, source)
        and any(existing.source.values())
    ):
        raise LocalConflictError(
            f"A local {kind} named {local!r} is here already, made from {existing.source.get('type')} "
            f"{existing.source.get('name')!r}.",
            code="name_taken",
            fix=f"Pass --name to keep both, or `pictograph local {kind}s delete {shlex.quote(local)}` first.",
        )
    if kind == "workflow":
        from pictograph.local import _workflows

        # one being built here, or a pulled one whose graph was changed here: never written over by the platform's
        if _workflows.edited(home, local) or (
            existing is not None and not any(existing.source.values()) and any(source.values())
        ):
            raise LocalConflictError(
                f"The workflow {local!r} on this device was made or changed here.",
                code="changed_here",
                fix=f"Pass --name to keep both, or `pictograph local workflows delete {shlex.quote(local)}` first.",
            )
    return existing


def install(
    home: LocalHome,
    answer: LocalBundle,
    *,
    kind: str,
    name: str | None = None,
    download: Callable[..., Any],
    platform: str | None = None,
    precision: str | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    now: Callable[[], _dt.datetime] | None = None,
    keep: int | None = None,
    prepare: Callable[[Bundle], Any] | None = None,
    services: Services | None = None,
    on_switched: Callable[[Switched], Any] | None = None,
) -> Bundle:
    """Keep the platform's ``answer`` as the newest version of the local bundle ``name`` (default: the platform's name),
    its programs fetched with ``download(url, path, expected_size=, check=, progress=)`` (the transport's byte-range
    download), and make it the version the bundle runs (:func:`pictograph.local._versions.keep_version`): ``prepare``
    is handed the new version before the switch, its service is started again on it, and the versions past ``keep``
    (default: what the bundle keeps, else 2) are removed once no engine can be running them."""
    keep = check_keep(keep)
    if answer.version != BUNDLE_VERSION:
        raise LocalInputError(
            f"This bundle is version {answer.version}, newer than this pictograph: update pictograph.",
            code="bundle_version",
        )
    # a model is answered as a deployment of it
    if answer.kind != ("deployment" if kind == MODEL else kind):
        raise LocalInputError(
            f"The platform answered a {answer.kind}'s bundle for a {kind}.", code="bundle_kind"
        )
    source = answer.source.model_dump() if answer.source is not None else {}
    local = _name_for(home, kind, name, answer, source)
    check_name_free(home, kind, local, source)
    if answer.accelerator not in ("silicon", "cuda"):
        raise LocalInputError(
            f"This bundle is for {answer.accelerator!r}, an accelerator this pictograph does not know."
        )
    # a program that is here is linked, whichever model, deployment or workflow has it
    kept = programs(home)
    staged = staging(home, kind, local)
    try:
        _write(
            staged,
            answer,
            kind=kind,
            local=local,
            download=download,
            kept=kept,
            platform=platform,
            precision=precision,
            progress=progress,
            now=now,
        )
        switched = keep_version(
            home,
            kind,
            local,
            staged,
            how="pull",
            keep=keep,
            prepare=prepare,
            services=services,
            on_switched=on_switched,
        )
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return switched.bundle


def _write(
    staging: Path,
    answer: LocalBundle,
    *,
    kind: str,
    local: str,
    download: Callable[..., Any],
    kept: dict[str, Path],
    platform: str | None,
    precision: str | None,
    progress: Callable[[str, int, int], None] | None,
    now: Callable[[], _dt.datetime] | None,
) -> Bundle:
    """``answer`` written into ``staging`` as a complete bundle on its own (its paths its own folder's): a version. Its
    settings are not its own - every version runs on the bundle's - so none is written here."""
    write_json(staging / "spec.json", answer.spec)
    write_json(staging / "configs.json", [m.config for m in answer.models])
    write_json(staging / "visualization.json", answer.visualization or {})
    (staging / "models").mkdir()
    entries: list[dict[str, Any]] = []
    for model, folder in zip(
        answer.models, model_dirs([m.name for m in answer.models]), strict=True
    ):
        target = staging / "models" / folder
        entry: dict[str, Any] = {
            "name": model.name,
            "id": model.id,
            "model_id": model.model_id,
            "model_type": model.model_type,
            "architecture": model.architecture,
            "version_id": model.version_id,
            "version": model.version,
            "precision": model.precision,
            "dir": f"models/{folder}",
        }
        if answer.accelerator == "silicon":
            art = model.artifact
            if art is None:
                raise LocalInputError(
                    f"{model.name} has no Core ML program for Apple silicon in this bundle.",
                    code="no_artifact",
                )
            units = art.compute_units or COMPUTE_UNITS.get(
                model.precision or "", "cpuAndNeuralEngine"
            )
            if units not in KNOWN_COMPUTE_UNITS:
                raise LocalInputError(
                    f"{model.name} asks to run on {units!r}: Pictograph local runs a model on the Neural Engine or "
                    "the GPU, never the CPU alone.",
                    code="compute_units",
                )
            check = require_sha256(art.sha256, f"{model.name}'s program")
            reuse = kept.get(art.sha256.lower())
            if reuse is not None:
                link_or_copy_tree(reuse, target)
            else:
                target.mkdir()
                archive = staging / "models" / f".{folder}.tar"
                download(
                    art.url,
                    archive,
                    expected_size=art.bytes,
                    check=check,
                    progress=(lambda done, total, what=model.name: progress(what, done, total))
                    if progress is not None
                    else None,
                )
                try:
                    unpack(archive, target)
                finally:
                    with contextlib.suppress(FileNotFoundError):
                        archive.unlink()
            program = _program(target)
            if program is None:
                raise LocalInputError(
                    f"{model.name}'s program holds no model.mlpackage.", code="no_program"
                )
            entry.update(
                coreml=f"models/{folder}/{program}",
                compute_units=units,
                runtime=art.runtime,
                format=art.format,
                target=art.target,
                variant=art.variant,
                recipe=art.recipe,
                layout=art.layout,
                toolchain=art.toolchain,
                filename=art.filename,
                cache_key=art.cache_key,
                sha256=art.sha256.lower(),
                bytes=art.bytes,
            )
        else:
            graph = model.graph
            if graph is None:
                raise LocalInputError(
                    f"{model.name} has no ONNX graph for CUDA in this bundle.", code="no_graph"
                )
            # checked as a Core ML program is: a graph the platform named no SHA-256 for is never kept
            check = require_sha256(graph.sha256, f"{model.name}'s graph")
            reuse = kept.get(str(graph.sha256).lower())
            if reuse is not None and (reuse / "model.onnx").is_file():
                link_or_copy_tree(reuse, target)
            else:
                target.mkdir()
                download(
                    graph.url,
                    target / "model.onnx",
                    expected_size=graph.bytes,
                    check=check,
                    progress=(lambda done, total, what=model.name: progress(what, done, total))
                    if progress is not None
                    else None,
                )
            entry.update(
                onnx=f"models/{folder}/model.onnx",
                sha256=str(graph.sha256).lower(),
                bytes=graph.bytes,
            )
        entries.append(entry)
    if answer.graph is not None:
        write_json(staging / "graph.json", answer.graph)
    mark = _write_mark(staging, answer.mark)
    stamp = (now or (lambda: _dt.datetime.now(_dt.timezone.utc)))()
    manifest: dict[str, Any] = {
        "version": BUNDLE_VERSION,
        "kind": kind,
        "name": local,
        "spec": "spec.json",
        "configs": "configs.json",
        "models": entries,
        "visualization": "visualization.json",
        "settings": "settings.json",
        "accelerator": answer.accelerator,
        "precision": precision or (entries[0].get("precision") if entries else None),
        "source": answer.source.model_dump() if answer.source is not None else None,
        "platform_name": answer.name,
        "platform": platform,
        "inference_config": answer.inference_config,
        "events": answer.events,
        "measures": answer.measures,
        "mark": mark,
        **({"graph": "graph.json"} if answer.graph is not None else {}),
        "made_at": answer.made_at,
        "pulled_at": stamp.isoformat().replace("+00:00", "Z"),
    }
    write_json(staging / "bundle.json", manifest)
    return Bundle(staging, kind, local, manifest)


_MARK_EXT = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}


def _write_mark(staging: Path, mark: dict[str, Any] | None) -> dict[str, Any] | None:
    """A workflow's watermark - handed inline, ``{data (base64), content_type}`` - kept as its image beside the bundle
    (``mark.png``), so a run offline draws it; None for none (or one that cannot be read: a run draws none)."""
    if not isinstance(mark, dict) or not isinstance(mark.get("data"), str):
        return None
    content_type = str(mark.get("content_type") or "image/png")
    try:
        data = base64.b64decode(mark["data"], validate=True)
    except (ValueError, binascii.Error):
        return None
    name = f"mark.{_MARK_EXT.get(content_type, 'png')}"
    (staging / name).write_bytes(data)
    return {"file": name, "content_type": content_type, "bytes": len(data)}


def pull(
    client: Client,
    home: LocalHome,
    kind: str,
    ref: str,
    *,
    name: str | None = None,
    model: bool = False,
    inference_config: dict[str, Any] | None = None,
    accelerator: LocalAccelerator = "silicon",
    precision: LocalPrecision | None = None,
    timeout: float = DEFAULT_PREPARE_TIMEOUT,
    on_wait: Callable[[float, float, str], None] | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    keep: int | None = None,
    prepare: Callable[[Bundle], Any] | None = None,
    services: Services | None = None,
    on_switched: Callable[[Switched], Any] | None = None,
) -> Bundle:
    """Pull ``ref`` from the platform and keep it: a deployment (``kind="deployment"``), a model as a deployment
    (``model=True``: ``pictograph local deployments create`` - ``name`` and ``inference_config`` are then the bundle's
    own, as a deployment's create takes them; it is of the model's effective version), a model itself (``kind="model"``:
    what deployments and workflows here are made from, :mod:`pictograph.local._library`) or a workflow. ``name`` is its
    local name (default: the platform's). A bundle here already gets a new version (:func:`install`: ``prepare``d
    before it is switched to, the versions past ``keep`` removed)."""
    keep = check_keep(keep)
    if kind == MODEL or model:
        if kind not in ("deployment", MODEL):
            raise LocalInputError("A model is kept as a model or as a deployment of it.")

        def fetch() -> LocalBundle:
            return client.models.local_bundle(
                ref,
                name=name,
                inference_config=inference_config,
                accelerator=accelerator,
                precision=precision,
            )
    elif kind == "deployment":

        def fetch() -> LocalBundle:
            return client.deployments.local_bundle(
                ref, accelerator=accelerator, precision=precision
            )
    else:

        def fetch() -> LocalBundle:
            return client.workflows.local_bundle(ref, accelerator=accelerator, precision=precision)

    # Every request goes only while the device is connected, checked as it is about to be sent: the person may switch
    # it offline while the platform builds a program (the asks go on for up to `timeout`) or while a program downloads.
    def ask() -> LocalBundle:
        home.require_connected("Pulling")
        return fetch()

    def download(url: str, path: Path, **options: Any) -> Any:
        home.require_connected("Pulling")
        return client._transport.download_ranged(url, path, **options)

    def reported(what: str, done: int, total: int) -> None:
        # a download under way stops at its next report once the device is offline (its ranges stop, its file goes)
        home.require_connected("Pulling")
        if progress is not None:
            progress(what, done, total)

    answer = request_bundle(ask, timeout=timeout, on_wait=on_wait, sleep=sleep)
    config = getattr(client, "_config", None)
    return install(
        home,
        answer,
        kind=kind,
        name=name,
        download=download,
        platform=str(config.base_url) if config is not None else None,
        precision=precision,
        progress=reported,
        keep=keep,
        prepare=prepare,
        services=services,
        on_switched=on_switched,
    )


__all__ = [
    "COMPUTE_UNITS",
    "DEFAULT_PREPARE_TIMEOUT",
    "install",
    "pull",
    "request_bundle",
]
