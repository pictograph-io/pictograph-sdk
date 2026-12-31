"""The workflows made and changed on this device (the local UI's builder, ``pictograph local workflows create``).

A workflow here is two things. Its graph, as it was last saved - ``workflows/<name>/draft.json``, written whole on every save,
whether or not it can run yet - and its versions (:mod:`pictograph.local._versions`), what an engine runs. A version is made from
the graph when something is about to run it and it changed since the last one, or a model it uses did (:func:`ready`): by the
device's own compiler (:mod:`pictograph.local._compiler`), over the models that are here, each linked. So an edit never touches a
run, and a workflow half built is kept as it is.

A person's last word counts. A draft says which switch it was saved after (``generation``); once a rollback or a refresh
switches the version, the graph is that version's until it is changed again.

A workflow pulled from the platform brings its graph (``graph.json`` in its version), so it opens in the builder too. Changed
here, it is this device's own from its next version on: a refresh of it is refused, and the platform's is pulled beside it.
"""

from __future__ import annotations

import contextlib
import copy
import datetime as _dt
import hashlib
import json
import re
import shutil
from importlib import resources
from typing import TYPE_CHECKING, Any

from pictograph.local import _doctor, _library
from pictograph.local._bundle import Bundle, check_name, inside, read_json, write_json
from pictograph.local._compiler import Compiled, compile_workflow
from pictograph.local._errors import LocalConflictError, LocalInputError, LocalNotFoundError
from pictograph.local._versions import (
    DRAFT_FILE,
    FRAME_FILE,
    FRAME_WORDS,
    Versions,
    keep_version,
    staging,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from pictograph.local._library import KeptModel
    from pictograph.local._service import Services
    from pictograph.local._store import LocalHome

KIND = "workflow"
#: A graph's JSON at most: far past any workflow a person builds.
MAX_GRAPH_BYTES = 4 << 20
#: A picture to draw on at most: a photograph of a 100-megapixel camera.
MAX_FRAME_BYTES = 64 << 20
#: A watermark given here: ``<home>/marks/<sha256>.<ext>``, which its Visualize block names ``mark:<sha256>.<ext>``.
MARKS_DIR = "marks"
MARK_URI = "mark:"
MAX_MARK_BYTES = 8 << 20
MARK_TYPES = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}
_MARK_FILE = re.compile(r"[0-9a-f]{64}\.(png|jpg|webp)")
#: Made here: nothing on the platform to refresh it from.
OWN = {"type": None, "id": None, "name": None}


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _digest(graph: Any) -> str:
    return hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest()


def _folder(home: LocalHome, name: str) -> Path:
    return home.bundle_dir(KIND, name)


def _runs(folder: Path) -> bool:
    """Whether it has a version, which an engine can run."""
    return (folder / "bundle.json").is_file()


def _generation(folder: Path) -> int:
    """How many times its version was switched; 0 for one still being built."""
    return int(Versions(folder, KIND).state()["generation"]) if _runs(folder) else 0


def _draft(folder: Path) -> dict[str, Any] | None:
    """Its graph as it was saved here, while nothing switched its version since."""
    found = read_json(folder / DRAFT_FILE)
    if not isinstance(found, dict) or not isinstance(found.get("graph"), dict):
        return None
    return found if found.get("generation") == _generation(folder) else None


def _write_draft(folder: Path, graph: dict[str, Any]) -> None:
    write_json(
        folder / DRAFT_FILE,
        {"graph": graph, "generation": _generation(folder), "updated_at": _now()},
    )


def _version_graph(folder: Path) -> dict[str, Any] | None:
    """The graph the version it runs was made from; None for a workflow pulled before its graph came with it."""
    root = read_json(folder / "bundle.json")
    named = root.get("graph") if isinstance(root, dict) else None
    if not isinstance(named, str):
        return None
    found = read_json(inside(folder, named))
    return found if isinstance(found, dict) else None


def _missing(name: str) -> LocalNotFoundError:
    return LocalNotFoundError(
        f"There is no local workflow named {name!r}.",
        fix="`pictograph local workflows list` shows what is here.",
    )


def names(home: LocalHome) -> list[str]:
    """Every workflow here by name: one that runs, and one still being built."""
    folder = home.kind_dir(KIND)
    if not folder.is_dir():
        return []
    return sorted(
        p.name
        for p in folder.iterdir()
        if not p.name.startswith(".") and (_runs(p) or (p / DRAFT_FILE).is_file())
    )


def edited(home: LocalHome, name: str) -> bool:
    """Whether its graph was changed here since the version that runs was made."""
    folder = _folder(home, name)
    draft = _draft(folder)
    return draft is not None and _digest(draft["graph"]) != _digest(_version_graph(folder))


def accelerator_here(home: LocalHome, name: str | None = None) -> str:
    """What a workflow made here runs on: the one it runs on already, else this device's."""
    if name is not None and _runs(_folder(home, name)):
        return home.bundle(KIND, name).accelerator
    found = _doctor.device_accelerator()
    if found not in ("silicon", "cuda"):
        raise LocalConflictError(
            "This device is neither a Mac with Apple silicon nor an NVIDIA GPU with Docker, so no workflow runs here.",
            code="no_accelerator",
        )
    return found


def _check_graph(graph: Any) -> dict[str, Any]:
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list):
        raise LocalInputError(
            'A graph is {"version": 1, "nodes": [...], "edges": [...]}.', code="invalid_graph"
        )
    if len(json.dumps(graph)) > MAX_GRAPH_BYTES:
        raise LocalInputError("The graph is too large.", code="invalid_graph")
    return graph


Programs = dict[tuple[str, str], "KeptModel"]
# The blocks that run a model (core's `prt_workflow.MODEL_BLOCKS`): a Read block's is a text recognition model.
MODEL_BLOCKS = ("model", "read")


def _program(offered: KeptModel, programs: Programs, precision: Any) -> KeptModel:
    """The program a block runs: at the precision it names (none is FP16) when that is here, else as the model is."""
    return programs.get((offered.id, str(precision or "fp16")), offered)


def _at_kept_precision(
    graph: dict[str, Any], kept: dict[str, KeptModel], programs: Programs
) -> dict[str, Any]:
    """The graph with each block that runs a model at the precision it runs at here."""
    out = copy.deepcopy(graph)
    for node in out["nodes"]:
        config = node.get("config") if isinstance(node, dict) else None
        if not isinstance(config, dict) or node.get("type") not in MODEL_BLOCKS:
            continue
        model = kept.get(str(config.get("model_id")))
        if model is not None:
            config["precision"] = _program(model, programs, config.get("precision")).precision
    return out


def compiled(
    home: LocalHome, graph: dict[str, Any], *, accelerator: str
) -> tuple[Compiled, Programs]:
    """``graph`` as this device would run it, with the programs here, each by its model's platform id and its precision."""
    models = _library.models(home, accelerator=accelerator)
    kept = {m.id: m for m in reversed(models)}  # of two versions of a model, the first listed
    programs = _library.programs_offered(home, accelerator)
    return compile_workflow(_at_kept_precision(graph, kept, programs), models), programs


def get(home: LocalHome, name: str) -> dict[str, Any]:
    """The workflow as the builder opens it: ``{name, graph, issues, why, edited, runs, updated_at}``. ``why``: why it cannot
    run as it is (null: it can). ``runs``: it has a version. ``graph`` is null for one pulled by a pictograph that kept none:
    pulled again, it opens."""
    folder = _folder(home, name)
    draft = _draft(folder)
    if draft is None and not _runs(folder):
        raise _missing(name)
    graph = draft["graph"] if draft is not None else _version_graph(folder)
    said = (
        compiled(home, graph, accelerator=accelerator_here(home, name))[0]
        if graph is not None
        else None
    )
    return {
        "name": folder.name,
        "graph": graph,
        "issues": said.issues if said is not None else [],
        "why": said.why if said is not None else None,
        "edited": edited(home, name),
        "runs": _runs(folder),
        "updated_at": draft.get("updated_at") if draft is not None else None,
    }


def create(home: LocalHome, name: str, graph: Any) -> dict[str, Any]:
    """A workflow begun here from ``graph`` (a template's, or an empty one). Its name must be free."""
    local = check_name(name)
    _check_graph(graph)
    accelerator_here(home)
    home.make(home.kind_dir(KIND))
    folder = _folder(home, local)
    with Versions(folder, KIND).lock():
        if folder.exists():
            raise LocalConflictError(
                f"A workflow named {local!r} is on this device already.", code="name_taken"
            )
        folder.mkdir()
        _write_draft(folder, graph)
    return get(home, local)


def save(home: LocalHome, name: str, graph: Any) -> dict[str, Any]:
    """``graph`` saved as the workflow's, whole, whether or not it can run; what is wrong with it is said back."""
    _check_graph(graph)
    folder = _folder(home, name)
    with Versions(folder, KIND).lock():
        if not folder.is_dir():
            raise _missing(name)
        _write_draft(folder, graph)
    return get(home, name)


@contextlib.contextmanager
def _both(a: Versions, b: Versions) -> Iterator[None]:
    """Two workflows' locks, always taken in one order. A disk that does not tell case apart keeps one lock for "Gate" and
    "gate": taken once."""
    first, second = sorted((a, b), key=lambda v: v.name)
    with first.lock():
        if second.lock_path.exists() and second.lock_path.samefile(first.lock_path):
            yield
        else:
            with second.lock():
                yield


def rename(home: LocalHome, name: str, wanted: str) -> str:
    """The workflow called ``wanted`` from now on, its runs' logs with it. Refused while a run of it may be going."""
    to = check_name(wanted)
    if to == name:
        return name
    folder, target = _folder(home, name), _folder(home, to)
    versions = Versions(folder, KIND)
    with _both(versions, Versions(target, KIND)):
        if not folder.is_dir():
            raise _missing(name)
        # a disk that does not tell case apart says "gate" is there when "Gate" is renamed to it
        if target.exists() and not target.samefile(folder):
            raise LocalConflictError(
                f"A workflow named {to!r} is on this device already.", code="name_taken"
            )
        if home.live_run(KIND, name) is not None or (_runs(folder) and versions.live_leases()):
            raise LocalConflictError(
                f"{name} is running: stop the run, then rename.", code="running"
            )
        folder.rename(target)
        root = read_json(target / "bundle.json")
        if isinstance(root, dict):
            write_json(target / "bundle.json", {**root, "name": to})
        logs = home.logs_dir(KIND, name)
        if logs.is_dir():
            logs.rename(home.logs_dir(KIND, to))
        same = versions.lock_path.samefile(Versions(target, KIND).lock_path)
    if not same:
        versions.lock_path.unlink(missing_ok=True)
    return to


def delete(home: LocalHome, name: str, *, logs: bool = True) -> dict[str, Any]:
    """The workflow removed, one still being built too."""
    folder = _folder(home, name)
    if _runs(folder):
        return home.delete(KIND, name, logs=logs)
    if not (folder / DRAFT_FILE).is_file():
        raise _missing(name)
    shutil.rmtree(folder)
    Versions(folder, KIND).lock_path.unlink(missing_ok=True)
    return {"kind": KIND, "name": folder.name, "deleted": True, "logs_deleted": False}


def _settled(home: LocalHome, bundle: Bundle) -> bool:
    """Whether the version it runs is still what its graph makes: the platform's own, one a person rolled back to, or one
    whose models are here as they were. A model refreshed since is taken at the next run."""
    state = Versions(bundle.dir, KIND).state()
    if any(bundle.source.values()) or state["current"] != state["versions"][-1]["id"]:
        return True
    now = {m.id: m for m in _library.models(home, accelerator=bundle.accelerator) if m.added}
    programs = _library.programs_offered(home, bundle.accelerator)
    return all(
        _program(now[mid], programs, m.get("precision")).sha256
        == str(m.get("sha256") or "").lower()
        for m in bundle.models
        if (mid := str(m.get("model_id"))) in now
    )


def ready(
    home: LocalHome,
    name: str,
    *,
    prepare: Callable[[Bundle], Any] | None = None,
    services: Services | None = None,
) -> Bundle:
    """The workflow as it was last saved, ready to run: the version it runs already when nothing changed, else a new one
    made from its graph and its models as they are here. Refused, saying why, for a graph that cannot run."""
    folder = _folder(home, name)
    draft, current = _draft(folder), home.bundle(KIND, name) if _runs(folder) else None
    made_of = _version_graph(folder)
    graph = draft["graph"] if draft is not None else made_of
    if graph is None:  # one pulled before its graph came with it runs as it is
        if current is None:
            raise _missing(name)
        return current
    if current is not None and _digest(graph) == _digest(made_of) and _settled(home, current):
        return current
    accelerator = accelerator_here(home, name)
    said, programs = compiled(home, graph, accelerator=accelerator)
    if said.bundle is None:
        raise LocalConflictError(said.why or "This workflow cannot run yet.", code="not_runnable")
    staged = staging(home, KIND, name)
    try:
        _library.write_version(
            staged,
            kind=KIND,
            name=name,
            made=said.bundle,
            models=[
                (str(m["id"]), programs[str(m["model_id"]), str(m["precision"])])
                for m in said.bundle["models"]
            ],
            accelerator=accelerator,
            source=dict(OWN),
            mark=_mark(home, current, said.bundle.get("mark")),
            graph=graph,
        )
        switched = keep_version(
            home, KIND, name, staged, how="edit", prepare=prepare, services=services
        )
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    return switched.bundle


def to_run(
    home: LocalHome,
    kind: str,
    name: str,
    *,
    prepare: Callable[[Bundle], Any] | None = None,
    services: Services | None = None,
) -> Bundle:
    """The bundle about to run: a workflow as it was last saved (:func:`ready`), a deployment as it is."""
    if kind == KIND:
        return ready(home, name, prepare=prepare, services=services)
    return home.bundle(kind, name)


def draft_summary(home: LocalHome, name: str) -> dict[str, Any] | None:
    """A workflow still being built, as the list shows it beside those that run: ``{kind, name, draft: true, why,
    updated_at}``; None for one that has a version."""
    if _runs(_folder(home, name)):
        return None
    with contextlib.suppress(LocalNotFoundError):
        said = get(home, name)
        return {
            "kind": KIND,
            "name": name,
            "draft": True,
            "why": said["why"],
            "updated_at": said["updated_at"],
        }
    return None


# -------------------------------------------------------------------------------------------- the picture it is drawn on


def keep_frame(home: LocalHome, name: str, picture: bytes, called: str) -> dict[str, Any]:
    """``picture`` kept as what the workflow's lines and zones are drawn on; ``called``: what it is, in words (a camera's name,
    a file's). The one before it goes."""
    if not picture.startswith((b"\xff\xd8", b"\x89PNG", b"RIFF")) or len(picture) > MAX_FRAME_BYTES:
        raise LocalInputError(
            f"A picture to draw on is a JPEG, a PNG or a WebP of at most {MAX_FRAME_BYTES >> 20} MB.",
            code="unsupported_media",
        )
    folder = _folder(home, name)
    said = {"name": " ".join(called.split())[:200] or None, "at": _now()}
    with Versions(folder, KIND).lock():
        if not folder.is_dir():
            raise _missing(name)
        part = folder / f".{FRAME_FILE}.part"
        part.write_bytes(picture)
        part.rename(folder / FRAME_FILE)
        write_json(folder / FRAME_WORDS, said)
    return said


def frame(home: LocalHome, name: str) -> tuple[bytes, dict[str, Any]]:
    """The picture kept for the workflow and what it is."""
    folder = _folder(home, name)
    try:
        picture = (folder / FRAME_FILE).read_bytes()
    except OSError:
        raise LocalNotFoundError(f"{name} has no picture to draw on yet.") from None
    said = read_json(folder / FRAME_WORDS)
    return picture, said if isinstance(said, dict) else {}


# ---------------------------------------------------------------------------------------------------- the watermark


def keep_mark(home: LocalHome, data: bytes, content_type: str) -> str:
    """An image given as a workflow's watermark, kept on this device: what its Visualize block names it by."""
    ext = MARK_TYPES.get(content_type.split(";")[0].strip().lower())
    if ext is None:
        raise LocalInputError("A watermark is a PNG, a JPEG or a WebP.", code="unsupported_media")
    if not data or len(data) > MAX_MARK_BYTES:
        raise LocalInputError(
            f"A watermark is at most {MAX_MARK_BYTES >> 20} MB.", code="payload_too_large"
        )
    folder = home.make(home.root / MARKS_DIR)
    file = f"{hashlib.sha256(data).hexdigest()}.{ext}"
    if not (folder / file).is_file():
        part = folder / f".{file}.part"
        part.write_bytes(data)
        part.rename(folder / file)
    return MARK_URI + file


def mark_file(home: LocalHome, uri: str) -> tuple[bytes, str] | None:
    """The image a ``mark:`` address names, with its type; None when it names none here."""
    file = uri[len(MARK_URI) :] if uri.startswith(MARK_URI) else ""
    path = home.root / MARKS_DIR / file
    if not _MARK_FILE.fullmatch(file) or not path.is_file():
        return None
    kind = next(k for k, ext in MARK_TYPES.items() if file.endswith(f".{ext}"))
    return path.read_bytes(), kind


def _mark(home: LocalHome, current: Bundle | None, wanted: Any) -> tuple[bytes, str] | None:
    """The watermark a new version draws: its block's own image - one given here, or the platform's, which came with the
    version before - else the default mark. None: it draws none."""
    if not isinstance(wanted, dict):
        return None
    uri = wanted.get("uri")
    if isinstance(uri, str) and uri:
        own = mark_file(home, uri)
        if own is not None:
            return own
        kept = current.manifest.get("mark") if current is not None else None
        if current is not None and isinstance(kept, dict) and isinstance(kept.get("file"), str):
            path = inside(current.dir, kept["file"])
            if path.is_file():
                return path.read_bytes(), str(kept.get("content_type") or "image/png")
    return resources.files("pictograph.local").joinpath("mark.png").read_bytes(), "image/png"


__all__ = [
    "KIND",
    "accelerator_here",
    "compiled",
    "create",
    "delete",
    "draft_summary",
    "edited",
    "frame",
    "get",
    "keep_frame",
    "keep_mark",
    "mark_file",
    "names",
    "ready",
    "rename",
    "save",
    "to_run",
]
