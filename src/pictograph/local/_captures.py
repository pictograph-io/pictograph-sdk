"""The frames a local run saves on its device: a bundle's ``captures`` setting (pictograph-local's README, "Captures"),
checked here exactly as both engines check it as a session opens, and the folders those frames are kept in.

``captures`` is ``{"passive_capture": null | {...}, "active_capture": null | {...}, "budget_bytes"}``, in the platform's own
words for a stream's two captures, each on or off by itself:

    passive_capture     a frame every ``every_s`` seconds (1 to 3600, default 10), whatever is in view
    active_capture      the same, while any of ``classes`` is in view (null: every class its model finds). A deployment's.

each with the ``directory`` its frames go in (``/people``; ``/``: their top) and ``new_folder_each_run`` (a folder of the run's
own inside it). At most one frame a second is saved in all, an active one first. ``budget_bytes`` (at least 16 MiB, default 10
GiB) is what the bundle's captures are held to, the oldest going first.

They are kept in the bundle's ``outputs/captures/``: each frame a JPEG and its record beside it under the same name, a
Pictograph JSON annotation file - so a folder of them is ready to upload (``pictograph local deployments captures NAME --upload
DATASET``). Nothing is sent anywhere until a person asks for that.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pictograph.local._errors import LocalInputError

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from pictograph.client import Client
    from pictograph.models.annotation import Annotation

PASSIVE, ACTIVE = "passive_capture", "active_capture"
KINDS = (PASSIVE, ACTIVE)
NAMES = {PASSIVE: "Passive capture", ACTIVE: "Active capture"}
EVERY_S = (1.0, 3600.0)
DEFAULT_EVERY_S = 10.0
MOST_CLASSES = 1000
DEFAULT_BUDGET = 10 << 30
MIN_BUDGET = 16 << 20
#: Where a bundle's captures are kept, in its folder.
CAPTURES_DIR = "outputs/captures"
#: A captured frame's file, as an engine names it: its UTC time and its number.
_NAME = re.compile(r"\d{8}T\d{6}\.\d{3}Z-\d{6,}(-\d+)?\.jpg")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def _refuse(message: str) -> LocalInputError:
    return LocalInputError(message, code="invalid_settings")


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def folder(text: str) -> str | None:
    """A folder as its captures name it (``/people/night``), or None for one that is not a plain path inside them (a hidden
    one is not: none is looked into, to count what it holds)."""
    parts = [part for part in text.split("/") if part]
    if len(text.encode("utf-8", "surrogateescape")) > 1024 or any(
        part.startswith(".") or "\\" in part or _CONTROL.search(part) for part in parts
    ):
        return None
    return "/" + "/".join(parts)


def _capture(value: Any, name: str) -> dict[str, Any] | None:
    if value is None:
        return None
    at = f"captures.{name}"
    takes = [
        "every_s",
        *(["classes"] if name == ACTIVE else []),
        "directory",
        "new_folder_each_run",
    ]
    if not isinstance(value, dict) or not set(value) <= set(takes):
        raise _refuse(f"`{at}` takes {', '.join(takes[:-1])} and {takes[-1]}, or is null.")
    out: dict[str, Any] = {
        "every_s": DEFAULT_EVERY_S,
        "directory": "/",
        "new_folder_each_run": False,
    }
    if value.get("every_s") is not None:
        every = _number(value["every_s"])
        if every is None or not EVERY_S[0] <= every <= EVERY_S[1]:
            raise _refuse(f"`{at}.every_s` is seconds, 1 to 3600.")
        out["every_s"] = every
    if name == ACTIVE:
        classes = value.get("classes")
        if classes is not None:
            if (
                not isinstance(classes, list)
                or not 1 <= len(classes) <= MOST_CLASSES
                or not all(isinstance(c, str) and c for c in classes)
            ):
                raise _refuse(f"`{at}.classes` is a list of class names, or null for every class.")
            classes = list(dict.fromkeys(classes))
        out["classes"] = classes
    if value.get("directory") is not None:
        directory = folder(value["directory"]) if isinstance(value["directory"], str) else None
        if directory is None:
            raise _refuse(f"`{at}.directory` is a folder, such as /people.")
        out["directory"] = directory
    if value.get("new_folder_each_run") is not None:
        if not isinstance(value["new_folder_each_run"], bool):
            raise _refuse(f"`{at}.new_folder_each_run` is true or false.")
        out["new_folder_each_run"] = value["new_folder_each_run"]
    return out


def check_captures(
    value: Any, *, kind: str | None = None, finds: Iterable[str] | None = None
) -> dict[str, Any] | None:
    """A bundle's ``captures``, each default written out - or None when nothing is saved (null, ``{}``, both off with the
    default budget). ``kind``: a workflow's takes Passive capture alone (it says when to capture in its own graph).
    ``finds``: every name its model gives what it finds, which an Active capture's classes are among."""
    if value is None:
        return None
    if not isinstance(value, dict) or not set(value) <= {*KINDS, "budget_bytes"}:
        raise _refuse(
            "`captures` takes passive_capture, active_capture and budget_bytes, or is null."
        )
    out: dict[str, Any] = {name: _capture(value.get(name), name) for name in KINDS}
    out["budget_bytes"] = DEFAULT_BUDGET
    if value.get("budget_bytes") is not None:
        held = _number(value["budget_bytes"])
        if held is None or held < MIN_BUDGET or held != round(held) or held >= 9e18:
            raise _refuse(
                f"`captures.budget_bytes` is a whole number of bytes, at least {MIN_BUDGET} (16 MiB), or null."
            )
        out["budget_bytes"] = int(held)
    active = out[ACTIVE]
    if active is not None and kind == "workflow":
        raise LocalInputError(
            "Active capture is a deployment's: a workflow says when to capture in its own graph.",
            code="invalid_settings",
            fix="Passive capture saves a frame of a workflow's run every so many seconds.",
        )
    if active is not None and active["classes"] and finds is not None:
        known = set(finds)
        unknown = [c for c in active["classes"] if c not in known]
        if unknown:
            most = 20
            names = list(finds)
            more = f" and {len(names) - most} more" if len(names) > most else ""
            raise LocalInputError(
                f"Active capture looks for a class this deployment's model does not find: {', '.join(unknown)}.",
                code="invalid_settings",
                fix=f"The model finds {', '.join(names[:most])}{more}. Name no `classes` to look for every one.",
            )
    if not is_on(out) and out["budget_bytes"] == DEFAULT_BUDGET:
        return None
    return out


def is_on(captures: Mapping[str, Any] | None) -> bool:
    """Whether anything is saved."""
    return bool(captures) and any((captures or {}).get(name) is not None for name in KINDS)


def words(captures: Mapping[str, Any] | None) -> str:
    """A bundle's captures as its settings table says them: "a frame every 10 s when person, car are present, into
    /people"."""
    said = []
    for name in KINDS:
        capture = (captures or {}).get(name)
        if not isinstance(capture, dict):
            continue
        what = f"{NAMES[name]}: a frame every {capture.get('every_s') or DEFAULT_EVERY_S:g} s"
        if name == ACTIVE:
            classes = capture.get("classes")
            what += (
                f" when {', '.join(classes)} {'is' if len(classes) == 1 else 'are'} present"
                if classes
                else " when any class is present"
            )
        directory = capture.get("directory") or "/"
        said.append(what + (f", into {directory}" if directory != "/" else ""))
    return "; ".join(said) or "none"


def root(bundle_dir: Path) -> Path:
    """Where a bundle's captures are kept."""
    return bundle_dir / CAPTURES_DIR


def frames(top: Path) -> Iterator[tuple[str, Path, int]]:
    """Every captured frame under ``top``: ``(its folder - "/people" - , its picture, the bytes of it and its record)``. No
    link is followed, and a hidden folder is not looked into (LOCKSTEP the engines' own count)."""
    for base, folders, files in os.walk(top):
        folders[:] = sorted(f for f in folders if not f.startswith("."))
        for file in sorted(files):
            if not _NAME.fullmatch(file):
                continue
            picture = Path(base, file)
            record = picture.with_suffix(".json")
            try:
                if picture.is_symlink():
                    continue
                size = picture.stat().st_size
                if record.is_file() and not record.is_symlink():
                    size += record.stat().st_size
            except OSError:
                continue  # let go meanwhile, to keep within the budget
            inside = Path(base).relative_to(top).as_posix()
            yield ("/" if inside == "." else f"/{inside}"), picture, size


def within(at: str, directory: str) -> bool:
    """Whether the folder ``at`` is ``directory`` or one in it (``/``: all of them)."""
    return directory == "/" or at == directory or at.startswith(f"{directory}/")


def held(bundle_dir: Path, directory: str = "/") -> dict[str, Any]:
    """What a bundle's captures hold: ``{path, frames, bytes, folders: [{path, frames}]}`` - each folder's own frames, by
    path, and every folder made for them (one with none yet too). ``directory``: those of it and the folders in it."""
    top = root(bundle_dir)

    counted: dict[str, int] = {}
    total = size = 0
    for at, _picture, found in frames(top):
        if not within(at, directory):
            continue
        counted[at] = counted.get(at, 0) + 1
        total += 1
        size += found
    for base, folders, _files in os.walk(top):
        folders[:] = [
            f for f in folders if not f.startswith(".") and not Path(base, f).is_symlink()
        ]
        for name in folders:
            counted.setdefault("/" + Path(base, name).relative_to(top).as_posix(), 0)
    return {
        "path": str(top),
        "frames": total,
        "bytes": size,
        "folders": [
            {"path": at, "frames": counted[at]}
            for at in sorted(counted)
            if at != "/" and within(at, directory)
        ],
    }


#: How many frames go in one request (the platform takes 500, each frame's annotations beside it).
UPLOAD_AT_ONCE = 200


def _recorded(
    picture: Path, failures: list[dict[str, str]]
) -> tuple[list[Annotation], tuple[str, ...]]:
    """What was found in a captured frame, by its record: its annotations, and a classifier's labels of the whole of it (its
    ``image_tags``). A record that cannot be read is said, and its picture goes alone."""
    from pydantic import TypeAdapter, ValidationError

    from pictograph.models.annotation import Annotation

    try:
        record = json.loads(picture.with_suffix(".json").read_text(encoding="utf-8"))
        annotations = TypeAdapter(list[Annotation]).validate_python(record.get("annotations") or [])
        tags = tuple(t for t in record.get("image_tags") or [] if isinstance(t, str) and t)
    except FileNotFoundError:
        return [], ()  # a frame with no record: its picture alone
    except (AttributeError, OSError, ValueError, ValidationError) as e:
        failures.append({"filename": picture.name, "reason": f"its record cannot be read: {e}"})
        return [], ()
    return annotations, tags


def upload(
    client: Client, bundle_dir: Path, *, dataset: str, directory: str = "/"
) -> dict[str, Any]:
    """A bundle's captured frames (those in ``directory`` and below it) uploaded into ``dataset``, made if it is not there: each
    in the folder it is kept in, with what was found in it: ``{dataset, images_uploaded, images_skipped, annotated, failures}``.

    A frame and its annotations arrive together, in one write. One the dataset has already is passed over, its annotations as they
    are there: a person may have corrected them since. Only captured frames are sent, whatever else is in their folders, and
    nothing on the device is changed."""
    from pictograph.exceptions import NotFoundError, PictographError
    from pictograph.resources.annotations import AnnotationImportReport, _ensure_classes

    picked: dict[str, list[Path]] = {}
    for at, picture, _size in frames(root(bundle_dir)):
        if within(at, directory):
            picked.setdefault(at, []).append(picture)
    if not picked:
        raise LocalInputError(
            "No frame has been captured yet."
            if directory == "/"
            else f"No captured frame in {directory}.",
            code="nothing_captured",
            fix="`update --captures` says what runs save.",
        )
    try:
        project = client.datasets.get(dataset)
    except NotFoundError:
        project = client.datasets.create(dataset)
    classes = AnnotationImportReport(dataset_name=project.name)
    known: set[str] = set()
    failures: list[dict[str, str]] = []
    uploaded = skipped = labelled = 0
    for at in sorted(picked):
        for start in range(0, len(picked[at]), UPLOAD_AT_ONCE):
            # (a run may let the oldest go as this goes on: one that has gone is not sent, and none arrives without its record)
            there = [p for p in picked[at][start : start + UPLOAD_AT_ONCE] if p.is_file()]
            found = {p.name: _recorded(p, failures) for p in there}
            named = {a.name: a.type for annotations, _tags in found.values() for a in annotations}
            if set(named) - known:
                _ensure_classes(client.datasets, project.name, named, classes)
                known |= set(named)
            if not there:
                continue
            try:
                sent = client.images.bulk_upload(
                    project.name,
                    file_paths=there,
                    directory=at,
                    annotations=[found[p.name][0] for p in there],
                )
            except (OSError, PictographError) as e:
                failures += [{"filename": p.name, "reason": str(e)} for p in there]
                continue
            uploaded += len(sent.succeeded)
            for refused in sent.failed:
                if "already exists" in refused.error:
                    skipped += 1
                else:
                    failures.append({"filename": refused.filename, "reason": refused.error})
            by_tags: dict[tuple[str, ...], list[str]] = {}
            for image in sent.succeeded:
                annotations, tags = found.get(image.filename, ([], ()))
                labelled += 1 if annotations or tags else 0
                if tags:
                    by_tags.setdefault(tags, []).append(image.id)
            for tags, images in by_tags.items():
                try:
                    client.images.bulk_tag(project.name, images, tags=tags, create_classes=True)
                except PictographError as e:
                    failures.append({"filename": f"{len(images)} frames' tags", "reason": str(e)})
    failures += [{"filename": f.image_filename, "reason": f.reason} for f in classes.failures]
    return {
        "dataset": project.name,
        "images_uploaded": uploaded,
        "images_skipped": skipped,
        "annotated": labelled,
        "failures": failures,
    }


__all__ = [
    "ACTIVE",
    "CAPTURES_DIR",
    "KINDS",
    "PASSIVE",
    "check_captures",
    "folder",
    "frames",
    "held",
    "is_on",
    "root",
    "upload",
    "words",
]
