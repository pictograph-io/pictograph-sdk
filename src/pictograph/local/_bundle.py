"""A local bundle: what a run runs, in one folder (pictograph-local's README, "A bundle").

::

    bundle.json          {"version": 1, "kind", "name", "spec": "spec.json", "configs": "configs.json",
                          "models": [{"name", "coreml", "compute_units", "precision", ...}], ...where it came from}
    spec.json            PRT's session spec, compiled by the platform
    configs.json         each model's config.json, in the spec's order
    visualization.json   THE look's settings
    settings.json        this device's choices: {"confidence", "max_rate", "source", "camera_format",
                         "log_budget_bytes", "outputs", "health", "captures"} - read by the engine as it starts and
                         watched while it runs
    outputs/             what its runs write: its file outputs, and the frames they save (captures/)
    models/<name>/       its Core ML program (model.mlpackage, compiled once to model.mlmodelc beside it)

A pulled bundle keeps its versions (pictograph.local._versions): each in ``versions/<id>/`` as a bundle of its own, and
the bundle's own ``bundle.json`` the version it runs, every file it names under that version's folder - so the paths
above are read through the manifest (``spec``, ``configs``, ``visualization``, each model's), never assumed. The
engine reads ``bundle.json`` (its own keys; it ignores the rest), the spec, the configs and the programs. A bundle the
engine made (``pictograph-local-engine bundle --from-bench``) has no visualization.json or settings.json: it reads with
the spec's look and the default settings.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import secrets
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload
from urllib.parse import urlsplit

from pictograph.local._errors import LocalInputError, LocalNotFoundError
from pictograph.local._names import LogNames
from pictograph.local._records import Context

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

BUNDLE_VERSION = 1
#: Where a bundle's file outputs write (each a file NAME in it) and its captures are kept (pictograph.local._captures), every
#: version's: an engine writes nowhere else in it.
OUTPUTS_DIR = "outputs"
#: The secrets its outputs name by ``secret_env`` (``KEY=VALUE`` a line, 0600), every version's.
SECRETS_FILE = "secrets.env"
KINDS = ("deployment", "workflow")
#: A model kept on the device: what deployments and workflows are made from here (:mod:`pictograph.local._library`). It is
#: stored as they are, and runs nothing itself.
MODEL = "model"
STORED = (*KINDS, MODEL)

#: The engine's own log budget when none is set: 10 GiB of segments under a bundle's log directory.
DEFAULT_LOG_BUDGET = 10 << 30
#: The least a deployment's log is held to: a smaller budget is refused in words, here and by both engines (LOCKSTEP
#: ``LocalLogStore.minimumBudget``, ``logstore.MIN_BUDGET``), never raised in silence.
MIN_LOG_BUDGET = 16 << 20
_LOG_BUDGET_WORDS = f"a whole number of bytes, at least {MIN_LOG_BUDGET} (16 MiB), or null"

SETTINGS_KEYS = (
    "confidence",
    "max_rate",
    "source",
    "camera_format",
    "log_budget_bytes",
    "outputs",
    "health",
    "captures",
)
DEFAULT_SETTINGS: dict[str, Any] = {
    "confidence": None,
    "max_rate": None,
    "source": None,
    "camera_format": None,
    "log_budget_bytes": DEFAULT_LOG_BUDGET,
    # where its results go and how it says it is alive (pictograph.local._outputs): none by default
    "outputs": None,
    "health": None,
    # the frames its runs save on this device (pictograph.local._captures): none by default
    "captures": None,
}

#: The longest local name (a folder's).
MAX_NAME = 200
_CAMERA = re.compile(r"^camera(?::(\d+))?$")
_STREAM_SCHEMES = ("rtsp://", "rtsps://")
#: C0 and C1 control characters and DEL: never in a source, a camera format or a word a service runs with (a line
#: break or a NUL there would end a line of a systemd unit).
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
#: An address's password: ``scheme://user:password@`` - the password running to the last ``@`` before the address's
#: path, as a URL parser reads it (``rtsp://admin:p@ss@cam/live`` is the password ``p@ss``).
_PASSWORD = re.compile(r"(?i)([a-z][a-z0-9+.-]*://[^\s/@:]*:)[^\s/]*@")
#: A credential in an address's query (``?token=...``): what a key named for one holds, or a value too long to be a
#: camera's setting (``channel=1&subtype=0`` is shown).
_QUERY_SECRET = re.compile(
    r"(?i)([?&][^=&\s#]*(?:pass|pwd|token|key|secret|auth|sig|cred|session)[^=&\s#]*="
    r"|[?&][^=&\s#]+=(?=[^&\s#]{17}))[^&\s#]*[^&\s#:;,.)]"
)


@overload
def shown(text: str) -> str: ...
@overload
def shown(text: None) -> None: ...
def shown(text: str | None) -> str | None:
    """``text`` as it is shown - a CLI table, the hub's rows, a line or an error the SDK writes - with every address's
    password (``rtsp://user:***@host/...``) and its query's credentials (``?token=***``) hidden. What is kept keeps them:
    the bundle's settings, a service's unit and record (each readable by this user alone)."""
    if text is None:
        return None
    return _QUERY_SECRET.sub(r"\1***", _PASSWORD.sub(r"\1***@", text))


def check_kind(kind: str) -> str:
    if kind not in KINDS:
        raise LocalInputError(
            f"A bundle is a deployment's or a workflow's, not {kind!r}.", code="invalid_kind"
        )
    return kind


def check_stored(kind: str) -> str:
    """A kind the home keeps: a deployment, a workflow, or a model they are made from."""
    return kind if kind == MODEL else check_kind(kind)


def check_name(name: str) -> str:
    """A local name, as a folder takes it: not empty, no path separator, no control character, not hidden, and no
    ``:`` (a CUDA bundle's folder is handed to Docker, whose volume words a ``:`` splits)."""
    n = name.strip() if isinstance(name, str) else ""
    if (
        not n
        or n in (".", "..")
        or n.startswith(".")
        or len(n) > MAX_NAME
        or any(c in n for c in "/\\:")
        or any(ord(c) < 32 or ord(c) == 127 for c in n)
    ):
        raise LocalInputError(
            f"{name!r} cannot be a local name: up to {MAX_NAME} characters, no '/', '\\' or ':', not starting with "
            "'.'.",
            code="invalid_name",
            fix="Pass --name with another name.",
        )
    return n


def default_name(platform_name: str) -> str:
    """The local name a pulled bundle takes by default: its platform name, a path separator or a ``:`` in it made a
    '-'."""
    n = re.sub(r"[/\\:]+", "-", platform_name or "").strip().strip("-").strip()
    n = "".join(c for c in n if ord(c) >= 32 and ord(c) != 127)
    return check_name(n.lstrip("."))


def check_source(source: str | None, *, must_exist: bool = True) -> str | None:
    """A run's source: ``camera``, ``camera:N``, an ``rtsp://`` URL or a video file (made absolute)."""
    if source is None:
        return None
    s = source.strip() if isinstance(source, str) else ""
    if not s:
        raise LocalInputError(
            "Name a source: camera, camera:N, rtsp://... or a file.", code="invalid_source"
        )
    if len(s) > 4096:
        raise LocalInputError("A source is at most 4096 characters.", code="invalid_source")
    if _CONTROL.search(s):
        raise LocalInputError(
            "A source holds no control characters (a line break, a tab, a NUL).",
            code="invalid_source",
        )
    if _CAMERA.match(s):
        return s
    if s.lower().startswith(_STREAM_SCHEMES):
        try:
            parts = urlsplit(s)
            ok = bool(parts.hostname) and not any(c.isspace() for c in s)
            parts.port  # noqa: B018 - a port that is no number raises here
        except ValueError:
            ok = False
        if not ok:
            raise LocalInputError(
                f"{shown(s)!r} is not a stream's address: rtsp://host[:port]/path.",
                code="invalid_source",
            )
        return s
    if "://" in s:
        raise LocalInputError(
            f"{shown(s)!r} is not a source Pictograph local reads: camera, camera:N, rtsp://... or a file.",
            code="invalid_source",
        )
    path = Path(s).expanduser()
    if must_exist and not path.is_file():
        raise LocalInputError(f"There is no file at {path}.", code="invalid_source")
    return str(path.resolve()) if path.exists() else str(path)


def is_file_source(source: str | None) -> bool:
    return bool(source) and not _CAMERA.match(str(source)) and "://" not in str(source)


def check_settings(
    patch: Any,
    *,
    accelerator: str | None = None,
    offline: bool = False,
    resolve: Callable[[str], Sequence[str]] | None = None,
    kind: str | None = None,
    finds: Sequence[str] | None = None,
) -> dict[str, Any]:
    """A change to a bundle's settings, checked: only the known keys, each a value it takes (null: the default).
    ``outputs`` and ``health`` are checked for the engine ``accelerator`` names (pictograph.local._outputs) - and,
    ``offline``, every destination on this device's own network (``resolve``: a host name's addresses). ``captures`` for a
    bundle of ``kind`` whose model gives what it finds the names ``finds`` (pictograph.local._captures)."""
    if not isinstance(patch, dict):
        raise LocalInputError("`settings` is an object.", code="invalid_settings")
    unknown = sorted(set(patch) - set(SETTINGS_KEYS))
    if unknown:
        raise LocalInputError(
            f"Unknown setting(s) {', '.join(map(repr, unknown))}: a bundle's settings are "
            f"{', '.join(SETTINGS_KEYS)}.",
            code="invalid_settings",
        )
    out: dict[str, Any] = {}
    for key, value in patch.items():
        if value is None:
            out[key] = DEFAULT_SETTINGS[key]
            continue
        if key == "confidence":
            if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
                raise LocalInputError(
                    "`confidence` is between 0 and 1, or null.", code="invalid_settings"
                )
            out[key] = float(value)
        elif key == "max_rate":
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not 0 < value <= 10_000
            ):
                raise LocalInputError(
                    "`max_rate` is results per second, more than 0 (at most 10000), or null.",
                    code="invalid_settings",
                )
            out[key] = float(value)
        elif key == "source":
            if not isinstance(value, str):
                raise LocalInputError("`source` is text, or null.", code="invalid_settings")
            out[key] = check_source(value)
        elif key == "camera_format":
            from pictograph.local._engine import camera_format

            if not isinstance(value, str):
                raise LocalInputError("`camera_format` is text, or null.", code="invalid_settings")
            try:
                out[key] = camera_format(value)
            except ValueError as e:
                raise LocalInputError(str(e), code="invalid_settings") from e
        elif key == "outputs":
            from pictograph.local._outputs import check_outputs

            out[key] = check_outputs(
                value, accelerator=accelerator, offline=offline, resolve=resolve
            )
        elif key == "health":
            from pictograph.local._outputs import check_health

            out[key] = check_health(value, offline=offline, resolve=resolve)
        elif key == "captures":
            from pictograph.local._captures import check_captures

            out[key] = check_captures(value, kind=kind, finds=finds)
        else:
            if isinstance(value, bool) or not isinstance(value, int) or value < MIN_LOG_BUDGET:
                raise LocalInputError(
                    f"`log_budget_bytes` is {_LOG_BUDGET_WORDS}.", code="invalid_settings"
                )
            out[key] = value
    return out


def settings_problem(
    values: Mapping[str, Any], *, accelerator: str | None = None
) -> tuple[str, str] | None:
    """The first of ``values`` an engine would refuse - ``(key, what it takes)`` - or None. The engines' own reading of
    settings.json (LOCKSTEP the CUDA engine's ``settings.parse`` and the silicon engine's ``LocalSettings``): a number for
    ``confidence`` (0 to 1), ``max_rate`` (more than 0, at most 10000) and ``log_budget_bytes`` (a whole number, at
    least 16 MiB); text for ``source`` and ``camera_format`` (WIDTHxHEIGHT@RATE); ``outputs`` and ``health`` as
    pictograph.local._outputs checks them for the bundle's engine, ``captures`` as pictograph.local._captures does; null for
    any of them. A file of the engine's own is
    never refused here for what only a change is held to (a source that must exist)."""
    from pictograph.local._outputs import contract_problem

    contract = contract_problem(values, accelerator=accelerator)
    if contract is not None:
        return contract
    if values.get("captures") is not None:
        from pictograph.local._captures import check_captures

        try:
            check_captures(values["captures"])
        except LocalInputError as e:
            return "captures", e.message

    def number(key: str) -> float | None:
        value = values.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int | float):
            return math.nan
        return float(value)

    confidence = number("confidence")
    if confidence is not None and not 0 <= confidence <= 1:
        return "confidence", "between 0 and 1, or null"
    max_rate = number("max_rate")
    if max_rate is not None and not 0 < max_rate <= 10_000:
        return "max_rate", "results per second, more than 0, or null"
    for key in ("source", "camera_format"):
        value = values.get(key)
        if value is not None and not isinstance(value, str):
            return key, "text, or null"
    words = values.get("camera_format")
    if words:
        from pictograph.local._engine import camera_format

        try:
            camera_format(str(words))
        except ValueError:
            return "camera_format", "WIDTHxHEIGHT@RATE (1280x720@30), either part alone, or null"
    budget = number("log_budget_bytes")
    if budget is not None and not (
        math.isfinite(budget) and budget >= MIN_LOG_BUDGET and budget == round(budget)
    ):
        return "log_budget_bytes", _LOG_BUDGET_WORDS
    return None


#: Each setting as ``update --reset`` names it.
_RESET_WORDS = {
    "confidence": "confidence",
    "max_rate": "max-rate",
    "source": "source",
    "camera_format": "camera-format",
    "log_budget_bytes": "log-budget",
    "outputs": "outputs",
    "health": "health",
    "captures": "captures",
}


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def write_json(path: Path, value: Any) -> None:
    """``value`` written to ``path`` whole or not at all, readable by this user alone: :func:`write_private`."""
    write_private(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def write_private(path: Path, data: bytes) -> None:
    """``data`` written to ``path`` whole or not at all (a temporary file renamed over it), the file readable and
    writable by this user alone (0600): a source's address can carry a camera's password."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
            out.write(data)
        tmp.replace(path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise LocalInputError(f"{path} cannot be read: {e}", code="unreadable_bundle") from e


def inside(root: Path, name: str) -> Path:
    """``name`` (a path a bundle's manifest gives: its spec, its configs, a model's folder) as it resolves inside the
    folder ``root`` - its links followed; :class:`LocalInputError` for one that resolves anywhere else (an absolute path,
    a ``..``, a link out) or to the folder itself."""
    base = root.resolve()
    found = (base / name).resolve()
    if base not in found.parents:
        raise LocalInputError(
            f"{root / 'bundle.json'} names {name!r}, which is not inside its folder.",
            code="unreadable_bundle",
        )
    return found


class Bundle:
    """One local bundle (a deployment's or a workflow's), read from its folder."""

    #: Where the device it is on keeps its programs (``LocalHome.programs_dir``); None for one read on its own.
    programs: Path | None = None

    def __init__(self, directory: Path, kind: str, name: str, manifest: dict[str, Any]) -> None:
        self.dir = directory
        self.kind = kind
        self.name = name
        self.manifest = manifest

    def __repr__(self) -> str:
        return f"Bundle({self.kind!r}, {self.name!r})"

    @classmethod
    def load(cls, directory: Path, kind: str) -> Bundle:
        manifest = read_json(directory / "bundle.json")
        if manifest is None:
            raise LocalNotFoundError(
                f"There is no local {kind} named {directory.name!r}.",
                fix=f"`pictograph local {kind}s list` shows what is here.",
            )
        if not isinstance(manifest, dict):
            raise LocalInputError(
                f"{directory / 'bundle.json'} is not a bundle.", code="unreadable_bundle"
            )
        bundle = cls(directory, kind, directory.name, manifest)
        for key in ("spec", "configs"):
            bundle.part(
                key
            )  # each file it names is its own: one outside its folder makes it unreadable
        return bundle

    # ------------------------------------------------------------------------------------------------ its parts

    @property
    def version(self) -> Any:
        return self.manifest.get("version")

    @property
    def accelerator(self) -> str:
        """Where it runs: ``silicon`` (a bundle the engine made names none: it runs on Apple silicon) or ``cuda``."""
        found = self.manifest.get("accelerator")
        return found if isinstance(found, str) and found else "silicon"

    @property
    def models(self) -> list[dict[str, Any]]:
        found = self.manifest.get("models")
        return [m for m in found if isinstance(m, dict)] if isinstance(found, list) else []

    def runs_on(self, model: dict[str, Any]) -> str | None:
        """The compute units of one of its ``models`` on THIS device: a Mac looks itself whether its Neural Engine is good for a
        program made for both chips, and keeps what it proved with its proof (EdgeRuntime's ``ChipChoice``); the bundle's own
        word otherwise."""
        sha = str(model.get("sha256") or "").lower()
        if self.programs is not None and re.fullmatch(r"[0-9a-f]{64}", sha):
            proof = read_json(self.programs / sha / "proof.json")
            said = proof.get("compute_units") if isinstance(proof, dict) else None
            if isinstance(said, str) and said:
                return said
        found = model.get("compute_units")
        return found if isinstance(found, str) else None

    @property
    def precision(self) -> str | None:
        found = self.manifest.get("precision")
        if isinstance(found, str) and found:
            return found
        for m in self.models:
            if isinstance(m.get("precision"), str) and m["precision"]:
                return str(m["precision"])
        return None

    @property
    def source(self) -> dict[str, Any]:
        """What it was made from - ``{type, id, name}``, each null for a bundle the engine made."""
        found = self.manifest.get("source")
        found = found if isinstance(found, dict) else {}
        return {"type": found.get("type"), "id": found.get("id"), "name": found.get("name")}

    @property
    def pulled_at(self) -> str | None:
        found = self.manifest.get("pulled_at")
        return found if isinstance(found, str) else None

    def part(self, key: str) -> Path:
        """The file the manifest names for ``key`` (``spec``, ``configs``; else ``<key>.json``), inside this bundle's
        folder - never one elsewhere (:func:`inside`)."""
        return inside(self.dir, str(self.manifest.get(key) or f"{key}.json"))

    def spec(self) -> dict[str, Any]:
        found = read_json(self.part("spec"))
        return found if isinstance(found, dict) else {}

    def configs(self) -> list[dict[str, Any]]:
        found = read_json(self.part("configs"))
        return [c for c in found if isinstance(c, dict)] if isinstance(found, list) else []

    @property
    def local_version(self) -> str | None:
        """The version of it this device runs (pictograph.local._versions): None for a bundle from before versions."""
        found = self.manifest.get("local_version")
        return found if isinstance(found, str) and found else None

    def visualization(self) -> dict[str, Any] | None:
        """THE look's settings: the visualization.json its manifest names (the version's), else the spec's own (a bundle
        the engine made)."""
        try:
            path = self.part("visualization")
        except LocalInputError:
            path = None
        found = read_json(path) if path is not None else None
        if isinstance(found, dict):
            return found
        look = ((self.spec().get("outputs") or {}).get("visualization")) or {}
        if not isinstance(look, dict) or not look:
            return None
        return {k: look[k] for k in ("draw", "class_seed", "class_colors") if k in look}

    @property
    def inference_config(self) -> dict[str, Any] | None:
        found = self.manifest.get("inference_config")
        return found if isinstance(found, dict) else None

    def read_settings(self) -> tuple[dict[str, Any] | None, str | None]:
        """``settings.json`` as the engines read it: ``(its object, None)``; ``(None, None)`` when there is none;
        ``(None, why)`` when it cannot be read (not JSON - an editor's half-saved file - not an object, unreadable)."""
        path = self.dir / "settings.json"
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None, None
        except (OSError, ValueError) as e:
            return None, f"{path} cannot be read: {e}"
        try:
            found = json.loads(text)
        except ValueError as e:
            return None, f"{path} is not JSON: {e}"
        if not isinstance(found, dict):
            return None, f"{path} is not a JSON object"
        return found, None

    def settings(self) -> dict[str, Any]:
        """This device's choices for its runs, each null for the default (log_budget_bytes: the engine's 10 GiB) -
        every default when settings.json cannot be read, so the page, ``update`` and a refresh still work and can fix it
        (:meth:`settings_error` says why; the engine refuses such a file in its own words and runs nothing on it)."""
        found, _why = self.read_settings()
        out = dict(DEFAULT_SETTINGS)
        if found is not None:
            out.update({k: found[k] for k in SETTINGS_KEYS if k in found})
        if out.get("log_budget_bytes") is None:
            out["log_budget_bytes"] = DEFAULT_LOG_BUDGET
        return out

    def settings_error(self) -> str | None:
        """Why the engine would refuse this bundle's settings.json - it cannot be read, or holds a value no engine
        takes - or None: what to say beside :meth:`settings`, which reads such a file as the defaults."""
        found, why = self.read_settings()
        if why is not None or found is None:
            return why
        problem = settings_problem(
            {k: found.get(k) for k in SETTINGS_KEYS}, accelerator=self.accelerator
        )
        if problem is None:
            return None
        key, takes = problem
        if key in ("outputs", "health", "captures"):
            return f"{self.dir / 'settings.json'}: {takes}"
        return f"{self.dir / 'settings.json'}: {key} is {takes}, not {found.get(key)!r}"

    def update_settings(
        self,
        patch: Any,
        *,
        offline: bool = False,
        resolve: Callable[[str], Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """The settings with ``patch`` applied (each value checked: :func:`check_settings`, outputs and health for this
        bundle's engine and, ``offline``, every destination on this device's own network), written whole. A file that
        cannot be read is started again from the defaults; a value already in it that no engine takes - it would make
        the engine refuse the whole file, this change with it - is refused, unless ``patch`` sets or resets it. The
        folder a ``file`` output writes in, or its captures are kept in (``outputs/``), is made, readable by this user
        alone."""
        changes = check_settings(
            patch,
            accelerator=self.accelerator,
            offline=offline,
            resolve=resolve,
            kind=self.kind,
            finds=self.found_names() if isinstance(patch, dict) and patch.get("captures") else None,
        )
        merged = {**self.settings(), **changes}
        problem = settings_problem(
            {k: v for k, v in merged.items() if k not in changes}, accelerator=self.accelerator
        )
        if problem is not None:
            key, takes = problem
            raise LocalInputError(
                f"{self.name}'s settings.json says {key} is {merged[key]!r}, and {key} is {takes}: the engine would "
                f"refuse the whole file. Set {key} in this change too, or reset {key} to the default.",
                code="invalid_settings",
                fix=f"`pictograph local {self.kind}s update {self.name} --reset {_RESET_WORDS[key]}` resets that "
                "setting to the default.",
            )
        if any(
            isinstance(s, dict) and s.get("type") == "file" for s in merged.get("outputs") or []
        ):
            (self.dir / OUTPUTS_DIR).mkdir(mode=0o700, exist_ok=True)
        if changes.get("captures") is not None:
            from pictograph.local import _captures

            for folder in (self.dir / OUTPUTS_DIR, _captures.root(self.dir)):
                folder.mkdir(mode=0o700, exist_ok=True)
        write_json(self.dir / "settings.json", merged)
        return merged

    def classes(self) -> list[dict[str, Any]]:
        """Its classes in THE look's order, each with its colour (none when the look names none)."""
        look = self.visualization() or {}
        colors = _dict(look.get("class_colors"))
        order: list[str] = [c for c in (look.get("class_seed") or []) if isinstance(c, str)]
        for config in self.configs():
            for c in _dict(config.get("_pictograph")).get("class_names") or []:
                if isinstance(c, str) and c not in order:
                    order.append(c)
        for c in colors:
            if isinstance(c, str) and c not in order:
                order.append(c)
        return [
            {"name": c, "color": colors.get(c) if isinstance(colors.get(c), str) else None}
            for c in order
        ]

    def _found(self) -> tuple[list[str], list[str]]:
        """What its models find, as a person names it, and the joints of their poses."""
        found: list[str] = []
        joints: list[str] = []
        for config in self.configs():
            block = _dict(config.get("_pictograph")) or config
            listed = _dict(block.get("class_mapping")).get("classes") or block.get("class_names")
            classes = [c for c in (listed or []) if isinstance(c, str)]
            templates = _dict(_dict(config.get("training")).get("keypoint_templates"))
            of_poses: set[str] = set()
            for name, template in templates.items():
                nodes = {
                    n.get("name") if isinstance(n, dict) else n
                    for n in (_dict(template).get("nodes") or [])
                }
                own = {c for c in classes if c in nodes}
                if name.strip() and name not in classes and len(own) > 1:
                    found.append(name)
                    of_poses |= own
            found += [c for c in classes if c not in of_poses]
            joints += [c for c in classes if c in of_poses]
        return list(dict.fromkeys(found)), list(dict.fromkeys(joints))

    def finds(self) -> list[str]:
        """What its models find, as a person names it: each pose, by its skeleton's name, then every class that is no joint
        of one (LOCKSTEP the platform's ``found_by``). The look alone cannot say: it colours a pose and its joints alike."""
        return self._found()[0]

    def found_names(self) -> list[str]:
        """Every name a frame's record gives what its models find: ``finds`` and a pose's joints, which are named by their
        own."""
        found, joints = self._found()
        return list(dict.fromkeys([*found, *joints]))

    def measures(self) -> list[dict[str, Any]]:
        """A workflow's lines and zones as its frames count them (each frame's ``measures``, by ``id``) and as its look
        draws them: ``[{id, name, kind, measure, label, color, drawn}]``, in its order, each kind numbered (``L1``,
        ``P1``) - what a workflow's endpoint says of its own (LOCKSTEP the platform's ``prt_workflow.live_measures``),
        and ``drawn``, its spec's own entry (where it was drawn and how), for its log's preview. None for a
        deployment."""
        out: list[dict[str, Any]] = []
        count = {"line": 0, "zone": 0}
        for m in self.spec().get("measures") or []:
            if not isinstance(m, dict) or not isinstance(m.get("id"), str):
                continue
            kind = "line" if m.get("kind") == "line" else "zone"
            count[kind] += 1
            label = f"{'L' if kind == 'line' else 'P'}{count[kind]}"
            name, color = m.get("name"), m.get("color")
            out.append(
                {
                    "id": m["id"],
                    "name": name if isinstance(name, str) and name else label,
                    "kind": kind,
                    "measure": "line_cross"
                    if kind == "line"
                    else ("dwell" if m.get("measure") == "dwell" else "occupancy"),
                    "label": label,
                    "color": color if isinstance(color, str) else None,
                    "drawn": m,
                }
            )
        return out

    def skeletons(self) -> dict[str, dict[str, Any]]:
        """How a pose's joints are joined, by its class, as its models were trained; ``{}`` when none is a pose's."""
        found: dict[str, dict[str, Any]] = {}
        for config in self.configs():
            for name, template in _dict(
                _dict(config.get("training")).get("keypoint_templates")
            ).items():
                if isinstance(template, dict):
                    found.setdefault(name, template)
        return found

    def names(self) -> LogNames:
        """A workflow's names for its events and measures (its log's ``event_names`` and rule values' words)."""
        return LogNames.of(
            *(self.manifest.get(k) for k in ("events", "measures", "conditions", "calculated"))
        )

    def context(self) -> Context:
        """What its log's records say beyond their rows: its name, its model's version and precision (a workflow's:
        each model's), its events' and measures' names."""
        names = self.names()
        models = self.models
        first = models[0] if models else {}
        version, precision = first.get("version"), first.get("precision")
        return Context(
            deployment=self.name if self.kind == "deployment" else None,
            workflow=self.name if self.kind == "workflow" else None,
            model_version=version
            if isinstance(version, int) and not isinstance(version, bool)
            else None,
            model_precision=precision if isinstance(precision, str) else None,
            models={
                str(m["name"]): {"version": m.get("version"), "precision": m.get("precision")}
                for m in models
                if m.get("name")
            },
            event_names=dict(names.events),
            measure_names=dict(names.measures),
            own_measure=dict(names.own_measure),
            graph=names.graph,
        )

    def model_summaries(self) -> list[dict[str, Any]]:
        configs = self.configs()
        out = []
        for i, m in enumerate(self.models):
            block = _dict(configs[i].get("_pictograph")) if i < len(configs) else {}
            out.append(
                {
                    "name": m.get("name"),
                    "model_type": m.get("model_type") or block.get("model_type"),
                    "architecture": m.get("architecture") or block.get("architecture"),
                    "version": m.get("version"),
                    "precision": m.get("precision"),
                    "compute_units": self.runs_on(m),
                }
            )
        return out

    # ------------------------------------------------------------------------------------------------ as the hub says it

    def summary(self, *, running: bool = False) -> dict[str, Any]:
        """``Summary``: what it is, where it came from, its models, and whether a session of it is open."""
        return {
            "kind": self.kind,
            "name": self.name,
            "accelerator": self.accelerator,
            "precision": self.precision,
            "pulled_at": self.pulled_at,
            "source": self.source,
            "models": self.model_summaries(),
            "running": running,
        }

    def detail(self, *, running: bool = False) -> dict[str, Any]:
        """``Summary`` + its classes, what its models find, a workflow's lines and zones and what its Conditions' cases and
        its Calculate blocks' numbers are called, a pose's skeletons, THE look, its inference defaults and this device's
        settings."""
        return {
            **self.summary(running=running),
            "classes": self.classes(),
            "finds": self.finds(),
            "measures": self.measures(),
            **self.names().graph,
            "skeletons": self.skeletons(),
            "visualization": self.visualization(),
            "inference_config": self.inference_config,
            "settings": self.settings(),
        }


__all__ = [
    "BUNDLE_VERSION",
    "DEFAULT_LOG_BUDGET",
    "DEFAULT_SETTINGS",
    "KINDS",
    "MIN_LOG_BUDGET",
    "MODEL",
    "SETTINGS_KEYS",
    "STORED",
    "Bundle",
    "check_kind",
    "check_name",
    "check_settings",
    "check_source",
    "check_stored",
    "default_name",
    "inside",
    "is_file_source",
    "read_json",
    "settings_problem",
    "shown",
    "write_json",
]
