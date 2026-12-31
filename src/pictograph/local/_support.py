"""What a site sends support when something goes wrong: ``pictograph local doctor --bundle FILE`` - one ``.tar.gz``.

::

    README.txt                 what it holds, and what it never holds
    doctor.json                doctor's own answer (every check)
    versions.json              this pictograph, Python, the system, the engine (its version line; the Linux + CUDA
                               image and Docker), the GPU and its driver
    environment.json           the PICTOGRAPH_LOCAL_* settings in effect (never the token, the source or a key)
    services.json              each service: what it runs (its source's password hidden), how it is, its last errors
    bundles/<kind>/<name>/
      bundle.json              the version it runs
      versions.json            every version kept
      settings.json            its settings, a source's password and every destination's path and query hidden
      secrets.json             its secrets' NAMES (never a value)
      runs.json                its newest runs' summaries (their errors with them)
      log-tail.jsonl           the last of its newest run's log: at most LOG_TAIL_RECORDS records, LOG_TAIL_BYTES

It never holds an API key, a token, or what a ``secrets.env`` holds: every word it writes passes one redaction (an
address's password, a ``pk_...`` key, a bearer or ``token=``), every destination keeps only its scheme, host and port,
and before anything is written each file is held to every secret this device has - the API key ``pictograph login``
kept, every value of every bundle's ``secrets.env`` - any of which found is cut out (``***``).
"""

from __future__ import annotations

import datetime as _dt
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from pictograph._version import __version__
from pictograph.local import _doctor, _engine
from pictograph.local._bundle import shown

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from pictograph.local._bundle import Bundle
    from pictograph.local._store import LocalHome

#: The most of a run's log a support bundle carries, per bundle.
LOG_TAIL_RECORDS = 200
LOG_TAIL_BYTES = 1 << 20
#: The newest runs' summaries it carries, per bundle.
RUNS_KEPT = 20
#: A secret shorter than this is not hunted for by its value (it would cut ordinary words): it never enters a support
#: bundle by any path - nothing here reads a secrets.env value but to hunt for it.
MIN_HUNTED = 6
#: The environment it says (never a token, a source or a key).
ENV_SAID = (
    "PICTOGRAPH_LOCAL_HOME",
    "PICTOGRAPH_LOCAL_MODE",
    "PICTOGRAPH_LOCAL_ENGINE",
    "PICTOGRAPH_LOCAL_CUDA_IMAGE",
    "PICTOGRAPH_LOCAL_CUDA_IMAGE_CONFIG",
    "PICTOGRAPH_LOCAL_DOCKER",
    "PICTOGRAPH_LOCAL_UI",
    "PICTOGRAPH_BASE_URL",
)
_KEY = re.compile(r"\bpk_(?:live|test|deploy|ingest)_[A-Za-z0-9_\-]+")
_BEARER = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=\-]+")
_TOKEN_PARAM = re.compile(r"(?i)([?&#](?:token|code|key|secret|signature|sig)=)[^&#\s\"']+")


def redact_text(text: str) -> str:
    """``text`` with an address's password, a ``pk_...`` key, a bearer, a ``token=`` / ``code=`` value hidden."""
    out = shown(text) or ""
    out = _KEY.sub("pk_***", out)
    out = _BEARER.sub(r"\1***", out)
    return _TOKEN_PARAM.sub(r"\1***", out)


def destination(url: str) -> str:
    """A destination as a support bundle says it: its scheme, host and port - its path and query (a webhook's path is
    often its secret) never."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return "***"
    return f"{parts.scheme}://{host}{port}/***" if host else "***"


def redact(value: Any) -> Any:
    """Every string in ``value`` through :func:`redact_text`."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, dict):
        return {str(k): redact(v) for k, v in value.items()}
    return value


def redact_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """A bundle's settings as support reads them: the source's password hidden, each output's and the heartbeat's
    address reduced to its scheme, host and port (secret_env stays: a NAME)."""
    out: dict[str, Any] = redact(dict(settings))
    outputs = out.get("outputs")
    if isinstance(outputs, list):
        for sink in outputs:
            if isinstance(sink, dict) and isinstance(sink.get("url"), str):
                sink["url"] = destination(sink["url"])
    health = out.get("health")
    beat = health.get("heartbeat") if isinstance(health, dict) else None
    if isinstance(beat, dict) and isinstance(beat.get("url"), str):
        beat["url"] = destination(beat["url"])
    return out


def _run(argv: list[str], timeout: float = 20) -> str | None:
    try:
        done = subprocess.run(  # noqa: S603 - fixed words of our own
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _linux_release(path: str = "/etc/os-release") -> str | None:
    """The system's name as its os-release file gives it, the file closed after."""
    try:
        with open(path, encoding="utf-8") as f:  # noqa: PTH123 - the system's own file
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        return None
    return None


def versions_facts(home: LocalHome) -> dict[str, Any]:
    """This pictograph, Python, the system, the engine, the GPU and its driver."""
    device = _doctor.device()
    facts: dict[str, Any] = {
        "pictograph": __version__,
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "system": device,
        "platform": platform.platform(),
        "kernel": platform.release(),
        "linux": _linux_release() if platform.system() == "Linux" else None,
        "mode": home.mode(),
        "engine": None,
        "cuda": None,
    }
    if device.get("system") == "macOS":
        try:
            facts["engine"] = _engine.version(_engine.find_engine())
        except Exception as e:  # a support bundle says what it could not read
            facts["engine"] = {"error": str(getattr(e, "message", e))}
    docker = os.environ.get(_engine.DOCKER_ENV, "").strip() or shutil.which("docker")
    gpu = (
        _run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
        )
        if shutil.which("nvidia-smi")
        else None
    )
    if docker or gpu:
        from pictograph.local._engine_image import runnable_image

        cuda: dict[str, Any] = {
            "image": _engine.cuda_image(),
            "gpus": gpu.splitlines() if gpu else None,
        }
        if docker:
            cuda["runs"] = runnable_image(docker)
            cuda["docker"] = _run([docker, "version", "--format", "{{json .}}"])
            info = _run([docker, "info", "--format", "{{json .}}"])
            try:
                parsed = json.loads(info) if info else None
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                cuda["docker_info"] = {
                    k: parsed.get(k)
                    for k in (
                        "ServerVersion",
                        "Driver",
                        "DriverStatus",
                        "Runtimes",
                        "DefaultRuntime",
                        "OperatingSystem",
                    )
                }
        cuda["jetson"] = device.get("jetson")
        facts["cuda"] = cuda
    return facts


def _runs(home: LocalHome, bundle: Bundle) -> list[dict[str, Any]]:
    out = []
    for folder in home.runs(bundle.kind, bundle.name)[:RUNS_KEPT]:
        summary = folder.summary() or {}
        out.append(
            {
                "run": folder.id,
                "ended": folder.ended,
                "summary": {k: summary.get(k) for k in list(summary)[:60]},
            }
        )
    return out


def _log_tail(home: LocalHome, bundle: Bundle) -> list[str]:
    """The last of its newest run's records, newest last: at most LOG_TAIL_RECORDS, LOG_TAIL_BYTES."""
    runs = home.runs(bundle.kind, bundle.name)
    if not runs:
        return []
    folder = runs[0]
    lines: list[str] = []
    size = 0
    try:
        entries = folder.batches()
    except OSError:
        return []
    for entry in reversed(entries):
        envelope = folder.envelope(entry, cache=False) or {}
        for record in reversed(envelope.get("records") or []):
            line = json.dumps(
                {"stream": entry.stream, "seq": entry.seq, "record": redact(record)},
                separators=(",", ":"),
            )
            if len(lines) >= LOG_TAIL_RECORDS or size + len(line) > LOG_TAIL_BYTES:
                return list(reversed(lines))
            lines.append(line)
            size += len(line) + 1
    return list(reversed(lines))


def _hunted(home: LocalHome, api_key: str | None) -> list[str]:
    """Every secret this device holds, to cut from whatever a support bundle would carry."""
    from pictograph.local._secrets import values

    found = [api_key] if api_key else []
    for bundle in home.bundles():
        found += list(values(bundle).values())
    return sorted({s for s in found if s and len(s) >= MIN_HUNTED}, key=len, reverse=True)


def _clean(data: bytes, hunted: Iterable[str]) -> bytes:
    text = data.decode("utf-8", "replace")
    for secret in hunted:
        text = text.replace(secret, "***")
    return text.encode("utf-8")


README = """Pictograph local's support bundle (`pictograph local doctor --bundle`).

This archive holds what support needs to see what this device runs and why something failed: doctor's checks, the
versions of pictograph, Python, the system, the engine and the GPU driver, each service's state and last errors, and for
each bundle the manifest, the versions, the settings, the names of the secrets, the newest runs' summaries and the end of
the newest run's log.

No API key, token or secret's value is ever inside: an address's password, a pk_ key, a bearer and a token= are hidden
in every word, each destination keeps only the scheme, host and port, and every file was checked against every secret of
this device before being written.
"""


def support_bundle(
    home: LocalHome,
    output: Path,
    *,
    doctor: dict[str, Any],
    api_key: Callable[[], str | None] | None = None,
) -> dict[str, Any]:
    """The support bundle written to ``output`` (a ``.tar.gz``, this user's alone): doctor's answer (``doctor``), the
    versions, the services, each bundle's manifest, settings, secrets' names, runs and log tail - every word redacted,
    every file held to every secret this device has. ``api_key``: the key ``pictograph login`` kept (hunted for, never
    written). Answers what it holds."""
    from pictograph.local._secrets import names
    from pictograph.local._service import Services
    from pictograph.local._versions import Versions

    files: dict[str, Any] = {
        "doctor.json": redact(doctor),
        "versions.json": redact(versions_facts(home)),
        "environment.json": {k: redact_text(os.environ[k]) for k in ENV_SAID if k in os.environ},
    }
    services = Services(home)
    said = []
    for record in services.records():
        described = services.describe(str(record.get("kind")), str(record.get("name"))) or {}
        said.append(
            {**redact(described), "errors": redact_text(services.errors(str(record.get("id"))))}
        )
    files["services.json"] = said
    bundles = []
    for bundle in home.bundles():
        at = f"bundles/{bundle.kind}/{bundle.name}"
        bundles.append(f"{bundle.kind}/{bundle.name}")
        files[f"{at}/bundle.json"] = redact(bundle.manifest)
        try:
            files[f"{at}/versions.json"] = redact(Versions(bundle.dir, bundle.kind).listing())
        except Exception as e:  # said, never fatal
            files[f"{at}/versions.json"] = {"error": str(e)}
        files[f"{at}/settings.json"] = redact_settings(bundle.settings())
        files[f"{at}/settings-error.json"] = {
            "error": redact_text(bundle.settings_error() or "") or None
        }
        files[f"{at}/secrets.json"] = {"names": names(bundle)}
        files[f"{at}/runs.json"] = redact(_runs(home, bundle))
        files[f"{at}/log-tail.jsonl"] = "\n".join(_log_tail(home, bundle))
    hunted = _hunted(home, api_key() if api_key is not None else None)
    output = output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_name(f".{output.name}.part")
    stamp = int(_dt.datetime.now(_dt.timezone.utc).timestamp())
    try:
        fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as raw, tarfile.open(fileobj=raw, mode="w:gz") as tar:
            for name, value in [("README.txt", README), *files.items()]:
                data = (
                    value.encode("utf-8")
                    if isinstance(value, str)
                    else (json.dumps(value, indent=2, sort_keys=True, default=str) + "\n").encode(
                        "utf-8"
                    )
                )
                data = _clean(data, hunted)
                info = tarfile.TarInfo(f"pictograph-local-support/{name}")
                info.size = len(data)
                info.mode = 0o600
                info.mtime = stamp
                tar.addfile(info, io.BytesIO(data))
        part.replace(output)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return {
        "output": str(output),
        "bytes": output.stat().st_size,
        "files": len(files) + 1,
        "bundles": bundles,
    }


__all__ = [
    "LOG_TAIL_BYTES",
    "LOG_TAIL_RECORDS",
    "destination",
    "redact",
    "redact_settings",
    "redact_text",
    "support_bundle",
]
