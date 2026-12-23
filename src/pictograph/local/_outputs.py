"""Where a local run sends its results, and how it tells it is alive: a bundle's ``outputs`` and ``health`` settings
(pictograph-local's README, "Settings"), checked here exactly as both engines check them as a session opens.

``outputs`` is a list of at most 8 sinks in PRT's MessageSinkSpec shape (pictograph-prt ``include/prt/core/spec.hpp``):

    webhook     url (http/https), [streams, max_queue, secret_env]
    mqtt        host, port, topic (no + or #), [streams, max_queue, config]
    redis       host, port, topic, [streams, max_queue, config]                  Linux + CUDA only
    amqp        host, port, topic, [streams, max_queue, config]                  Linux + CUDA only
    kafka       brokers (host:port[,host:port]), topic, [streams, max_queue, config]   Linux + CUDA only
    tcp, udp    host, port, [streams, max_queue]
    file        path (a file NAME under the bundle's outputs/ folder), [rotate_mb, streams, max_queue]

``streams`` is a non-empty subset of frames, events and stats (a local run's default: events); ``max_queue`` 16 to
65536 (default 1024); ``secret_env`` the NAME of an environment variable holding a webhook's signing secret (an engine
reads it from its environment, else from the bundle's ``secrets.env``); ``config`` a broker adapter's config file,
relative to the bundle's folder or absolute. ``websocket``, ``pictograph`` and ``stdout`` are the engine's own, never
an output. Any other key is refused (each type its own keys: another type's is refused); a key whose value is null is
passed over; a file name holding ``..`` anywhere is refused; a secret's name never starts with ``PRT_`` or
``PICTOGRAPH_LOCAL_`` (the engines' own); an empty list is null.

``health`` is ``{"no_frames_exit_s": null | 0 | 30..86400 (whole seconds), "heartbeat": null | {"url", "interval_s":
10..3600 (any number), "secret_env"}}`` - any other key refused, ``{}`` null: an engine with no frame for that long ends
(its service starts it again), and a heartbeat is POSTed every ``interval_s`` (default 60). These are the Linux + CUDA
engine's own checks (pictograph-local/cuda ``settings.py``), case for case.

A destination is never Pictograph's platform. Offline (rule 15: nothing leaves the machine - and an air-gapped site
still has its own network), a destination must be on this machine's own network: loopback, RFC 1918, 100.64/10,
link-local, IPv6 ULA or link-local, or a ``.local`` name - a host name is resolved, and each of its addresses must be.
"""

from __future__ import annotations

import ipaddress
import math
import re
import socket
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from pictograph.local._errors import LocalInputError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pictograph.local._store import LocalHome

#: The output types each engine sends to (LOCKSTEP the engines' own checks).
APPLE_TYPES = ("webhook", "mqtt", "tcp", "udp", "file")
CUDA_TYPES = (*APPLE_TYPES, "kafka", "redis", "amqp")
#: The engine's own, never an output: why, in words.
REFUSED_TYPES = {
    "websocket": "the engine's own socket (its live view and the local UI's)",
    "pictograph": "the platform's log: a local run logs on its own machine",
    "stdout": "the engine's own lines (a headless run prints them)",
}
MAX_OUTPUTS = 8
STREAMS = ("frames", "events", "stats")
#: What a sink sends when its ``streams`` says nothing: a local run's events (PRT's own default is frames and events).
DEFAULT_STREAMS = ("events",)
MAX_QUEUE = (16, 65536)
DEFAULT_MAX_QUEUE = 1024
ROTATE_MB = (0, 1_000_000)
NO_FRAMES_EXIT_S = (30, 86400)
HEARTBEAT_INTERVAL_S = (10, 3600)
DEFAULT_HEARTBEAT_INTERVAL_S = 60
_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
#: A control character, as the engines refuse one in a sink's words (C0 and DEL).
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_KAFKA_TOPIC = re.compile(r"^[A-Za-z0-9._-]{1,249}$")

_COMMON = frozenset({"type", "streams", "max_queue"})
#: Each type's keys (anything else is refused), and the ones it must have.
KEYS: dict[str, frozenset[str]] = {
    "webhook": _COMMON | {"url", "secret_env"},
    "mqtt": _COMMON | {"host", "port", "topic", "config"},
    "redis": _COMMON | {"host", "port", "topic", "config"},
    "amqp": _COMMON | {"host", "port", "topic", "config"},
    "kafka": _COMMON | {"brokers", "topic", "config"},
    "tcp": _COMMON | {"host", "port"},
    "udp": _COMMON | {"host", "port"},
    "file": _COMMON | {"path", "rotate_mb"},
}
REQUIRED: dict[str, tuple[str, ...]] = {
    "webhook": ("url",),
    "mqtt": ("host", "port", "topic"),
    "redis": ("host", "port", "topic"),
    "amqp": ("host", "port", "topic"),
    "kafka": ("brokers", "topic"),
    "tcp": ("host", "port"),
    "udp": ("host", "port"),
    "file": ("path",),
}
HEALTH_KEYS = frozenset({"no_frames_exit_s", "heartbeat", "metrics_dir"})
HEARTBEAT_KEYS = frozenset({"url", "interval_s", "secret_env"})

#: This machine's own network, for an offline machine's destinations (rule 15).
LOCAL_NETWORKS = tuple(
    ipaddress.ip_network(n)
    for n in (
        "127.0.0.0/8",  # loopback
        "10.0.0.0/8",  # RFC 1918
        "172.16.0.0/12",
        "192.168.0.0/16",
        "100.64.0.0/10",  # shared address space (carrier-grade NAT, a site's own overlay)
        "169.254.0.0/16",  # link-local
        "::1/128",
        "fc00::/7",  # unique local
        "fe80::/10",  # link-local
    )
)
#: The platform's own domain: never a destination.
PLATFORM_DOMAIN = "pictograph.io"


def engine_words(accelerator: str | None) -> str:
    """The engine a bundle runs on, as a person reads it."""
    return "Linux + CUDA" if accelerator == "cuda" else "macOS + Apple silicon"


def types_for(accelerator: str | None) -> tuple[str, ...]:
    return CUDA_TYPES if accelerator == "cuda" else APPLE_TYPES


def _and(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def resolve_host(host: str) -> list[str]:
    """Every address ``host`` resolves to (the system's resolver)."""
    found = socket.getaddrinfo(host, None)
    return sorted({str(info[4][0]) for info in found})


def _local_address(text: str) -> bool:
    try:
        ip = ipaddress.ip_address(text.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip.version == net.version and ip in net for net in LOCAL_NETWORKS)


def is_platform(host: str) -> bool:
    """Whether ``host`` is Pictograph's platform: ``pictograph.io`` and every name under it (LOCKSTEP the engines'
    ``_not_platform``)."""
    h = host.strip().strip("[]").rstrip(".").lower()
    return h == PLATFORM_DOMAIN or h.endswith(f".{PLATFORM_DOMAIN}")


def destination_problem(
    host: str, *, offline: bool, resolve: Callable[[str], Sequence[str]] | None = None
) -> str | None:
    """Why ``host`` may not be a destination, in words - Pictograph's platform (never), or, offline, a host off this
    machine's own network - else None. A host name is resolved offline (a ``.local`` name is the machine's own network
    by its name: mDNS answers it on the site's network alone). LOCKSTEP the engines' ``check_own_network``."""
    h = host.strip().strip("[]").rstrip(".").lower()
    if is_platform(host):
        return f"{host} is Pictograph's platform, never a destination of a local run's outputs"
    if not offline:
        return None
    if h == "localhost" or h.endswith(".local"):
        return None
    try:
        ipaddress.ip_address(h.split("%", 1)[0])
        literal = True
    except ValueError:
        literal = False
    if literal:
        if _local_address(h):
            return None
        return (
            f"{host} is not on this machine's own network, and an offline machine sends nothing beyond it "
            "(loopback, 10/8, 172.16/12, 192.168/16, 100.64/10, link-local, fc00::/7, or a .local name)"
        )
    try:
        addresses = list((resolve or resolve_host)(h))
    except (OSError, UnicodeError) as e:
        return (
            f"{host} could not be resolved ({e}): offline, a destination is a host this machine's own network "
            "answers for"
        )
    off = [a for a in addresses if not _local_address(a)]
    if not addresses or off:
        return (
            f"{host} resolves to {', '.join(off or ['nothing'])}, beyond this machine's own network: an offline "
            "machine sends nothing beyond it"
        )
    return None


def _refuse(message: str, *, fix: str | None = None) -> LocalInputError:
    return LocalInputError(message, code="invalid_settings", fix=fix)


def _text(value: Any, where: str, what: str = "text") -> str:
    """Non-empty text with no control character (C0 or DEL), as the engines take it."""
    if not isinstance(value, str) or not value or _CONTROL.search(value):
        raise _refuse(
            f"{where} is {what}: not empty, no control character (a line break, a tab, a NUL)."
        )
    return value


def _number(value: Any) -> int | None:
    """A whole number - an integer, or a number with no fraction (``60.0``) - never a boolean; else None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if isinstance(value, float) and (not math.isfinite(value) or value != int(value)):
        return None
    return int(value)


def _whole(value: Any, where: str, low: int, high: int) -> int:
    found = _number(value)
    if found is None or not low <= found <= high:
        raise _refuse(f"{where} is a whole number from {low} to {high}, not {value!r}.")
    return found


def _host(value: Any, where: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or _CONTROL.search(value)
        or any(c.isspace() for c in value)
    ):
        raise _refuse(f"{where} is a host name or an address, not {value!r}.")
    return value


def _url(value: Any, where: str) -> tuple[str, str]:
    """``value`` as an ``http://`` or ``https://`` URL (the scheme written lower case, as PRT's webhook rule takes it)
    with a host: (the URL, its host)."""
    words = f"{where} is an http:// or https:// address, not {value!r}."
    if (
        not isinstance(value, str)
        or not value.startswith(("http://", "https://"))
        or _CONTROL.search(value)
        or any(c.isspace() for c in value)
    ):
        raise _refuse(words)
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018 - a port that is no number raises here
    except ValueError:
        raise _refuse(words) from None
    if not parts.hostname:
        raise _refuse(words)
    return value, parts.hostname


#: The names an engine keeps for itself: PRT's (a run's control bearer) and the engines' own.
RESERVED_ENV = ("PRT_", "PICTOGRAPH_LOCAL_")


def _env_name(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _ENV_NAME.match(value):
        raise _refuse(
            f"{where} is the NAME of an environment variable (A-Z, 0-9 and _, not starting with a digit), not "
            f"{value!r}: its value lives in that variable or in the bundle's secrets.env "
            "(`pictograph local ... secret set`), never in the settings."
        )
    if value.startswith(RESERVED_ENV):
        raise _refuse(
            f"{where}: {value} is a name the engine keeps for itself (PRT_..., PICTOGRAPH_LOCAL_...)."
        )
    return value


def _streams(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise _refuse(f"{where} is a list of {', '.join(STREAMS)} (at least one).")
    if any(s not in STREAMS for s in value) or len(set(value)) != len(value):
        raise _refuse(f"{where} names each of {', '.join(STREAMS)} at most once, not {value!r}.")
    return list(value)


def broker_hosts(words: str) -> list[str]:
    """A Kafka sink's ``brokers`` - ``host:port[,host:port]``, an IPv6 address as ``[addr]:port`` - read as PRT reads it
    (each item trimmed of spaces, its port the digits after its last ``:``): each broker's host. ValueError naming the
    item that is not host:port. LOCKSTEP the engines' ``broker_list``."""
    hosts: list[str] = []
    for raw in words.split(","):
        item = raw.strip(" ")
        host, colon, port = item.rpartition(":")
        if host.startswith("[") and host.endswith("]") and len(host) >= 2:
            host = host[1:-1]
        if not colon or not host or not port.isdigit() or not 0 < int(port) <= 65535:
            raise ValueError(f"{item!r} is not host:port")
        hosts.append(host)
    return hosts


def _brokers(value: Any, where: str) -> tuple[str, list[str]]:
    words = _text(value, where, "host:port[,host:port]")
    try:
        return words, broker_hosts(words)
    except ValueError as e:
        raise _refuse(f"{where} is host:port[,host:port]: {e}.") from None


def check_output(
    sink: Any,
    where: str,
    *,
    accelerator: str | None,
    offline: bool,
    resolve: Callable[[str], Sequence[str]] | None = None,
) -> dict[str, Any]:
    """One sink, checked as the engines check it (LOCKSTEP their ``_sink``); what is kept: its values as given, a number
    made whole, a key whose value is null left out (the engines pass one over)."""
    if not isinstance(sink, dict):
        raise _refuse(f'{where} is an object, {{"type": ...}}.')
    kind = sink.get("type")
    allowed = types_for(accelerator)
    if kind is None:
        raise _refuse(f"{where} names no type: {_and(allowed)}.")
    if not isinstance(kind, str):
        raise _refuse(f"{where}.type is the output's type ({_and(allowed)}), not {kind!r}.")
    if kind in REFUSED_TYPES:
        raise _refuse(f"{where}: {kind!r} is {REFUSED_TYPES[str(kind)]}, never an output.")
    if kind not in CUDA_TYPES:
        raise _refuse(
            f"{where}: {kind!r} is not an output type. This bundle's engine ({engine_words(accelerator)}) sends to "
            f"{_and(allowed)}."
        )
    if kind not in allowed:
        raise _refuse(
            f"{where}: {kind} outputs run on Linux + CUDA; this bundle runs on {engine_words(accelerator)}, whose "
            f"engine sends to {_and(allowed)}."
        )
    unknown = sorted(set(sink) - KEYS[kind])
    if unknown:
        raise _refuse(
            f"{where}: a {kind} output takes {', '.join(sorted(KEYS[kind] - {'type'}))}; not "
            f"{', '.join(map(repr, unknown))}."
        )
    missing = [k for k in REQUIRED[kind] if sink.get(k) is None]
    if missing:
        raise _refuse(f"{where}: a {kind} output needs {_and(missing)}.")
    given = {k: v for k, v in sink.items() if v is not None}
    out: dict[str, Any] = {"type": kind}
    hosts: list[tuple[str, str]] = []
    if "url" in given:
        out["url"], host = _url(given["url"], f"{where}.url")
        hosts.append((f"{where}.url", host))
    if "host" in given:
        out["host"] = _host(given["host"], f"{where}.host")
        hosts.append((f"{where}.host", out["host"]))
    if "port" in given:
        out["port"] = _whole(given["port"], f"{where}.port", 1, 65535)
    if "topic" in given:
        topic = _text(given["topic"], f"{where}.topic", "the topic it publishes to")
        if kind == "mqtt" and any(c in topic for c in "+#"):
            raise _refuse(f"{where}.topic is where it publishes: it holds no MQTT wildcard + or #.")
        if kind == "kafka" and (not _KAFKA_TOPIC.match(topic) or topic in (".", "..")):
            raise _refuse(
                f"{where}.topic is a Kafka topic: letters, digits, '.', '_' and '-', at most 249."
            )
        out["topic"] = topic
    if "brokers" in given:
        out["brokers"], hosts_of = _brokers(given["brokers"], f"{where}.brokers")
        hosts += [(f"{where}.brokers", h) for h in hosts_of]
    if "path" in given:
        name = given["path"] if isinstance(given["path"], str) else ""
        if (
            not name
            or name == "."
            or "/" in name
            or ".." in name
            or _CONTROL.search(name)
            or len(name.encode("utf-8", "surrogateescape")) > 255
        ):
            raise _refuse(
                f"{where}.path is a file's NAME (no '/', no '..', at most 255 bytes): the file lies in the bundle's "
                "outputs/ folder."
            )
        out["path"] = name
    if "rotate_mb" in given:
        out["rotate_mb"] = _whole(given["rotate_mb"], f"{where}.rotate_mb", *ROTATE_MB)
    if "streams" in given:
        out["streams"] = _streams(given["streams"], f"{where}.streams")
    if "max_queue" in given:
        out["max_queue"] = _whole(given["max_queue"], f"{where}.max_queue", *MAX_QUEUE)
    if "secret_env" in given:
        out["secret_env"] = _env_name(given["secret_env"], f"{where}.secret_env")
    if "config" in given:
        out["config"] = _text(
            given["config"],
            f"{where}.config",
            "the adapter's config file: a path, relative to the bundle's folder or absolute",
        )
    for at, host in hosts:
        problem = destination_problem(host, offline=offline, resolve=resolve)
        if problem is not None:
            raise _refuse(
                f"{at}: {problem}.",
                fix="`pictograph local mode connected` lets it reach beyond this machine's network."
                if offline and "platform" not in problem
                else None,
            )
    return out


def check_outputs(
    value: Any,
    *,
    accelerator: str | None,
    offline: bool = False,
    resolve: Callable[[str], Sequence[str]] | None = None,
) -> list[dict[str, Any]] | None:
    """A bundle's ``outputs``, checked (None: none - null, or an empty list, as the engines read it)."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise _refuse("`outputs` is a list of outputs, or null.")
    if len(value) > MAX_OUTPUTS:
        raise _refuse(f"`outputs` holds at most {MAX_OUTPUTS} outputs, not {len(value)}.")
    return [
        check_output(s, f"outputs[{i}]", accelerator=accelerator, offline=offline, resolve=resolve)
        for i, s in enumerate(value)
    ] or None


def check_health(
    value: Any, *, offline: bool = False, resolve: Callable[[str], Sequence[str]] | None = None
) -> dict[str, Any] | None:
    """A bundle's ``health``, checked as the engines check it (LOCKSTEP their ``_health``). None for none - null or
    ``{}``. ``no_frames_exit_s`` 0 is kept as 0: off, as the engines read it - and, unlike null, a word a service's
    start honours (it passes no ``--watchdog`` that would win over it)."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise _refuse(
            '`health` is {"no_frames_exit_s": ..., "heartbeat": ..., "metrics_dir": ...}, or null.'
        )
    unknown = sorted(set(value) - HEALTH_KEYS)
    if unknown:
        raise _refuse(
            f"`health` takes no_frames_exit_s, heartbeat and metrics_dir; not {', '.join(map(repr, unknown))}."
        )
    out: dict[str, Any] = {}
    seconds = value.get("no_frames_exit_s")
    if seconds is not None:
        found = _number(seconds)
        if found == 0:
            out["no_frames_exit_s"] = 0
        elif found is None or not NO_FRAMES_EXIT_S[0] <= found <= NO_FRAMES_EXIT_S[1]:
            raise _refuse(
                f"health.no_frames_exit_s is whole seconds, {NO_FRAMES_EXIT_S[0]} to {NO_FRAMES_EXIT_S[1]} "
                f"(0 or null: off), not {seconds!r}."
            )
        else:
            out["no_frames_exit_s"] = found
    beat = value.get("heartbeat")
    if beat is not None:
        if not isinstance(beat, dict):
            raise _refuse('`health.heartbeat` is {"url", "interval_s", "secret_env"}, or null.')
        extra = sorted(set(beat) - HEARTBEAT_KEYS)
        if extra:
            raise _refuse(
                "`health.heartbeat` takes url, interval_s and secret_env; not "
                f"{', '.join(map(repr, extra))}."
            )
        if beat.get("url") is None:
            raise _refuse("`health.heartbeat` needs its url.")
        url, host = _url(beat["url"], "health.heartbeat.url")
        problem = destination_problem(host, offline=offline, resolve=resolve)
        if problem is not None:
            raise _refuse(f"health.heartbeat.url: {problem}.")
        kept: dict[str, Any] = {"url": url}
        interval = beat.get("interval_s")
        if interval is not None:
            if (
                isinstance(interval, bool)
                or not isinstance(interval, int | float)
                or not math.isfinite(interval)
                or not HEARTBEAT_INTERVAL_S[0] <= interval <= HEARTBEAT_INTERVAL_S[1]
            ):
                raise _refuse(
                    f"health.heartbeat.interval_s is seconds, {HEARTBEAT_INTERVAL_S[0]} to "
                    f"{HEARTBEAT_INTERVAL_S[1]} (null: {DEFAULT_HEARTBEAT_INTERVAL_S}), not {interval!r}."
                )
            kept["interval_s"] = int(interval) if float(interval).is_integer() else float(interval)
        if beat.get("secret_env") is not None:
            kept["secret_env"] = _env_name(beat["secret_env"], "health.heartbeat.secret_env")
        out["heartbeat"] = kept
    folder = value.get("metrics_dir")
    if folder is not None:
        # node_exporter's textfile folder, where the engine writes its bundle's Prometheus file (LOCKSTEP the engines'
        # metrics): an absolute folder, `~` taken as this user's home; a Linux + CUDA container is handed it, written
        if not isinstance(folder, str) or not folder.strip() or "\x00" in folder:
            raise _refuse(
                "health.metrics_dir is an absolute folder (node_exporter's textfile directory), or null."
            )
        expanded = str(Path(folder.strip()).expanduser())
        if not Path(expanded).is_absolute():
            raise _refuse(
                f"health.metrics_dir is an absolute folder (node_exporter's textfile directory), not {folder!r}."
            )
        out["metrics_dir"] = expanded
    return out or None


def contract_problem(
    values: Mapping[str, Any], *, accelerator: str | None
) -> tuple[str, str] | None:
    """The first of a settings file's ``outputs`` / ``health`` an engine would refuse as a session opens - ``(key, why)``
    - else None (their shape alone: a destination's network is the engine's to check against its own mode)."""
    for key in ("outputs", "health"):
        if values.get(key) is None:
            continue
        try:
            if key == "outputs":
                check_outputs(
                    values[key], accelerator=accelerator, resolve=lambda _h: ["127.0.0.1"]
                )
            else:
                check_health(values[key], resolve=lambda _h: ["127.0.0.1"])
        except LocalInputError as e:
            return key, e.message
    return None


def destinations(outputs: Any, health: Any) -> list[str]:
    """Every host a bundle's outputs and heartbeat name."""
    hosts: list[str] = []
    for sink in outputs if isinstance(outputs, list) else []:
        if not isinstance(sink, dict):
            continue
        if isinstance(sink.get("host"), str):
            hosts.append(sink["host"])
        if isinstance(sink.get("url"), str):
            try:
                found = urlsplit(sink["url"]).hostname
            except ValueError:
                found = None
            if found:
                hosts.append(found)
        if isinstance(sink.get("brokers"), str):
            for item in sink["brokers"].split(","):
                host = item.strip().rpartition(":")[0].strip("[]")
                if host:
                    hosts.append(host)
    beat = health.get("heartbeat") if isinstance(health, dict) else None
    if isinstance(beat, dict) and isinstance(beat.get("url"), str):
        try:
            found = urlsplit(beat["url"]).hostname
        except ValueError:
            found = None
        if found:
            hosts.append(found)
    return hosts


def offline_refusals(
    home: LocalHome, *, resolve: Callable[[str], Sequence[str]] | None = None
) -> list[str]:
    """Each destination of each bundle here that an offline machine would refuse (``"deployment street: ..."``): the
    switch to offline is refused while one is named, so no running engine is left sending beyond the machine's
    network."""
    out: list[str] = []
    for bundle in home.bundles():
        settings = bundle.settings()
        for host in destinations(settings.get("outputs"), settings.get("health")):
            problem = destination_problem(host, offline=True, resolve=resolve)
            if problem is not None:
                out.append(f"{bundle.kind} {bundle.name}: {problem}")
    return out


def on_loopback(host: str) -> bool:
    """Whether a destination is this machine's own loopback (a Linux + CUDA container reaches it through Docker's host
    gateway)."""
    h = host.strip().strip("[]").lower()
    if h == "localhost" or h.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(h.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


__all__ = [
    "APPLE_TYPES",
    "CUDA_TYPES",
    "DEFAULT_STREAMS",
    "MAX_OUTPUTS",
    "REFUSED_TYPES",
    "check_health",
    "check_output",
    "check_outputs",
    "contract_problem",
    "destination_problem",
    "destinations",
    "engine_words",
    "offline_refusals",
    "on_loopback",
    "types_for",
]
