"""This device in its organization's fleet: its enrollment and its license (ROADMAP Program P, E3 "fleet and the device
license"; pictograph-local/README.md "This device's license").

``pictograph local device enroll | status | remove`` keep one folder of the home, which the engines read::

    <home>/device/         0700, this user's alone
      device.json          0600, written as the device is enrolled: {"schema": 1, "id", "name", "org", "device_key",
                           "platform", "token", "license", "api", "enrolled_at"} - enrolling again rotates it, and
                           `device remove` deletes the folder
      status.json          0600, at each connected moment (an enrollment, `device status`, an engine's heartbeat to the
                           platform): {"license_status": "active" | "revoked", "checked_at", "by": "enroll" | "status" |
                           "heartbeat"}

Both files are written whole or not at all (a temporary file renamed over the old). The engines find the folder by
``PICTOGRAPH_LOCAL_DEVICE_DIR``, which the SDK names for every run, hub session and service (a Linux + CUDA container is
given the folder read-write at the same path).

A license is VALID when ``device.json`` is here, its license verifies with the embedded key
(:mod:`pictograph.local._license`), names this device's own hardware key and this engine's platform, and ``status.json``
does not say revoked - LOCKSTEP the engines (``LocalLicense.swift``, ``license.py``). It covers the bundle's ``outputs``
(every sink) and ``health.heartbeat`` to a URL of the user's own; everything else is free. An enrolled, connected
device's engines send their heartbeats to the platform with its token: the one background call, opted into by enrolling
(local rule 15).
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import platform as _platform
import re
import shutil
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pictograph.exceptions import (
    DOCS_BASE,
    AuthError,
    ForbiddenError,
    NotFoundError,
    PaymentRequiredError,
)
from pictograph.local import _engine, _license
from pictograph.local._bundle import write_json
from pictograph.local._errors import LocalConflictError, LocalInputError, LocalNotFoundError

if TYPE_CHECKING:
    from pictograph.client import Client
    from pictograph.local._store import LocalHome

#: Where an engine finds this device's folder (the SDK names it for every run, hub session and service:
#: :func:`pictograph.local._engine.engine_command`). LOCKSTEP the engines' own.
DEVICE_DIR_ENV = _engine.DEVICE_DIR_ENV
FOLDER = "device"
DEVICE_FILE = "device.json"
STATUS_FILE = "status.json"
#: ``device.json``'s own version.
SCHEMA = 1
#: A device's hardware key: the first 16 hex of SHA-256 over this salt then the operating system's own id for it (a
#: Mac's IOPlatformUUID, as ``ioreg`` prints it; Linux's ``/etc/machine-id``) - the heartbeat's ``device.id``, LOCKSTEP
#: both engines' (``DeviceIdentity``, ``health.device``).
SALT = "pictograph-local-device-v1"
#: Linux's own id for this computer (systemd's file, by its own name).
OS_ID_FILE = Path("/etc/machine-id")
IOREG = "/usr/sbin/ioreg"
#: What a license check finds: ``active`` (valid), or why not.
STATES = ("active", "missing", "invalid", "other_device", "revoked")
#: What ``status.json`` says, and who said it.
LICENSE_STATUSES = ("active", "revoked")
STATUS_BY = ("enroll", "status", "heartbeat")
#: What an organization's devices cost, in lockstep with the platform's own two constants (a test holds them equal):
#: every price said here is made of these.
FREE_DEVICES = 10
MONTHLY_PRICE = "$9.99 a month"
#: The price, word for word (Noah, 2026-12-05), wherever one is stated.
PRICE_WORDS = f"first {FREE_DEVICES} devices free, {MONTHLY_PRICE} for each additional device"
#: The platform's 402 of a new device that costs money, until its enrollment accepts the charge, and what it says here.
CHARGE_CODE = "device_charge_not_accepted"
CHARGE_WORDS = f"Your first {FREE_DEVICES} devices are enrolled. This one costs {MONTHLY_PRICE}."
#: What an enrolled device costs, by the platform's ``billing``.
BILLING_WORDS = {
    "free": f"Free: one of your first {FREE_DEVICES} devices.",
    "monthly": f"{MONTHLY_PRICE}.",
    "contract": "Billed by your organization's contract.",
}
LICENSE_DOCS = f"{DOCS_BASE}/pictograph-local#your-devices-license"
#: What to do, in every refusal's words: the engines' and the SDK's alike.
ENROLL_WORDS = (
    "Outputs and heartbeats need this device's license: run `pictograph local device enroll` "
    f"({PRICE_WORDS})"
)
#: The platform's routes: the developer API's devices (an API key's: enroll and list, then one by its id: get and
#: remove), and an engine's heartbeat (the device's token).
DEVICES_PATH = "/api/v1/developer/local/devices"
HEARTBEAT_PATH = "/api/v1/local/devices/heartbeat"
#: The prefix of a device's token, as the platform makes one.
TOKEN_PREFIX = "pk_device_"  # noqa: S105 - a prefix, never a token
_OS_ID = re.compile(r"[0-9a-f]{32}")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+_-]{0,63}")


# ------------------------------------------------------------------------------------------------------- this device


def folder(home: LocalHome) -> Path:
    """This device's folder in ``home``: ``<home>/device`` (``LocalHome.device_dir``)."""
    return home.device_dir


def make_folder(home: LocalHome) -> Path:
    """This device's folder made - the home first, both this user's alone (0700) - and answered."""
    home.make(home.root)
    found = folder(home)
    found.mkdir(mode=0o700, exist_ok=True)
    with contextlib.suppress(OSError):
        found.chmod(0o700)
    return found


def key_of(os_id: str) -> str:
    """The hardware key of a device whose operating system's own id for it is ``os_id``."""
    return hashlib.sha256((SALT + os_id).encode("utf-8")).hexdigest()[:16]


def _platform_uuid() -> str | None:
    """A Mac's IOPlatformUUID, as ``ioreg`` prints it (upper case, with hyphens); None when it cannot be read."""
    try:
        done = subprocess.run(  # noqa: S603 - the system's own ioreg at its path, fixed words
            [IOREG, "-rd1", "-c", "IOPlatformExpertDevice"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.search(r'"IOPlatformUUID"\s*=\s*"([0-9A-Fa-f-]{36})"', done.stdout)
    return found.group(1) if found else None


def _linux_id() -> str | None:
    """Linux's own id for this computer (``/etc/machine-id``: 32 lowercase hex); None when it holds none."""
    try:
        raw = OS_ID_FILE.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return raw if _OS_ID.fullmatch(raw) else None


def device_key() -> str | None:
    """This device's hardware key (its heartbeats' ``device.id``), or None when its operating system's id for it cannot
    be read: a license is never bound to a host's name, which anyone may give any device."""
    system = _platform.system()
    own = _platform_uuid() if system == "Darwin" else _linux_id() if system == "Linux" else None
    return key_of(own) if own else None


def this_platform() -> str | None:
    """The platform a license of this device names: ``silicon`` (macOS + Apple silicon), ``jetson`` (a Jetson) or
    ``cuda`` (any other Linux computer: Linux + CUDA); None for a device Pictograph local does not run on."""
    from pictograph.local import _doctor

    found = _doctor.device()
    if found.get("apple_silicon"):
        return "silicon"
    if found.get("system") == "Linux":
        return "jetson" if _engine.jetson_release() is not None else "cuda"
    return None


def default_name() -> str:
    """What an enrollment names this device when no ``--name`` is given: its host name, short (``hostname -s``: the
    domain a network adds - ``.local``, ``.lan`` - left off)."""
    found = socket.gethostname().strip().split(".", 1)[0].strip()
    return found[:100] or "device"


# ------------------------------------------------------------------------------------------------------- the files


def now_iso() -> str:
    """Now, as the device's files say a time: ISO 8601 in UTC, to the second, ending in ``Z``."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read(path: Path) -> Any:
    """A file's JSON; None when it is not there. ValueError (in words) when it cannot be read."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise ValueError(f"{path.name} cannot be read ({e})") from None


def read_device(where: Path) -> dict[str, Any] | None:
    """``device.json`` in ``where``; None when there is none. :class:`LocalInputError` when it cannot be read."""
    try:
        found = _read(where / DEVICE_FILE)
    except ValueError as e:
        raise LocalInputError(f"This device's {e}.", code="unreadable_device") from None
    if found is not None and not isinstance(found, dict):
        raise LocalInputError(
            f"This device's {DEVICE_FILE} is not a JSON object.", code="unreadable_device"
        )
    return found


def read_status(where: Path) -> dict[str, Any] | None:
    """``status.json`` in ``where``; None when there is none or it cannot be read (it then says no revocation)."""
    try:
        found = _read(where / STATUS_FILE)
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def write_status(where: Path, license_status: str, by: str) -> dict[str, Any]:
    """``status.json`` written whole (a rename, 0600): what the platform said of the license, when, at whose asking."""
    if license_status not in LICENSE_STATUSES or by not in STATUS_BY:
        raise ValueError(f"a license's status is active or revoked, said by {', '.join(STATUS_BY)}")
    status = {"license_status": license_status, "checked_at": now_iso(), "by": by}
    write_json(where / STATUS_FILE, status)
    return status


def shown(device: dict[str, Any] | None) -> dict[str, Any] | None:
    """``device.json`` as it is shown - a line, ``--json``, doctor - never its token or its license."""
    if device is None:
        return None
    return {k: v for k, v in device.items() if k not in ("token", "license")}


# ------------------------------------------------------------------------------------------------------- the check


@dataclass(frozen=True)
class LicenseCheck:
    """What a license check found: ``state`` (``active``: valid; else ``missing``, ``invalid``, ``other_device`` or
    ``revoked``), the words saying what to do when it is not valid, why an ``invalid`` one is, and the files as read."""

    state: str
    words: str | None = None
    why: str | None = None
    device: dict[str, Any] | None = None
    status: dict[str, Any] | None = None

    @property
    def active(self) -> bool:
        return self.state == "active"


#: What each state says before what to do: LOCKSTEP the engines' (``LocalLicense.leads``, ``license.LEADS``).
LEADS = {
    "missing": "",
    "invalid": "This device's license does not hold here: {why}. ",
    "other_device": "The license here is another device's: it names another device's hardware. ",
    "revoked": "This device's license is revoked: the device was removed from its organization, or its "
    "subscription ended. ",
}


def words_for(state: str, why: str | None = None) -> str | None:
    """What a state says, then what to do (the engines say the same, and that their run goes on without them)."""
    if state == "active":
        return None
    return LEADS[state].format(why=why or "it cannot be read") + ENROLL_WORDS + "."


def check(where: Path | None, *, device_key: str | None, platform: str | None) -> LicenseCheck:
    """The license in ``where`` (this device's folder) as this device (``device_key``, ``platform``) holds it, in one
    order every verifier keeps: no ``device.json`` is ``missing``; one that cannot be read, a license whose signature
    does not verify, a device whose own id cannot be read or a license of another platform is ``invalid``; another
    device's key is ``other_device``; ``status.json`` saying revoked is ``revoked``; else ``active``."""

    def found(state: str, why: str | None = None, **kept: Any) -> LicenseCheck:
        return LicenseCheck(state, words_for(state, why), why, **kept)

    if where is None or not (where / DEVICE_FILE).exists():
        return found("missing")
    try:
        device = read_device(where)
    except LocalInputError as e:
        return found("invalid", e.message.rstrip("."))
    if device is None:
        return found("missing")
    if device.get("schema") != SCHEMA:
        return found("invalid", f"{DEVICE_FILE} is not a schema {SCHEMA} file", device=device)
    try:
        payload = _license.verify(device.get("license"))
    except _license.InvalidLicenseError as e:
        return found("invalid", str(e), device=device)
    if device_key is None:
        return found("invalid", "this device's own id cannot be read", device=device)
    if payload["device_key"] != device_key:
        return found("other_device", device=device)
    if payload["platform"] != platform:
        return found(
            "invalid",
            f"it is a license for {payload['platform']}, and this device is {platform or 'neither'}",
            device=device,
        )
    status = read_status(where)
    if status is not None and status.get("license_status") == "revoked":
        return found("revoked", device=device, status=status)
    return found("active", device=device, status=status)


def check_here(home: LocalHome) -> LicenseCheck:
    """This device's license, as this device holds it (its own id read only when there is a license to hold it to:
    doctor asks every time, and ``ioreg`` is a process)."""
    where = folder(home)
    if not (where / DEVICE_FILE).exists():
        return check(where, device_key=None, platform=None)
    return check(where, device_key=device_key(), platform=this_platform())


# ------------------------------------------------------------------------------------------------------- the platform


def checkout_url(error: PaymentRequiredError) -> str | None:
    """The Checkout a 402 hands out (its envelope's ``details``, else its ``detail``)."""
    body = error.response if isinstance(error.response, dict) else {}
    envelope = body.get("error") if isinstance(body.get("error"), dict) else {}
    for place in (
        envelope.get("details") if isinstance(envelope, dict) else None,
        body.get("detail"),
        body,
    ):
        if isinstance(place, dict) and isinstance(place.get("checkout_url"), str):
            return str(place["checkout_url"])
    return None


def _costs_money(error: PaymentRequiredError) -> PaymentRequiredError:
    """An enrollment's 402 in this SDK's words: the charge nothing accepted, or the Checkout that adds a card."""
    if error.code == CHARGE_CODE:
        words, fix = CHARGE_WORDS, "Add --yes to enroll this device at that price."
    else:
        words = f"{PRICE_WORDS[0].upper()}{PRICE_WORDS[1:]}. Finish checkout to add this one: " + (
            checkout_url(error) or "the app's Plan settings"
        )
        # Checkout shows the price and takes the card: the command that follows it is not asked again
        fix = "Then run `pictograph local device enroll --yes`."
    return PaymentRequiredError(
        words,
        status_code=error.status_code,
        code=error.code or "device_license_required",
        request_id=error.request_id,
        response=error.response,
        fix=fix,
        docs_url=LICENSE_DOCS,
    )


def _refused_key(error: AuthError | ForbiddenError, doing: str) -> LocalConflictError:
    said = error.message.rstrip(".")
    return LocalConflictError(
        f"{doing} needs an admin's API key of the organization ({said}).",
        code="admin_key_required",
        fix="Use an API key an owner or an admin of the organization made: `pictograph login`, PICTOGRAPH_API_KEY or "
        "--api-key.",
    )


def engine_version(platform: str) -> str | None:
    """The engine version this device runs, as an enrollment tells the platform: the Mac's engine's own (its
    ``version`` line), or the version the Linux + CUDA image this SDK pins is tagged; None when it cannot say."""
    found: str | None = None
    if platform == "silicon":
        with contextlib.suppress(Exception):
            found = str(_engine.version(_engine.find_engine()).get("version") or "") or None
    else:
        tag = re.search(r":([0-9A-Za-z][0-9A-Za-z.+_-]{0,63})(?:@|$)", _engine.cuda_image())
        found = tag.group(1) if tag else None
    return found if found and _VERSION.fullmatch(found) else None


def _sdk_version() -> str:
    from pictograph._version import __version__

    return __version__


def enroll(
    client: Client, home: LocalHome, *, name: str | None = None, accept_charge: bool = False
) -> dict[str, Any]:
    """This device enrolled in the API key's organization (an admin's: a device is billed) and its folder written:
    ``device.json`` with its token and license, ``status.json`` as the platform answered. Enrolling again rotates its
    token and license (the platform keeps one device a hardware key). A new device that costs money is refused with
    its price (:class:`PaymentRequiredError`, ``CHARGE_CODE``) and nothing written, unless ``accept_charge``. Answers
    what was written (never the token), what the device costs (``billing``) and whether the license holds here."""
    home.require_connected("Enrolling this device")
    platform = this_platform()
    from pictograph.local import _doctor

    if platform is None or _doctor.device_accelerator() is None:
        raise LocalConflictError(
            "This device runs no Pictograph local engine: it runs on macOS + Apple silicon, and on Linux + CUDA (an "
            "NVIDIA GPU and Docker).",
            code="unsupported_device",
            fix="`pictograph local doctor` says what this device needs.",
        )
    problem = _engine.silicon_problem() if platform == "silicon" else None
    if problem is not None:
        reason, fix = problem
        raise LocalConflictError(reason, code="unsupported_device", fix=fix)
    key = device_key()
    if key is None:
        own = "its IOPlatformUUID" if platform == "silicon" else str(OS_ID_FILE)
        raise LocalConflictError(
            f"This device's own id cannot be read ({own}): a license is bound to it.",
            code="no_device_id",
            fix="On Linux, `systemd-machine-id-setup` writes the id.",
        )
    chosen = (name if name is not None else default_name()).strip()
    if not chosen or len(chosen) > 100 or _CONTROL.search(chosen):
        raise LocalInputError(
            "A device's name is 1 to 100 characters, no control character.", code="invalid_name"
        )
    body: dict[str, Any] = {
        "name": chosen,
        "platform": platform,
        "device_key": key,
        "engine_version": engine_version(platform),
        "sdk_version": _sdk_version(),
    }
    if accept_charge:
        body["accept_charge"] = True
    where = folder(home)
    try:
        before = read_device(where)
    except LocalInputError:
        before = None
    try:
        answer = client._transport.request("POST", DEVICES_PATH, json=body)
    except PaymentRequiredError as e:
        raise _costs_money(e) from None
    except (AuthError, ForbiddenError) as e:
        raise _refused_key(e, "Enrolling a device") from None
    except NotFoundError:
        raise LocalConflictError(
            "The platform does not enroll devices for this organization yet.",
            code="devices_unavailable",
            fix="Ask Pictograph support (support@pictograph.io) to open devices to your organization.",
        ) from None
    data = answer.get("data") if isinstance(answer, dict) else None
    device = data.get("device") if isinstance(data, dict) else None
    token = data.get("token") if isinstance(data, dict) else None
    license_ = data.get("license") if isinstance(data, dict) else None
    if (
        not isinstance(device, dict)
        or not isinstance(token, str)
        or not token.startswith(TOKEN_PREFIX)
        or not isinstance(license_, dict)
        or not isinstance(license_.get("payload"), dict)
    ):
        raise LocalConflictError(
            "The platform's answer to the enrollment is not one this SDK reads: upgrade the SDK (pip "
            "install -U pictograph).",
            code="unreadable_enrollment",
        )
    payload = license_["payload"]
    written = {
        "schema": SCHEMA,
        "id": str(device.get("id") or payload.get("device") or ""),
        "name": str(device.get("name") or chosen),
        "org": str(payload.get("org") or ""),
        "device_key": key,
        "platform": platform,
        "token": token,
        "license": license_,
        "api": client._config.base_url.rstrip("/"),
        "enrolled_at": now_iso(),
    }
    # the token is shown this once: it is kept before anything else is made of the answer
    make_folder(home)
    write_json(where / DEVICE_FILE, written)
    told = str(device.get("license_status") or "active")
    write_status(where, told if told in LICENSE_STATUSES else "active", "enroll")
    found = check(where, device_key=key, platform=platform)
    return {
        "enrolled": True,
        "again": before is not None and before.get("id") == written["id"],
        "billing": data.get("billing") if isinstance(data, dict) else None,
        "device": shown(written),
        "folder": str(where),
        "state": found.state,
        "words": found.words,
        "why": found.why,
    }


def status(home: LocalHome, *, client: Client | None, no_key: str | None = None) -> dict[str, Any]:
    """This device's license: checked here (its signature, this device's key, ``status.json``) - offline too - and,
    connected with an API key, refreshed from the platform first (``GET /api/v1/developer/local/devices/{id}``:
    ``status.json`` written as it answers). ``no_key``: why no client was made (no API key), said as why it was not
    refreshed."""
    where = folder(home)
    key, platform = device_key(), this_platform()
    found = check(where, device_key=key, platform=platform)
    refreshed: dict[str, Any] | None = None
    refresh_error: str | None = None
    device_id = str((found.device or {}).get("id") or "")
    if not device_id:
        pass
    elif home.offline:
        refresh_error = "offline: checked on this device alone"
    elif client is None:
        refresh_error = no_key or "no API key: checked on this device alone (`pictograph login`)"
    else:
        try:
            answer = client._transport.request("GET", f"{DEVICES_PATH}/{device_id}")
        except NotFoundError:
            refresh_error = (
                f"the platform has no device {device_id} in this API key's organization: use a key of the "
                "organization the device was enrolled in"
            )
        except (AuthError, ForbiddenError) as e:
            refresh_error = f"the platform refused this API key: {e.message.rstrip('.')}"
        except Exception as e:  # a refresh that cannot be made leaves the check made here
            refresh_error = f"the platform could not be asked: {getattr(e, 'message', None) or e}"
        else:
            data = answer.get("data") if isinstance(answer, dict) else None
            told = data.get("license_status") if isinstance(data, dict) else None
            if isinstance(data, dict) and told in LICENSE_STATUSES:
                write_status(where, str(told), "status")
                refreshed = {
                    k: data.get(k)
                    for k in ("id", "name", "status", "state", "license_status", "last_seen_at")
                }
                found = check(where, device_key=key, platform=platform)
            else:
                refresh_error = "the platform's answer names no license status"
    return {
        "enrolled": bool(device_id),
        "state": found.state,
        "words": found.words,
        "why": found.why,
        "device": shown(found.device),
        "status": found.status,
        "platform": refreshed,
        "refreshed": refreshed is not None,
        "refresh_error": refresh_error,
        "folder": str(where),
    }


def remove(client: Client, home: LocalHome) -> dict[str, Any]:
    """This device removed from its organization (``DELETE /api/v1/developer/local/devices/{id}``: an admin's; its
    license ends, its next heartbeat is answered revoked), then its folder. A removal the platform refuses removes
    nothing here."""
    home.require_connected("Removing this device")
    where = folder(home)
    device = read_device(where)
    if device is None or not device.get("id"):
        raise LocalNotFoundError(
            "This device is not enrolled.",
            fix="`pictograph local device enroll` enrolls this device.",
        )
    device_id = str(device["id"])
    try:
        client._transport.request("DELETE", f"{DEVICES_PATH}/{device_id}")
    except NotFoundError:
        raise LocalNotFoundError(
            f"The platform has no device {device_id} in this API key's organization: nothing was removed.",
            fix="Use an API key of the organization the device was enrolled in.",
        ) from None
    except (AuthError, ForbiddenError) as e:
        raise _refused_key(e, "Removing a device") from None
    shutil.rmtree(where)
    return {"removed": True, "device": shown(device), "folder": str(where)}


# ------------------------------------------------------------------------------------------------------- doctor


def _when(text: Any) -> _dt.datetime | None:
    if not isinstance(text, str) or not text:
        return None
    try:
        found = _dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return found if found.tzinfo else found.replace(tzinfo=_dt.timezone.utc)


def services_before(home: LocalHome, enrolled_at: Any) -> list[str]:
    """The names of this home's services started before the device was (last) enrolled: each takes its license as it
    next starts."""
    from pictograph.local._service import Services

    enrolled = _when(enrolled_at)
    if enrolled is None:
        return []
    out = []
    for record in Services(home).records():
        started = _when(record.get("started_at"))
        if started is not None and started < enrolled:
            out.append(str(record.get("name") or record.get("id")))
    return out


def doctor_row(home: LocalHome) -> dict[str, Any]:
    """Doctor's ``device`` row: ok when this device is enrolled and its license holds (the services started before its
    enrollment named, with `pictograph local restart`), else info with what to do."""
    found = check_here(home)
    if found.state == "missing":
        return {"check": "device", "status": "info", "detail": f"Not enrolled. {ENROLL_WORDS}."}
    device = found.device or {}
    named = f'"{device.get("name")}" ({device.get("id")})'
    if not found.active:
        return {"check": "device", "status": "info", "detail": f"{named}: {found.words}"}
    status = found.status or {}
    checked = (
        f", last checked {status.get('checked_at')} ({status.get('by')})"
        if status.get("checked_at")
        else ""
    )
    detail = f"Enrolled as {named}: its license holds{checked}; outputs and heartbeats run"
    before = services_before(home, device.get("enrolled_at"))
    if before:
        detail += (
            f". {', '.join(before)} started before it was enrolled and take{'s' if len(before) == 1 else ''} its "
            "license at the next start: `pictograph local restart`"
        )
    return {"check": "device", "status": "ok", "detail": detail}


__all__ = [
    "BILLING_WORDS",
    "CHARGE_CODE",
    "CHARGE_WORDS",
    "DEVICES_PATH",
    "DEVICE_DIR_ENV",
    "DEVICE_FILE",
    "ENROLL_WORDS",
    "FOLDER",
    "FREE_DEVICES",
    "HEARTBEAT_PATH",
    "LEADS",
    "MONTHLY_PRICE",
    "PRICE_WORDS",
    "SALT",
    "STATES",
    "STATUS_FILE",
    "TOKEN_PREFIX",
    "LicenseCheck",
    "check",
    "check_here",
    "checkout_url",
    "default_name",
    "device_key",
    "doctor_row",
    "enroll",
    "folder",
    "key_of",
    "make_folder",
    "read_device",
    "read_status",
    "remove",
    "services_before",
    "shown",
    "status",
    "this_platform",
    "words_for",
    "write_status",
]
