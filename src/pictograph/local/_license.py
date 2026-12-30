"""A device's license, verified on the device (ROADMAP Program P, E3: "fleet and the device license").

A license is the platform's signed statement that one device of one organization may use what it covers: the bundle's
``outputs`` and ``health.heartbeat`` to a URL of the customer's own. The platform signs it when the device is enrolled
(``pictograph local device enroll``); this module verifies it, as both engines do, against the public key embedded here.
Verification only - no secret is ever on a device - so it is a small RFC 8032 Ed25519 verifier in pure Python (section
5.1.7), and the SDK takes no new dependency. The platform's own module (core's ``utils/local_license.py``, its
``verify``) is THE reference every verifier follows, and every verifier passes the same vectors
(``tests/unit/local/data/local_license_vectors.json``, the platform's copy's data).

The format, exactly::

    {
        "payload": {
            "v": 1,
            "org": "<organization uuid>",
            "device": "<device uuid>",
            "device_key": "<16 lowercase hex>",
            "platform": "silicon" | "cuda" | "jetson",
            "issued_at": "2026-12-04T12:34:56Z",
        },
        "signature": "<base64 of the 64-byte Ed25519 signature>",
    }

The signature covers the payload's CANONICAL JSON: keys sorted, no spaces, UTF-8. ``device_key`` binds it to the
device's hardware (the heartbeat's ``device.id``): a verifier on a device passes its own, so a license copied to another
device does not hold there. LOCKSTEP the macOS + Apple silicon engine's ``LocalLicense.swift`` and the Linux + CUDA
engine's ``license.py``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from typing import Any

#: The platform's public key (base64, 32 bytes): the one key a license is signed with. LOCKSTEP the platform's
#: ``PUBLIC_KEY`` and both engines' (a test reads all four).
PUBLIC_KEY = "NK4SiOb4Edd/4lTlrFrnvtBrmerWiNINKUxrgaXpcdE="
#: The payload's version: a verifier refuses any other.
VERSION = 1
#: The platforms a license may name.
PLATFORMS = ("silicon", "cuda", "jetson")
#: The payload's keys, exactly.
PAYLOAD_KEYS = frozenset({"v", "org", "device", "device_key", "platform", "issued_at"})

_DEVICE_KEY = re.compile(r"^[0-9a-f]{16}$")
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_ISSUED_AT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class InvalidLicenseError(ValueError):
    """A license that does not hold here: the wrong shape, a signature that does not verify (a changed payload, another
    key's), or - :class:`OtherDeviceError` - another device's."""


class OtherDeviceError(InvalidLicenseError):
    """A license that verifies but names another device's hardware key: copied from the device it was issued to."""


def canonical_bytes(payload: dict[str, Any]) -> bytes:
    """The exact bytes a license's signature covers: the payload as JSON with its keys sorted and no spaces, UTF-8."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def check_payload(payload: Any) -> dict[str, Any]:
    """``payload`` when it has exactly a license payload's shape, else :class:`InvalidLicenseError` saying what is
    wrong."""
    if not isinstance(payload, dict):
        raise InvalidLicenseError("a license's payload is a JSON object")
    keys = set(payload)
    if keys != PAYLOAD_KEYS:
        missing, extra = sorted(PAYLOAD_KEYS - keys), sorted(keys - PAYLOAD_KEYS)
        raise InvalidLicenseError(
            f"a license's payload has exactly {sorted(PAYLOAD_KEYS)} (missing {missing}, extra {extra})"
        )
    if payload["v"] != VERSION or isinstance(payload["v"], bool):
        raise InvalidLicenseError(
            f"this is a version {VERSION} license reader; the payload says v={payload['v']!r}"
        )
    for key in ("org", "device"):
        if not isinstance(payload[key], str) or not _UUID.match(payload[key]):
            raise InvalidLicenseError(f"a license's {key} is a lowercase uuid")
    if not isinstance(payload["device_key"], str) or not _DEVICE_KEY.match(payload["device_key"]):
        raise InvalidLicenseError(
            "a license's device_key is its device's hardware key: 16 lowercase hex"
        )
    if payload["platform"] not in PLATFORMS:
        raise InvalidLicenseError(f"a license's platform is one of {list(PLATFORMS)}")
    if not isinstance(payload["issued_at"], str) or not _ISSUED_AT.match(payload["issued_at"]):
        raise InvalidLicenseError(
            "a license's issued_at is a whole-second UTC time: 2026-12-04T12:34:56Z"
        )
    return payload


def _unb64(text: Any, size: int, what: str) -> bytes:
    if not isinstance(text, str):
        raise InvalidLicenseError(f"{what} is base64 text")
    try:
        raw = base64.b64decode(text.strip(), validate=True)
    except (binascii.Error, ValueError):
        raise InvalidLicenseError(f"{what} is not base64") from None
    if len(raw) != size:
        raise InvalidLicenseError(f"{what} is {size} bytes, not {len(raw)}")
    return raw


def verify(
    license_: Any, public_key: str | None = None, *, device_key: str | None = None
) -> dict[str, Any]:
    """The payload of ``license_`` when its signature verifies with ``public_key`` (default :data:`PUBLIC_KEY`) - and,
    given ``device_key`` (the verifying device's own hardware key), when it is that device's - else
    :class:`InvalidLicenseError` saying why (:class:`OtherDeviceError` for another device's). The platform's
    ``verify``, step for step."""
    published = (PUBLIC_KEY if public_key is None else public_key).strip()
    if not isinstance(license_, dict) or set(license_) != {"payload", "signature"}:
        raise InvalidLicenseError('a license is {"payload": {...}, "signature": "..."}')
    payload = check_payload(license_["payload"])
    signature = _unb64(license_["signature"], 64, "a license's signature")
    public = _unb64(published, 32, "the public key")
    if not ed25519_verify(public, canonical_bytes(payload), signature):
        raise InvalidLicenseError(
            "the license's signature does not verify: it was changed, or another key made it"
        )
    if device_key is not None and payload["device_key"] != str(device_key).lower():
        raise OtherDeviceError(
            "this license is another device's: its hardware key is not this device's"
        )
    return payload


# ------------------------------------------------------------------------------------------- Ed25519 (RFC 8032)
#
# Verification alone, as RFC 8032 section 5.1.7 gives it (its reference code's arithmetic): points in extended twisted
# Edwards coordinates (X, Y, Z, T) on edwards25519. Nothing here is secret: a public key, a message and a signature
# are checked, so the arithmetic need not be constant-time.

_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, _P - 2, _P) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)

_Point = tuple[int, int, int, int]


def _recover_x(y: int, sign: int) -> int | None:
    """The x of the point whose y is ``y`` and whose x's low bit is ``sign``; None when there is none."""
    if y >= _P:
        return None
    x2 = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = x * _SQRT_M1 % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


def _add(p: _Point, q: _Point) -> _Point:
    a = (p[1] - p[0]) * (q[1] - q[0]) % _P
    b = (p[1] + p[0]) * (q[1] + q[0]) % _P
    c = 2 * p[3] * q[3] * _D % _P
    d = 2 * p[2] * q[2] % _P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _multiply(scalar: int, point: _Point) -> _Point:
    result: _Point = (0, 1, 1, 0)  # the neutral point
    while scalar > 0:
        if scalar & 1:
            result = _add(result, point)
        point = _add(point, point)
        scalar >>= 1
    return result


def _equal(p: _Point, q: _Point) -> bool:
    if (p[0] * q[2] - q[0] * p[2]) % _P != 0:
        return False
    return (p[1] * q[2] - q[1] * p[2]) % _P == 0


def _decompress(data: bytes) -> _Point | None:
    if len(data) != 32:
        return None
    y = int.from_bytes(data, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % _P)


_BASE_Y = 4 * pow(5, _P - 2, _P) % _P
_BASE_X = _recover_x(_BASE_Y, 0)
assert _BASE_X is not None  # noqa: S101 - the curve's own base point: never absent
_BASE: _Point = (_BASE_X, _BASE_Y, 1, _BASE_X * _BASE_Y % _P)


def ed25519_verify(public: bytes, message: bytes, signature: bytes) -> bool:
    """Whether ``signature`` is ``public``'s Ed25519 signature of ``message`` (RFC 8032, 5.1.7): A and R decoded (a
    point that is no point refuses it), S below the group's order (a signature made malleable refuses it), and
    [S]B = R + [k]A with k = SHA-512(R || A || message) mod L."""
    if len(public) != 32 or len(signature) != 64:
        return False
    a = _decompress(public)
    if a is None:
        return False
    r_bytes = signature[:32]
    r = _decompress(r_bytes)
    if r is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    k = int.from_bytes(hashlib.sha512(r_bytes + public + message).digest(), "little") % _L
    return _equal(_multiply(s, _BASE), _add(r, _multiply(k, a)))


__all__ = [
    "PAYLOAD_KEYS",
    "PLATFORMS",
    "PUBLIC_KEY",
    "VERSION",
    "InvalidLicenseError",
    "OtherDeviceError",
    "canonical_bytes",
    "check_payload",
    "ed25519_verify",
    "verify",
]
