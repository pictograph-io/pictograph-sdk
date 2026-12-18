"""A bundle's secrets: ``<bundle>/secrets.env``, what its outputs name by ``secret_env`` (a webhook's signing secret, a
heartbeat's) - ``pictograph local deployments secret set | list | unset``.

::

    WEBHOOK_SECRET=the value, verbatim to the line's end (no quotes, no escapes)
    # a line starting with # is kept as it is, and so is any line that is no KEY=VALUE

The file is this user's alone (0600) in a folder that is too (0700), written whole or not at all (a temporary file
renamed over it). An engine reads a ``secret_env`` name from its environment first, then from this file; the CLI writes
a value only from stdin or a hidden prompt (never an argument: every process of the machine can read arguments), and
never prints one: ``list`` says the names alone. The Linux + CUDA container is handed the bundle's folder, this file in
it. Nothing else of Pictograph local reads a value (``doctor --bundle`` proves none reaches a support bundle).
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

from pictograph.local._bundle import SECRETS_FILE, write_private
from pictograph.local._errors import LocalInputError

if TYPE_CHECKING:
    from pathlib import Path

    from pictograph.local._bundle import Bundle

_NAME = re.compile(r"^[A-Z_][A-Z0-9_]{0,127}$")
#: The longest value a secret holds.
MAX_VALUE = 64 << 10


def check_key(key: str) -> str:
    if not isinstance(key, str) or not _NAME.match(key):
        raise LocalInputError(
            f"{key!r} cannot name a secret: A-Z, 0-9 and _ (not starting with a digit), at most 128 - the name an "
            "output's secret_env gives.",
            code="invalid_secret",
        )
    return key


def check_value(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise LocalInputError(
            "A secret's value is not empty (`secret unset` removes one).", code="invalid_secret"
        )
    if "\n" in value or "\r" in value or "\x00" in value:
        raise LocalInputError(
            "A secret's value is one line: no line break, no NUL.", code="invalid_secret"
        )
    if len(value.encode("utf-8")) > MAX_VALUE:
        raise LocalInputError(
            f"A secret's value is at most {MAX_VALUE >> 10} KiB.", code="invalid_secret"
        )
    return value


def path_of(bundle: Bundle) -> Path:
    return bundle.dir / SECRETS_FILE


def _lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []


def _key_of(line: str) -> str | None:
    if line.startswith("#") or "=" not in line:
        return None
    key = line.split("=", 1)[0]
    return key if _NAME.match(key) else None


def names(bundle: Bundle) -> list[str]:
    """The names of the bundle's secrets, in the file's order (never a value)."""
    out: list[str] = []
    for line in _lines(path_of(bundle)):
        key = _key_of(line)
        if key is not None and key not in out:
            out.append(key)
    return out


def values(bundle: Bundle) -> dict[str, str]:
    """Every secret's value: what a support bundle is held clean of, and nothing else's to read."""
    out: dict[str, str] = {}
    for line in _lines(path_of(bundle)):
        key = _key_of(line)
        if key is not None and key not in out:
            out[key] = line.split("=", 1)[1]
    return out


def _write(bundle: Bundle, lines: list[str]) -> None:
    os.chmod(bundle.dir, 0o700)  # noqa: PTH101 - the folder its secrets lie in, this user's alone
    write_private(path_of(bundle), ("\n".join(lines) + "\n" if lines else "").encode("utf-8"))


def set_secret(bundle: Bundle, key: str, value: str) -> bool:
    """``key`` set to ``value`` (the line it had replaced in place); True when it was new."""
    check_key(key)
    check_value(value)
    lines = _lines(path_of(bundle))
    new = True
    out: list[str] = []
    for line in lines:
        if _key_of(line) == key:
            if new:
                out.append(f"{key}={value}")
                new = False
            continue  # a second line of one name is the first's
        out.append(line)
    if new:
        out.append(f"{key}={value}")
    _write(bundle, out)
    return new


def unset_secret(bundle: Bundle, key: str) -> bool:
    """``key`` removed; False when it was not set."""
    check_key(key)
    lines = _lines(path_of(bundle))
    kept = [line for line in lines if _key_of(line) != key]
    if len(kept) == len(lines):
        return False
    _write(bundle, kept)
    return True


__all__ = ["MAX_VALUE", "check_key", "check_value", "names", "set_secret", "unset_secret", "values"]
