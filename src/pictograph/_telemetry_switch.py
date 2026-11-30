"""ONNX Runtime's telemetry switch: the rule alone (``pictograph.inference._ort_telemetry`` has the whole story).

Kept apart, with nothing heavy beside it, so that ``import pictograph`` can turn the telemetry off without importing
the inference package (100 ms of models): the package's names are resolved lazily, and the switch must still be set
before anything can import the runtime.
"""

from __future__ import annotations

import os

#: The variable ONNX Runtime reads when its environment is created. The runtime parses it as a boolean: ``1`` /
#: ``true`` / ``yes`` switch its telemetry off; ``0`` / ``false`` / blank / anything else leave it on (measured on
#: Linux, 1.31.0).
ENV = "ORT_DISABLE_TELEMETRY"

#: The values that mean the user asked for ONNX Runtime's telemetry (compared case-insensitively, stripped).
OPT_IN_VALUES = frozenset({"0", "false", "no", "off"})


def opted_in() -> bool:
    """Whether the user explicitly asked for ONNX Runtime's telemetry (``ORT_DISABLE_TELEMETRY=0``)."""
    return os.environ.get(ENV, "").strip().lower() in OPT_IN_VALUES


def keep_off() -> None:
    """Set ``ORT_DISABLE_TELEMETRY=1`` unless the user opted in.

    Effective only before ``onnxruntime`` is imported. A value the runtime would read as "on" without being an
    explicit opt-in (blank, ``2``) is replaced too, so the only way telemetry runs is a user asking for it.
    """
    if not opted_in():
        os.environ[ENV] = "1"
