"""The platform's bundle routes for Pictograph local (ROADMAP Program P, P2), shared by the sync and async twins of
``deployments.local_bundle``, ``models.local_bundle`` and ``workflows.local_bundle``.

``POST /api/v1/developer/{deployments|models|workflows}/{name}/local`` with ``{"accelerator", "precision"}`` - and, for a
model run as a deployment of it, the ``name`` and ``inference_config`` a deployment's create takes (a model's bundle is
of its effective version, as a deployment serves it: no version is asked for). The name in the path is sent as it is
(the route resolves it). Any role may ask; it costs nothing. While a model's program is being built (its version's
first ask for this accelerator and precision: a minute or two), the route answers 409 ``model_preparing`` with
``Retry-After`` - :class:`pictograph.exceptions.ConflictError` with ``code`` and ``retry_after`` - and
``model_unavailable`` when it cannot be built (in its own words).
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

ACCELERATORS = ("silicon", "cuda")
PRECISIONS = ("fp16", "fp32")
#: The longest name a model's bundle takes (a deployment's).
MAX_NAME = 100

#: The header a CUDA bundle's request names the device's engine in.
ENGINE_HEADER = "X-Pictograph-Local-Engine"

#: The 409 ``error.code`` while a model's program is being built: ask again after ``Retry-After``.
MODEL_PREPARING = "model_preparing"
#: The 409 ``error.code`` when a model's program cannot be built.
MODEL_UNAVAILABLE = "model_unavailable"


def local_path(base: str, name: str) -> str:
    """The bundle route of the resource ``name`` names under ``base`` (``/api/v1/developer/deployments/``)."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Name the deployment, model or workflow to bundle.")
    return f"{base}{quote(name.strip(), safe='')}/local"


def local_body(
    accelerator: str,
    precision: str | None,
    *,
    name: str | None = None,
    inference_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The request body, checked before any request: an accelerator and a precision Pictograph local knows, and a
    model's bundle's name and inference defaults (a deployment's create's)."""
    if accelerator not in ACCELERATORS:
        raise ValueError(
            f"accelerator must be one of {', '.join(ACCELERATORS)}, not {accelerator!r}."
        )
    if precision is not None and precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, not {precision!r}.")
    if name is not None and (
        not isinstance(name, str) or not name.strip() or len(name.strip()) > MAX_NAME
    ):
        raise ValueError(f"name is 1 to {MAX_NAME} characters, not {name!r}.")
    if inference_config is not None and not isinstance(inference_config, dict):
        raise ValueError("inference_config is an object of inference defaults (confidence, ...).")
    body: dict[str, Any] = {"accelerator": accelerator}
    if precision is not None:
        body["precision"] = precision
    if name is not None:
        body["name"] = name.strip()
    if inference_config is not None:
        body["inference_config"] = inference_config
    return body


def local_headers(accelerator: str) -> dict[str, str] | None:
    """Which engine this device runs a bundle on (:func:`pictograph.local._device.engine_version`): the platform hands out what that one
    reads (a KESTRL's FP16 graph, from the CUDA engine's 0.1.9 on; a workflow written with the newer blocks). A header, never a field: a
    platform that does not know it answers as it did."""
    from pictograph.local._device import engine_version

    version = engine_version(accelerator)
    return {ENGINE_HEADER: version} if version else None


__all__ = [
    "ACCELERATORS",
    "ENGINE_HEADER",
    "MAX_NAME",
    "MODEL_PREPARING",
    "MODEL_UNAVAILABLE",
    "PRECISIONS",
    "local_body",
    "local_headers",
    "local_path",
]
