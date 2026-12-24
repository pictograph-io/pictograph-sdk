# ------------------------------------------------------------------------
# Pictograph - original work, not vendored.
# ------------------------------------------------------------------------
"""The `rfdetr.assets.model_weights` names `weights.py` and `config.py` read, minus the network.

Upstream, these resolve a variant name (``rf-detr-nano.pth``) against Roboflow's
asset registry and fetch it over HTTP with an MD5 check. The SDK never wants that:
the checkpoint is always a concrete local file the caller already downloaded from
their own organization's storage, and silently reaching out to a third-party CDN
mid-load - potentially overwriting that file - is exactly the behaviour we are
removing along with the dependency.

So the download becomes an existence assertion. A path that is present is used
as-is; a path that is not is an error naming the file, rather than a fetch.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

__all__ = [
    "ModelWeights",
    "download_pretrain_weights",
    "get_model_cache_dir",
    "validate_pretrain_weights",
]


class ModelWeights:
    """Upstream's registry of the weights it publishes. A checkpoint of ours is never one of them."""

    #: The published file's checksum, upstream; only ever read off an entry `from_filename` found.
    md5_hash: str | None = None

    @staticmethod
    def from_filename(filename: str) -> ModelWeights | None:  # noqa: ARG004 - upstream's signature
        return None


def get_model_cache_dir() -> str:
    """Where a BARE checkpoint filename would resolve to.

    Only reachable from `ModelConfig.expand_path` when a config field carries a
    filename with no directory component - which, for us, is the variant class's
    own unused default (`rf-detr-nano.pth`), never the checkpoint we load. Honours
    upstream's `RF_HOME`, then its alias `ROBOFLOW_HOME` (an empty value counts as
    unset, as upstream reads them), so an existing cache is still found, and
    keeps its default location for the same reason. Nothing is ever written here.
    """
    home = os.environ.get("RF_HOME") or os.environ.get("ROBOFLOW_HOME") or "~/.roboflow/models"
    return str(Path(home).expanduser())


def download_pretrain_weights(pretrain_weights: str, **_kwargs: Any) -> None:
    """Assert the checkpoint is on disk. Never fetches.

    Raises:
        FileNotFoundError: if `pretrain_weights` does not name an existing file.
    """
    if Path(pretrain_weights).is_file():
        return
    raise FileNotFoundError(
        f"RF-DETR checkpoint {pretrain_weights!r} does not exist. The Pictograph SDK "
        f"loads weights only from a local file that it downloaded from your "
        f"organization's model storage; it never fetches pretrained weights from a "
        f"third-party host."
    )


def validate_pretrain_weights(
    pretrain_weights: str,  # noqa: ARG001 - signature matches the upstream call site
    strict: bool = True,  # noqa: ARG001
    **_kwargs: Any,
) -> bool:
    """Whether the file is one upstream publishes, by its registry's MD5: a checkpoint from our own training
    pipelines never is."""
    return False
