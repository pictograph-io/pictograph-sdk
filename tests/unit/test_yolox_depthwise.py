"""A YOLOX Nano is one of two networks, and its own weights say which (2026-12-26).

Upstream's Nano is depthwise (0.9 million parameters), and its published weights fit no other network. Ours was built with
standard convolutions (2.2 million) until the trainer took upstream's, so models of both kinds exist and each has to load.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from pictograph.inference._torch import _build_yolox  # noqa: E402
from pictograph.inference._yolox import YOLOX_SIZES, build_yolox, is_depthwise  # noqa: E402


@pytest.mark.parametrize(("depthwise", "parameters"), [(True, 897_144), (False, 2_242_040)])
def test_a_nano_of_either_kind_is_rebuilt_from_its_own_weights(
    depthwise: bool, parameters: int
) -> None:
    trained = build_yolox(*YOLOX_SIZES["nano"], 3, depthwise=depthwise)
    assert sum(p.numel() for p in trained.parameters()) == parameters
    state = trained.state_dict()
    assert is_depthwise(state) is depthwise
    rebuilt = _build_yolox({"model": state}, {"model_size": "nano"}, "YOLOX", 3)
    assert all(torch.equal(v, state[k]) for k, v in rebuilt.state_dict().items())


def test_every_other_size_has_standard_convolutions() -> None:
    assert not is_depthwise(build_yolox(*YOLOX_SIZES["tiny"], 3).state_dict())
