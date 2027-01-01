"""A text recognition model on this machine: one network, three weight files, one reading.

A small PARSeq drawn at random is written out as the platform's training run writes one (ONNX from ``reader_of``, ``.pth`` and ``.safetensors`` of
the network's own state) and read back through the public loaders. Random weights read nonsense; the point is that every file reads the SAME
nonsense, with the same confidence, and that what is missing is refused in words.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from pictograph import TextRecognitionModel, TextRecognitionResult, load_model  # noqa: E402
from pictograph.inference._parseq import (  # noqa: E402
    RELEASED_ALPHABET,
    build_text_module,
    load_text_module,
    reader_of,
    text_meta_of,
)
from pictograph.inference.results import build_result  # noqa: E402

META: dict[str, Any] = {
    "family": "parseq",
    "size": "tiny",
    "alphabet": "0123456789ABCDEF -É",
    "max_characters": 9,
    "input_size": [32, 128],
    "form": "accurate",
}
CONFIG: dict[str, Any] = {
    "_pictograph": {
        "name": "plate-reader",
        "model_type": "text_recognition",
        "architecture": "PARSeq Tiny",
        "class_mapping": {"classes": []},
        "input_shape": [32, 128],
        "text": META,
    },
    "training": {"model_size": "tiny", "image_height": None},
}


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    from safetensors.torch import save_file

    folder = tmp_path_factory.mktemp("parseq")
    torch.manual_seed(3)
    net = build_text_module(META).eval()
    with torch.no_grad():
        for p in net.parameters():
            if p.dim() > 1:
                p.normal_(std=0.05)
        net.head.weight.mul_(40)  # a decided reader, if a wrong one
    state = {k: v.clone().contiguous() for k, v in net.state_dict().items()}
    out = {k: folder / f"model.{k}" for k in ("onnx", "pth", "safetensors")}
    torch.save(state, out["pth"])
    save_file(state, str(out["safetensors"]))
    axes = {"images": {0: "batch"}, "logits": {0: "batch"}}
    with warnings.catch_warnings():
        # the exporter the platform's runs use says that a newer one exists
        warnings.simplefilter("ignore")
        torch.onnx.export(
            reader_of(net), (torch.rand(1, 3, 32, 128),), str(out["onnx"]), opset_version=17, dynamo=False,
            input_names=["images"], output_names=["logits"], dynamic_axes=axes,
        )  # fmt: skip
    (folder / "config.json").write_text(json.dumps(CONFIG))
    return out


def _pictures(n: int = 5) -> list[Any]:
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, (24 + 7 * i, 90 + 31 * i, 3), dtype=np.uint8) for i in range(n)]


def test_every_weight_file_reads_the_same(files: dict[str, Path]) -> None:
    config = files["onnx"].with_name("config.json")
    readings = {}
    for kind, path in files.items():
        model = load_model(path, config, task="text_recognition", device="cpu")
        assert isinstance(model, TextRecognitionModel) and model.classes == []
        readings[kind] = [model.predict(p) for p in _pictures()]
        assert all(isinstance(r, TextRecognitionResult) for r in readings[kind])
    first = readings["onnx"]
    assert any(r.text for r in first)
    for kind in ("pth", "safetensors"):
        assert [r.text for r in readings[kind]] == [r.text for r in first], kind
        assert [r.confidence for r in readings[kind]] == pytest.approx(
            [r.confidence for r in first], abs=1e-4
        )


def test_a_batch_reads_as_its_pictures_do_one_by_one(files: dict[str, Path]) -> None:
    model = load_model(files["onnx"], CONFIG, device="cpu")
    together = model.predict_batch(_pictures())
    alone = [model.predict(p) for p in _pictures()]
    assert [r.text for r in together] == [r.text for r in alone]
    assert [r.confidence for r in together] == pytest.approx(
        [r.confidence for r in alone], abs=1e-5
    )


def test_the_confidence_is_of_the_whole_text_and_each_character_has_its_own(
    files: dict[str, Path],
) -> None:
    for r in load_model(files["onnx"], CONFIG, device="cpu").predict_batch(_pictures()):
        assert (
            "".join(c.character for c in r.characters) == r.text
            and len(r.text) <= META["max_characters"] + 1
        )
        assert all(r.confidence <= c.confidence + 1e-6 for c in r.characters)


def test_a_model_without_its_alphabet_is_refused_in_words(files: dict[str, Path]) -> None:
    bare = {"_pictograph": {k: v for k, v in CONFIG["_pictograph"].items() if k != "text"}}
    for path in files.values():
        with pytest.raises(ValueError, match="carries no alphabet"):
            load_model(path, bare)


def test_a_state_of_another_network_is_refused() -> None:
    state = build_text_module(META).state_dict()
    with pytest.raises(RuntimeError, match=r"size mismatch|Missing key"):
        load_text_module({**META, "alphabet": "01"}, state)
    with pytest.raises(ValueError, match="names no alphabet"):
        build_text_module({**META, "alphabet": ""})
    with pytest.raises(ValueError, match="multiple of 4 high and of 8 wide"):
        build_text_module({**META, "input_size": [32, 130]})


def test_the_two_ways_of_reading_and_a_fixed_batch(files: dict[str, Path]) -> None:
    net = load_text_module(META, torch.load(files["pth"], weights_only=True))
    x = torch.rand(3, 3, 32, 128)
    with torch.no_grad():
        for form in ("accurate", "single"):
            free, fixed = reader_of(net, form)(x), reader_of(net, form, batch=3)(x)
            assert torch.allclose(free, fixed, atol=1e-4), form
    with pytest.raises(ValueError, match="accurate, single"):
        reader_of(net, "quick")


def test_no_table_of_keys_is_turned_in_heads_and_touched_again_before_its_product(
    files: dict[str, Path],
) -> None:
    """An M2's Neural Engine leaves such a turn out and says nothing: 0 of 24 lines read right, where every graphics chip read them all
    (2026-12-31). A turn straight into its product is computed right, and so is a table turned while it is one (``Attention.laid``)."""
    from torch.overrides import TorchFunctionMode

    turned: list[Any] = []
    touched: list[str] = []

    class Watch(TorchFunctionMode):  # type: ignore[misc]
        def __torch_function__(
            self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Any = None
        ) -> Any:
            name = getattr(func, "__name__", str(func))
            given = [t for a in args for t in (a if isinstance(a, (list, tuple)) else (a,))]
            if name != "matmul" and any(t is u for t in given for u in turned):
                touched.append(name)
            out = func(*args, **(kwargs or {}))
            ends = {d % args[0].dim() for d in args[1:3]} if name == "transpose" else set()
            if ends == {2, 3}:
                turned.append(out)
            return out

    net = load_text_module(META, torch.load(files["pth"], weights_only=True))
    for form in ("accurate", "single"):
        reader = reader_of(net, form, batch=1)
        with torch.no_grad(), Watch():
            reader(torch.rand(1, 3, 32, 128))
    assert turned, "the encoder's own attention turns its keys, straight into the product"
    assert touched == []


def test_an_endpoints_answer_becomes_the_same_type() -> None:
    answer = {
        "model_type": "text_recognition", "predictions": [], "tags": [], "caption": "KA 51", "caption_confidence": 0.93,
        "characters": [{"character": "K", "confidence": 0.99}],
    }  # fmt: skip
    result = build_result(answer, task="text_recognition")
    assert isinstance(result, TextRecognitionResult) and (result.text, result.confidence) == (
        "KA 51",
        0.93,
    )
    nothing = build_result({**answer, "caption": "", "characters": []}, task="text_recognition")
    assert isinstance(nothing, TextRecognitionResult) and nothing.text == ""
    with pytest.raises(ValueError, match="no reading"):
        build_result({"predictions": []}, task="text_recognition")


def test_the_config_block_is_found_in_either_envelope() -> None:
    assert text_meta_of(CONFIG) == META and text_meta_of(CONFIG["_pictograph"]) == META
    assert text_meta_of({"_pictograph": {}}) is None and text_meta_of(None) is None
    assert len(RELEASED_ALPHABET) == 94 == len(set(RELEASED_ALPHABET))
