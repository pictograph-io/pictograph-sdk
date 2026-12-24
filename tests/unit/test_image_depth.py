"""Every SDK reader of an image decodes a 16-bit / 32-bit grayscale image by ONE rule.

Pillow opens a 16-bit grayscale PNG or TIFF (near-infrared, thermal, depth, medical) as mode ``I;16``
and its ``convert("RGB")`` clips every value above 255, so such an image drew, tiled, augmented and
trained as a white frame. ``pictograph._image_depth.to_8bit`` keeps a 16-bit image's high byte (what
OpenCV decodes it to, and what the platform shows) and reads a 32-bit image by its range. These tests
hold each reader to it by what it produces, against the image's 8-bit high-byte twin.
"""

from __future__ import annotations

import struct
import sys
from array import array
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image as PILImage

from pictograph import _image_depth
from pictograph._image_depth import to_8bit
from tests.conftest import ENV_IMAGE_DEPTH_SOURCE, companion_skip_reason, companion_source

W, H = 48, 32


def _values() -> list[int]:
    """Every pixel a different 16-bit value, with detail in the low byte."""
    return [
        ((y * W + x) * 65535 // (W * H - 1)) ^ ((x * 37) & 0xFF) for y in range(H) for x in range(W)
    ]


def _image16() -> PILImage.Image:
    values = _values()
    return PILImage.frombytes("I;16", (W, H), struct.pack(f"<{len(values)}H", *values))


def _twin() -> PILImage.Image:
    return PILImage.frombytes("L", (W, H), bytes(v >> 8 for v in _values()))


def _save(image: PILImage.Image, path: Path, fmt: str = "PNG") -> Path:
    image.save(path, format=fmt)
    return path


def _degrees() -> PILImage.Image:
    """A thermal image in degrees, as a float TIFF carries it."""
    floats = [15.0 + 27.0 * ((y * W + x) / (W * H - 1)) for y in range(H) for x in range(W)]
    return PILImage.frombytes("F", (W, H), array("f", floats).tobytes())


# ── the rule ─────────────────────────────────────────────────────────────────────────────────────


def test_a_16_bit_image_keeps_exactly_its_high_byte() -> None:
    values = list(range(65536))
    im = PILImage.frombytes("I;16", (256, 256), struct.pack("<65536H", *values))
    assert list(to_8bit(im).tobytes()) == [v >> 8 for v in values]


def test_pillow_alone_clips_what_the_rule_keeps(tmp_path: Path) -> None:
    path = _save(_image16(), tmp_path / "nir.png")
    with PILImage.open(path) as opened:
        assert opened.mode == "I;16"
        assert sum(1 for b in opened.convert("RGB").tobytes() if b == 255) / (W * H * 3) > 0.95
        assert to_8bit(opened).tobytes() == _twin().tobytes()


@pytest.mark.parametrize("numpy", [True, False], ids=["numpy", "pillow-only"])
def test_a_float_image_is_read_by_its_range_with_or_without_numpy(numpy: bool, monkeypatch) -> None:
    if not numpy:
        monkeypatch.setitem(sys.modules, "numpy", None)  # the SDK's base install has no NumPy
    floats = [float("nan"), 0.0, 40.0, 80.0, float("inf")]
    im = PILImage.frombytes("F", (5, 1), array("f", floats).tobytes())
    assert list(to_8bit(im).tobytes()) == [0, 0, 128, 255, 0]


@pytest.mark.parametrize("mode", ["L", "LA", "P", "RGB", "RGBA"])
def test_an_8_bit_image_is_returned_untouched(mode: str) -> None:
    im = PILImage.new(mode, (2, 2))
    assert to_8bit(im) is im


def test_this_copy_is_the_services_copy() -> None:
    source = companion_source(ENV_IMAGE_DEPTH_SOURCE)
    if not source.exists():
        pytest.skip(companion_skip_reason(ENV_IMAGE_DEPTH_SOURCE))
    assert Path(_image_depth.__file__).read_bytes() == source.read_bytes(), (
        "pictograph/_image_depth.py differs from the service-side copy: the rule is one file, byte for byte"
    )


# ── every reader ─────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("as_path", [True, False], ids=["path", "pillow-image"])
def test_draw_annotations_draws_on_the_twins_pixels(as_path: bool, tmp_path: Path) -> None:
    from pictograph.viz import draw_annotations

    wide: object = _save(_image16(), tmp_path / "nir.png") if as_path else _image16()
    twin: object = _save(_twin(), tmp_path / "twin.png") if as_path else _twin()
    assert draw_annotations(wide, []).tobytes() == draw_annotations(twin, []).tobytes()  # type: ignore[arg-type]


def test_the_tiler_cuts_the_twins_pixels(tmp_path: Path) -> None:
    from pictograph.tile import tile_image

    wide = tile_image(_save(_image16(), tmp_path / "nir.png"), [], rows=2, cols=2)
    twin = tile_image(_save(_twin(), tmp_path / "twin.png"), [], rows=2, cols=2)
    assert [t.image.tobytes() for t in wide] == [t.image.tobytes() for t in twin]


def test_the_augmenter_reads_the_twins_pixels() -> None:
    from pictograph.augment import Augmenter, HorizontalFlip

    a, _ = Augmenter([HorizontalFlip(p=1.0)], seed=1).augment(_image16(), [])
    b, _ = Augmenter([HorizontalFlip(p=1.0)], seed=1).augment(_twin(), [])
    assert a.tobytes() == b.tobytes()


def test_client_side_augment_uploads_the_twins_pixels(tmp_path: Path) -> None:
    from pictograph.augment import HorizontalFlip
    from tests.unit.resources import test_images_augment as harness

    uploaded: list[bytes] = []
    for source in (_image16(), _twin()):
        client = harness._make_client([harness._Img("i1", "nir.png")])

        def _download(dataset_name, image_id, *, output_path, source=source, **_kw):
            source.save(output_path, format="PNG")
            return output_path

        def _upload(dataset_id, file_path, **_kw):
            with PILImage.open(file_path) as variant:
                uploaded.append(variant.convert("RGB").tobytes())
            return harness._Img("up", str(file_path))

        client.images.download.side_effect = _download
        client.images.upload.side_effect = _upload
        harness._invoke(
            client, "src-ds", ops=[HorizontalFlip(p=1.0)], multiplier=1, into=None, seed=1
        )
    assert len(uploaded) == 2
    assert uploaded[0] == uploaded[1]


def test_as_pytorch_reads_the_twins_pixels(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from pictograph._torch_dataset import PictographTorchDataset
    from pictograph.models.dataset import DatasetImage

    got = []
    for name, image in (("wide", _image16()), ("twin", _twin())):
        root = tmp_path / name
        root.mkdir()
        _save(image, root / "img-1.png")
        ann = MagicMock()
        ann.get.return_value = []
        meta = DatasetImage(
            id="img-1",
            filename="nir.png",
            status="complete",
            annotation_count=0,
            created_at="2026-01-01T00:00:00Z",  # type: ignore[arg-type]
        )
        ds = PictographTorchDataset(
            dataset_name="d",
            images=[meta],
            image_resource=MagicMock(),
            annotation_resource=ann,
            class_to_idx={},
            root=root,
            download=False,
        )
        got.append(ds[0][0].tobytes())
    assert got[0] == got[1]


def test_a_pillow_16_bit_image_reaches_a_model_as_its_twin() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from pictograph.inference.models import _decode_image

    assert np.array_equal(_decode_image(_image16()), _decode_image(_twin()))


@pytest.mark.parametrize("as_path", [True, False], ids=["path", "bytes"])
def test_a_float_tiff_opencv_refuses_reaches_a_model(as_path: bool, tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from pictograph.inference.models import _decode_image

    path = _save(_degrees(), tmp_path / "thermal.tif", fmt="TIFF")
    bgr = _decode_image(path if as_path else path.read_bytes())
    want = np.asarray(to_8bit(_degrees()).convert("RGB"))[:, :, ::-1]
    assert bgr.shape == (H, W, 3)
    assert np.array_equal(bgr, want)


def test_a_file_that_is_no_image_still_fails_plainly(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from pictograph.inference.models import _decode_image

    bad = tmp_path / "x.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(FileNotFoundError):
        _decode_image(bad)
    with pytest.raises(ValueError):
        _decode_image(b"not an image")


def test_a_16_bit_png_opencv_decodes_matches_the_rule(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    path = _save(_image16(), tmp_path / "nir.png")
    assert np.array_equal(cv2.imread(str(path))[:, :, 0], np.asarray(_twin()))
