"""Running a model on images (``_predict``): where the images come from, what is said and shown of each, and that the paid
way is priced first."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image as PILImages
from PIL.Image import Image as PILImage

from pictograph.exceptions import RateLimitError
from pictograph.mcp import _predict
from pictograph.mcp._desk import ToldError
from pictograph.mcp._models import ModelTools
from pictograph.mcp._money import Plan
from pictograph.mcp._predict import PredictTools
from pictograph.models.credit import CreditEstimate
from pictograph.models.model import ModelPredictResult
from pictograph.models.sam3 import Sam3Prediction
from tests.unit.mcp.platform import answer, deployed, deployment, missing, model, workflow


def photo(
    size: tuple[int, int] = (200, 100), fmt: str = "JPEG", turned: int | None = None
) -> bytes:
    out = io.BytesIO()
    image = PILImages.new("RGB", size, "#406080")
    exif = image.getexif()
    if turned is not None:
        exif[0x0112] = turned
    image.save(out, fmt, exif=exif)
    return out.getvalue()


def car(x: float, y: float, w: float, h: float, confidence: float = 0.9) -> dict[str, Any]:
    """An annotation as the platform answers one, every field: its ``attributes`` is a list of words, where a live stream's
    is a mapping. The first ``predict`` was published failing on every one (1.70.35), because this left the field out."""
    return {
        "id": "8025ec12-a3f8-4c95-a310-46b726f42f93",
        "name": "car",
        "type": "bbox",
        "bounding_box": {"x": x, "y": y, "w": w, "h": h},
        "confidence": confidence,
        "attributes": ["auto-annotate"],
    }


@pytest.fixture
def tools(there: Any, desk: Any) -> PredictTools:
    answer(there.models.get, model("Street"))
    return PredictTools(desk, ModelTools(desk))


@pytest.fixture
def sent(there: Any) -> list[tuple[Any, ...]]:
    """What reached the model: whose id, which bytes, how sure."""
    calls: list[tuple[Any, ...]] = []

    def run(model_id: str, data: bytes, _name: str, *, confidence: float, top_k: Any) -> Any:
        assert top_k is None
        calls.append((model_id, data, confidence))
        return ModelPredictResult(annotations=[car(20, 10, 40, 40), car(100, 50, 50, 25, 0.61)])

    answer(there.models._predict_resolved, run)
    return calls


def test_one_image_is_said_box_by_box_and_shown_with_its_numbers(
    tools: PredictTools, sent: list[Any], tmp_path: Path
) -> None:
    file = tmp_path / "street.jpg"
    file.write_bytes(photo())
    words, shown = tools.predict("Street", [str(file)], confidence=0.3)  # type: ignore[misc]
    assert str(words).splitlines() == [
        "street.jpg: car 2",
        "#1 car at 0.10, 0.10, 0.20, 0.40, .90 sure",
        "#2 car at 0.50, 0.50, 0.25, 0.25, .61 sure",
    ]
    assert isinstance(shown, PILImage)
    assert sent == [("id-Street", file.read_bytes(), 0.3)], "sent as it is"


def test_a_folder_is_a_line_and_a_tile_each_and_one_bad_file_holds_up_no_other(
    tools: PredictTools, sent: list[Any], tmp_path: Path
) -> None:
    for name in ("b.jpg", "a.png"):
        (tmp_path / name).write_bytes(photo(fmt="PNG" if name.endswith("png") else "JPEG"))
    (tmp_path / "c.jpg").write_bytes(b"not an image")
    (tmp_path / "notes.txt").write_text("none of it")
    words, shown = tools.predict("Street", [str(tmp_path)])  # type: ignore[misc]
    lines = str(words).splitlines()
    assert lines[:2] == ["1. a.png: car 2", "2. b.jpg: car 2"]
    assert lines[2].startswith("3. c.jpg: failed: ")
    assert isinstance(shown, PILImage)
    assert len(sent) == 2


def test_a_photo_taken_sideways_is_sent_as_a_person_sees_it(
    tools: PredictTools, sent: list[Any], tmp_path: Path
) -> None:
    """A model answers in the pixels it was sent: of a file whose camera was turned, they are not the picture's."""
    file = tmp_path / "phone.jpg"
    file.write_bytes(photo((200, 100), turned=6))
    tools.predict("Street", [str(file)])
    ((_, data, _),) = sent
    with PILImages.open(io.BytesIO(data)) as opened:
        assert opened.size == (100, 200)
        assert opened.getexif().get(0x0112) is None


def test_a_dataset_image_and_a_link_are_read_where_they_are(
    tools: PredictTools,
    sent: list[Any],
    there: Any,
    desk: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def download(dataset: str, path: str, *, output_path: Path) -> Path:
        assert (dataset, path) == ("yard", "val/a.jpg")
        output_path.write_bytes(photo())
        return output_path

    answer(there.images.download, download)
    (number,) = desk.number(("yard",), ["val/a.jpg"])
    words = tools.predict("Street", [str(number)], dataset="yard")[0]  # type: ignore[index]
    assert str(words).startswith("val/a.jpg: car 2")
    monkeypatch.setattr(_predict, "read_image", lambda _url: (photo(), "x.jpg"))
    words = tools.predict("Street", ["https://example.com/x.jpg"])[0]  # type: ignore[index]
    assert str(words).startswith("https://example.com/x.jpg: car 2")


@pytest.mark.parametrize(
    ("kind", "says"),
    [
        ("object_detection", "car 3"),
        ("instance_segmentation", "person 2"),
        ("keypoint_detection", "person 1"),
        ("semantic_segmentation", "pallet 2, Forklift 1"),
        ("classification", "street .83"),
        ("anomaly_detection", "anomalous, score 1.00"),
    ],
)
def test_what_the_platform_really_answers_is_said_and_drawn(
    there: Any, tools: PredictTools, tmp_path: Path, kind: str, says: str
) -> None:
    """``data/predicted.json``: one answer of the platform for each kind of model, recorded on 2026-12-29 (three objects of
    each kept). An annotation made up for a test holds what its author thought of; 1.70.35 failed on what was left out."""
    recorded = json.loads((Path(__file__).parent / "data" / "predicted.json").read_text())[kind]
    answer(
        there.models._predict_resolved,
        lambda *_a, **_k: ModelPredictResult.model_validate(recorded),
    )
    (tmp_path / "a.jpg").write_bytes(photo((2200, 1650)))
    words, picture = tools.predict("Street", [str(tmp_path / "a.jpg")])  # type: ignore[misc]
    assert says in str(words).split("\n")[0]
    assert isinstance(picture, PILImage)


@pytest.mark.parametrize(
    ("result", "words"),
    [
        ({"tags": ["cat", "dog"], "tag_scores": [0.98, 0.4]}, "x.jpg: cat .98; dog .40"),
        (
            {"tags": ["good"], "anomaly_score": 0.12, "is_anomalous": False},
            "x.jpg: normal, score .12",
        ),
        ({}, "x.jpg: nothing"),
    ],
)
def test_a_label_a_score_and_nothing_are_each_said(
    tools: PredictTools, there: Any, tmp_path: Path, result: dict[str, Any], words: str
) -> None:
    (tmp_path / "x.jpg").write_bytes(photo())
    answer(there.models._predict_resolved, ModelPredictResult(**result))
    assert tools.predict("Street", [str(tmp_path / "x.jpg")])[0] == words  # type: ignore[index]


def test_a_deployment_runs_its_model_and_a_workflow_is_for_video(
    tools: PredictTools, there: Any, sent: list[Any], tmp_path: Path
) -> None:
    (tmp_path / "x.jpg").write_bytes(photo())
    ask = ("gate", [str(tmp_path / "x.jpg")])

    def get(name: str) -> Any:
        return model("Yard nano") if name == "id-yard nano" else missing()

    answer(there.models.get, get)
    deployed(there, deployment("gate"))
    tools.predict(*ask)
    assert sent[0][0] == "id-Yard nano"
    deployed(there)
    answer(there.workflows.get, workflow("gate", {}))
    with pytest.raises(ToldError, match=r"gate is a workflow, which reads video: stream\('gate'"):
        tools.predict(*ask)
    answer(there.workflows.get, missing)
    with pytest.raises(ToldError, match=r"No model is named 'gate'"):
        tools.predict(*ask)


def test_sam3_is_priced_first_and_run_once_it_may(
    tools: PredictTools, there: Any, desk: Any, tmp_path: Path
) -> None:
    for name in ("a.jpg", "b.jpg"):
        (tmp_path / name).write_bytes(photo())
    price = {"operation": "sam3_image", "quantity": 2, "unit": "call", "micro_usd_per_unit": 10_000}
    left = {"total_micro_usd": 20_000, "sufficient": True, "remaining_micro_usd": 1}
    answer(there.credits.estimate, CreditEstimate(**price, **left))
    asked: list[dict[str, Any]] = []

    def find(_image: bytes, **kw: Any) -> Sam3Prediction:
        asked.append(kw)
        found = {"status": "success", "prompt": "text", "width": 200, "height": 100}
        return Sam3Prediction.model_validate({**found, "annotations": [car(20, 10, 40, 40)]})

    answer(there.sam3.predict, find)
    plan = tools.predict("SAM3", [str(tmp_path)], find="red car")
    assert isinstance(plan, Plan)
    assert (plan.what, plan.price) == ("Look for 'red car' in 2 images with SAM3", "about $0.02")
    assert asked == [], "nothing runs before it may"
    words, shown = desk.purse.start("org", "key", plan)
    assert words == "1. a.jpg: car 1\n2. b.jpg: car 1"
    assert isinstance(shown, PILImage)
    assert asked == [{"text": "red car", "output": "bbox", "confidence": None}] * 2
    ((_, row),) = desk.purse.ledger.rows("org").items()
    assert (row["state"], row["micro_usd"]) == ("settled", 20_000)


def test_what_cannot_be_done_is_said_with_what_can(
    tools: PredictTools, sent: list[Any], there: Any, tmp_path: Path
) -> None:
    (tmp_path / "clip.mp4").write_bytes(b"0")
    file = tmp_path / "x.jpg"
    file.write_bytes(photo())
    for asked, why in (
        (("Street", [str(tmp_path / "gone.jpg")]), "There is no file at"),
        (("Street", [str(tmp_path / "clip.mp4")]), "is a video: stream"),
        (("Street", [str(file)] * 21), "That is 21 images; predict takes 20 at a time"),
        (("Street", [str(file)], "red car"), "find is for sam3"),
        (("sam3", [str(file)]), "sam3 needs find"),
    ):
        with pytest.raises(ToldError, match=why):
            tools.predict(*asked)  # type: ignore[arg-type]
    assert sent == []
    answer(there.models._predict_resolved, RateLimitError("Spent for today.", status_code=429))
    with pytest.raises(ToldError, match="Spent for today"):
        tools.predict("Street", [str(file)])
