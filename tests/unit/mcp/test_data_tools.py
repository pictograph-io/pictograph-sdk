"""The tools for data (``_data``): what an agent is told and shown, and exactly what reaches the platform."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL.Image import Image as PILImage

from pictograph.exceptions import AuthError, ServerError
from pictograph.mcp import _device
from pictograph.mcp._data import DataTools, NewBox, _model_row
from pictograph.mcp._desk import ToldError
from pictograph.models.annotation import KeypointAnnotation, PolygonAnnotation, PolygonGeometry
from pictograph.models.auto_annotate import BatchJob, BatchQuote
from pictograph.models.common import Point
from pictograph.models.credit import CreditBalance
from pictograph.models.insights import DatasetInsights
from pictograph.resources.annotations import (
    AnnotationImportReport,
    DeleteClassResult,
    MergeClassResult,
    RenameClassResult,
)
from pictograph.resources.images import BulkUploadResult
from tests.unit.mcp.platform import (
    JOB,
    answer,
    box,
    dataset,
    deployment,
    downloads,
    export,
    image,
    job,
    missing,
    model,
    picture,
    workflow,
)


@pytest.fixture
def data(desk: Any, monkeypatch: pytest.MonkeyPatch) -> DataTools:
    monkeypatch.setattr(_device, "device_rows", lambda: ["This device runs models."])
    return DataTools(desk)


def _an_organization(there: Any) -> None:
    answer(there.credits.balance, CreditBalance(included_remaining_micro_usd=12_500_000))
    answer(there.datasets.iter, [dataset("yard", "car", images=40), dataset("dock", images=0)])
    answer(there.models.iter, [model("yard nano", metrics={"mAP50": 0.71})])
    answer(
        there.deployments.iter,
        [deployment("old one", "terminated"), deployment("gate", environment="edge")],
    )
    answer(there.workflows.list, [workflow("counter", {})])
    answer(there.jobs.list, [job(progress=40.0)])


# ------------------------------------------------------------------------------------------------------------ overview


def test_overview_names_everything_an_agent_can_use(there: Any, data: DataTools) -> None:
    _an_organization(there)
    said = data.overview()
    for line in (
        "Acme (pro plan), $12.50 of credit left.",
        "  yard: 40 images, 0% complete, car",
        "  dock: 0 images, no classes",
        "  yard nano: object detection, mAP50 .71",
        "  gate: edge (browser, iPhone), active",
        "  counter: edge, active",
        "  train-1a2b3c4d: running 40%",
        "This device runs models.",
    ):
        assert line in said.splitlines()


def test_a_deployment_that_is_over_is_not_offered(there: Any, data: DataTools) -> None:
    _an_organization(there)
    said = data.overview()
    assert "old one" not in said
    assert "Deployments (1):" in said


def test_overview_finds_by_name(there: Any, data: DataTools) -> None:
    _an_organization(there)
    said = data.overview("yard")
    assert "yard nano" in said
    assert "dock" not in said
    assert "counter" not in said


def test_what_cannot_be_read_is_said_and_the_rest_still_answers(
    there: Any, data: DataTools
) -> None:
    _an_organization(there)
    answer(there.models.iter, ServerError("Bad gateway", status_code=502))
    said = data.overview()
    assert "Models could not be read: Bad gateway" in said
    assert "  yard: 40 images, 0% complete, car" in said


def test_without_a_key_this_device_is_still_there(
    desk: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_device, "device_rows", lambda: ["This device runs models."])

    def no_key() -> Any:
        raise AuthError("No API key.", status_code=401)

    desk._make_client = no_key
    said = DataTools(desk).overview()
    assert said.startswith("The organization is out of reach: No API key.")
    assert "This device runs models." in said


@pytest.mark.parametrize(
    ("metrics", "said"),
    [
        (
            {"headline_metric": "mAP", "headline_value": 0.416, "mAP": 0.416, "mAP50": 0.67},
            "mAP .42, mAP50 .67",
        ),
        (
            {"headline_metric": "accuracy", "headline_value": 0.73, "accuracy": 0.73},
            "accuracy .73",
        ),
        ({"headline_metric": "auroc", "headline_value": 1.0}, "AUROC 1.00"),
        ({}, ""),
    ],
)
def test_a_models_scores_are_the_ones_pictograph_shows(metrics: dict[str, Any], said: str) -> None:
    row = _model_row(model(metrics=metrics, architecture="RF-DETR Nano"))
    assert row == ", ".join(p for p in ("object detection, RF-DETR Nano", said) if p)


# ------------------------------------------------------------------------------------------------------- one dataset


def test_a_datasets_overview_counts_what_matters_before_training(
    there: Any, data: DataTools
) -> None:
    answer(there.datasets.get, dataset("yard", "car", "van"))
    answer(there.models.list, [model("yard nano")])
    answer(
        there.datasets.insights,
        DatasetInsights.model_validate(
            {
                "total_images": 40,
                "total_annotations": 90,
                "unannotated_images": 3,
                "status_counts": {"new": 37, "complete": 3},
                "class_annotation_counts": {"car": 88, "van": 2},
                "class_image_counts": {"car": 37, "van": 1},
                "type_counts": {"bbox": 90},
            }
        ),
    )
    said = data.dataset_overview("yard").splitlines()
    assert said[0] == "yard: 40 images, 90 annotations."
    assert "Stages: 37 new, 3 complete" in said
    assert "Unlabeled: 3 images." in said
    assert said.index("  car: 88 in 37") < said.index("  van: 2 in 1")
    assert "Models trained on this dataset: yard nano." in said


# ----------------------------------------------------------------------------------------------------------- looking


def _images(there: Any, *paths: str, annotations: list[Any] | None = None) -> None:
    rows = {p: image(p, annotations=len(annotations or ())) for p in paths}
    answer(there.datasets.get, dataset("yard", "car"))
    answer(there.images.list, list(rows.values()))
    answer(there.images.get, lambda _d, p: rows[p])
    answer(there.images.download, downloads(picture()))
    answer(there.annotations.get, lambda _d, _p: list(annotations or ()))


def test_a_look_is_a_numbered_sheet_and_its_numbers_name_the_images(
    there: Any, desk: Any, data: DataTools
) -> None:
    _images(there, "a.jpg", "b.jpg", annotations=[box("car", 10, 10, 50, 50, 0.4)])
    words, sheet = data.dataset_look("yard")
    assert words == "1 a.jpg new, car 1, least sure .40\n2 b.jpg new, car 1, least sure .40"
    assert isinstance(sheet, PILImage)
    assert desk.images("yard", ["2", "#1", "c.jpg"]) == ["b.jpg", "a.jpg", "c.jpg"]


def test_labels_are_drawn_as_their_shapes_in_their_classes_own_colours(
    there: Any, data: DataTools
) -> None:
    triangle = [Point(x=40, y=20), Point(x=160, y=20), Point(x=40, y=80)]
    mask = PolygonAnnotation(name="car", polygon=PolygonGeometry(paths=[triangle]))
    _images(there, "a.jpg", annotations=[mask])
    answer(there.images.download, downloads(picture(color="#ffffff")))
    answer(there.datasets.get, dataset("yard", "car"))  # its cars are #ff0000
    for shown in (data.dataset_look("yard", image="a.jpg")[1], data.dataset_look("yard")[1]):
        assert isinstance(shown, PILImage)

        def at(x: float, y: float, of: PILImage = shown) -> Any:
            return of.convert("RGB").getpixel((round(x * of.width), round(y * 0.5 * of.width)))

        red, green, blue = at(0.5, 0.5)
        assert red > 200
        assert max(green, blue) < 140
        assert min(at(0.8, 0.78)) > 240, "a corner of its box"
        assert min(at(0.3, 0.35)) > 240, "inside it"


def test_a_datasets_poses_are_named_by_their_class(there: Any, data: DataTools) -> None:
    at = {"x": 20, "y": 20}
    thumbs = [KeypointAnnotation(name="thumb", keypoint=at, instance_id=n) for n in (1, 2)]
    _images(there, "a.jpg", annotations=thumbs)
    row = {"name": "hand", "type": "keypoint", "color": "#ff0000"}
    joined = {"nodes": [{"name": "thumb", "x": 0.5, "y": 0.5}], "edges": []}
    answer(there.datasets.get, dataset("yard", classes=[{**row, "skeleton": joined}]))
    assert data.dataset_look("yard")[0] == "1 a.jpg new, hand 2"


def test_a_number_no_sheet_showed_is_told(there: Any, desk: Any, data: DataTools) -> None:
    _images(there, "a.jpg")
    data.dataset_look("yard")
    with pytest.raises(ToldError, match="No image of yard was shown as number 7"):
        desk.images("yard", ["7"])
    with pytest.raises(ToldError, match="No image of dock was shown as number 1"):
        desk.images("dock", ["1"])


def test_a_number_stays_its_images_whatever_is_looked_at_next(
    there: Any, desk: Any, data: DataTools
) -> None:
    """An agent asks for several things at once: image 1 of one answer is image 1 of every later one."""
    _images(there, "a.jpg", "b.jpg", "c.jpg")
    data.dataset_look("yard")
    answer(there.images.list, [image("d.jpg"), image("c.jpg"), image("a.jpg")])
    answer(there.images.get, lambda _d, p: image(p))
    words = str(data.dataset_look("yard", below=0.5)[0])
    assert [line.split()[:2] for line in words.splitlines()] == [
        ["4", "d.jpg"],
        ["3", "c.jpg"],
        ["1", "a.jpg"],
    ]
    assert desk.images("yard", ["1", "2", "4"]) == ["a.jpg", "b.jpg", "d.jpg"]


def test_a_look_asks_for_the_stage_and_the_unsure(there: Any, data: DataTools) -> None:
    _images(there)
    assert data.dataset_look("yard", stage="review", below=0.5, number=4, skip=8) == [
        "No image of yard matches."
    ]
    there.images.list.assert_called_with(
        "yard", status="review", min_confidence_lt=0.5, limit=4, offset=8
    )


def test_a_look_finds_what_looks_alike_or_is_tagged(there: Any, data: DataTools) -> None:
    _images(there, "a.jpg", "b.jpg")
    hits = [SimpleNamespace(path="b.jpg"), SimpleNamespace(path="a.jpg")]
    answer(there.search.by_similarity, hits)
    answer(there.search.by_tag, hits[:1])
    alike = data.dataset_look("yard", like="a.jpg", number=1, skip=1)[0]
    assert str(alike).startswith("1 a.jpg")
    tagged = data.dataset_look("yard", tagged=["forklift"])[0]
    assert str(tagged).startswith("2 b.jpg")
    there.search.by_tag.assert_called_with(objects=["forklift"], dataset="yard", limit=9, offset=0)


def test_an_image_that_cannot_be_read_does_not_take_the_sheet_with_it(
    there: Any, data: DataTools
) -> None:
    _images(there, "a.jpg", "b.jpg")
    good = downloads(picture())

    def download(d: str, p: str, *, output_path: Any, **kw: Any) -> Any:
        if p == "a.jpg":
            raise ServerError("gone", status_code=502)
        return good(d, p, output_path=output_path, **kw)

    answer(there.images.download, download)
    words, sheet = data.dataset_look("yard")
    assert "1 a.jpg could not be read" in str(words)
    assert "2 b.jpg new" in str(words)
    assert isinstance(sheet, PILImage)


# --------------------------------------------------------------------------------------------------------- correcting


def test_one_image_is_numbered_and_fix_changes_just_what_was_named(
    there: Any, data: DataTools
) -> None:
    car, person = box("car", 20, 10, 40, 40, 0.6), box("person", 120, 60, 20, 30)
    _images(there, "a.jpg", annotations=[car, person])
    words, shown = data.dataset_look("yard", image="a.jpg")
    assert str(words).splitlines() == [
        "a.jpg (200x100), new",
        "#1 car at 0.10, 0.10, 0.20, 0.40, .60 sure",
        "#2 person at 0.60, 0.60, 0.10, 0.30",
    ]
    assert isinstance(shown, PILImage)

    answer(there.datasets.get, dataset("yard", "car", "person"))
    answer(there.datasets.update, dataset("yard"))
    answer(there.annotations.save, None)
    data.fix(
        "yard",
        "a.jpg",
        remove=[2],
        rename={"1": "van"},
        add=[NewBox(name="truck", box=(0.5, 0.5, 0.9, 0.25))],
    )
    kept = there.annotations.save.call_args.kwargs["annotations"]
    assert [(a.name, str(a.id) == str(car.id)) for a in kept] == [("van", True), ("truck", False)]
    # half off the picture: kept to its edge
    b = kept[1].bounding_box
    assert (b.x, b.y, b.w, b.h) == (100, 50, 100, 25)
    # the classes it lacks are added to it first, the ones it has kept
    classes = there.datasets.update.call_args.kwargs["classes"]
    assert [c["name"] if isinstance(c, dict) else c.name for c in classes] == [
        "car",
        "person",
        "truck",
        "van",
    ]


def test_a_caption_is_read_on_a_look_and_written_without_touching_the_annotations(
    there: Any, data: DataTools
) -> None:
    _images(there, "a.jpg", annotations=[box("plate", 20, 10, 40, 40)])
    row = there.images.get("yard", "a.jpg")
    read = row.model_copy(update={"caption": "KA 51", "caption_confidence": 0.4})
    there.images.get.side_effect = lambda *_, **__: read
    lines = str(data.dataset_look("yard", image="a.jpg")[0]).splitlines()
    assert lines[1] == 'Caption: "KA 51", .40 sure'

    answer(there.images.set_caption, "KA 52")
    data.fix("yard", "a.jpg", caption="KA 52")
    data.fix("yard", "a.jpg", caption="")
    assert [c.kwargs["caption"] for c in there.images.set_caption.call_args_list] == ["KA 52", None]
    there.annotations.save.assert_not_called()


def test_fix_never_guesses_which_annotation_was_meant(there: Any, data: DataTools) -> None:
    _images(there, "a.jpg", annotations=[box("car", 20, 10, 40, 40)])
    with pytest.raises(ToldError, match="look at the image first"):
        data.fix("yard", "a.jpg", remove=[1])
    data.dataset_look("yard", image="a.jpg")
    with pytest.raises(ToldError, match=r"No annotation of a\.jpg was shown as number 2"):
        data.fix("yard", "a.jpg", remove=[2])
    with pytest.raises(ToldError, match="each 0 to 1 of the picture"):
        data.fix("yard", "a.jpg", add=[NewBox(name="car", box=(20, 10, 40, 40))])


def _kept(there: Any, *labels: Any, slow: float = 0.0) -> list[Any]:
    """An image whose labels are kept as the platform keeps them: read whole, saved whole."""
    now = list(labels)

    def read(_d: str, _p: str) -> list[Any]:
        found = list(now)
        time.sleep(slow)
        return found

    def save(_d: str, _p: str, *, annotations: list[Any]) -> None:
        now[:] = annotations

    answer(there.annotations.get, read)
    answer(there.annotations.save, save)
    return now


def test_an_annotation_keeps_its_number_when_others_go(there: Any, data: DataTools) -> None:
    _images(there, "a.jpg")
    now = _kept(there, *(box(n, 20, 10, 40, 40) for n in ("car", "van", "bus")))
    answer(there.datasets.get, dataset("yard", "car", "van", "bus"))
    data.dataset_look("yard", image="a.jpg")
    more = [NewBox(name="car", box=(0.5, 0.5, 0.2, 0.2))]
    words = str(data.fix("yard", "a.jpg", remove=[1], add=more)[0])
    assert [line.split()[:2] for line in words.splitlines()[1:]] == [
        ["#2", "van"],
        ["#3", "bus"],
        ["#4", "car"],
    ]
    data.fix("yard", "a.jpg", remove=[2])
    assert [a.name for a in now] == ["bus", "car"]
    with pytest.raises(ToldError, match=r"Annotation 2 of a\.jpg is not there any more"):
        data.fix("yard", "a.jpg", remove=[2])


def test_two_fixes_of_one_image_at_once_are_both_kept(there: Any, data: DataTools) -> None:
    _images(there, "a.jpg")
    now = _kept(there, *(box(n, 20, 10, 40, 40) for n in ("car", "van", "bus")), slow=0.05)
    data.dataset_look("yard", image="a.jpg")
    both = [
        threading.Thread(target=data.fix, args=("yard", "a.jpg"), kwargs={"remove": [n]})
        for n in (1, 3)
    ]
    for t in both:
        t.start()
    for t in both:
        t.join()
    assert [a.name for a in now] == ["van"]


def test_a_class_somebody_adds_meanwhile_stays(there: Any, desk: Any) -> None:
    """The class list is written back whole: read just before, by one tool at a time."""
    names = ["car"]

    def update(_d: str, *, classes: list[Any]) -> Any:
        names[:] = [c["name"] if isinstance(c, dict) else c.name for c in classes]
        return dataset("yard", *names)

    def read(_d: str) -> Any:
        found = dataset("yard", *names)
        time.sleep(0.05)
        return found

    answer(there.datasets.get, read)
    answer(there.datasets.update, update)
    adds = [
        threading.Thread(target=desk.with_classes, args=("yard", [(n, "bbox")]))
        for n in ("van", "bus")
    ]
    for t in adds:
        t.start()
    for t in adds:
        t.join()
    assert sorted(names) == ["bus", "car", "van"]


def test_a_review_accepts_or_sends_back_and_says_what_failed(there: Any, data: DataTools) -> None:
    def review(_d: str, path: str, *, action: str, note: str | None = None) -> str:
        if path == "b.jpg":
            raise ServerError("busy", status_code=503)
        return "complete"

    answer(there.images.review, review)
    said = data.review("yard", ["a.jpg", "b.jpg"], "accept")
    assert said == "Accepted 1 image.\nb.jpg: busy"
    said = data.review("yard", ["a.jpg"], "flag", note="one is missed")
    assert said == "Sent 1 image back for a person to fix."
    there.images.review.assert_called_with(
        "yard", "a.jpg", action="request_changes", note="one is missed"
    )


# --------------------------------------------------------------------------------------------------------- bringing in


def test_uploads_are_sorted_out_by_what_they_are(
    there: Any, desk: Any, data: DataTools, tmp_path: Path
) -> None:
    (tmp_path / "a.jpg").write_bytes(picture())
    (tmp_path / "clip.mp4").write_bytes(b"0")
    (tmp_path / "more").mkdir()
    answer(there.images.bulk_upload, BulkUploadResult(succeeded=[image("a.jpg")], failed=[]))
    answer(
        there.images.upload_from_directory,
        SimpleNamespace(images_uploaded=5, images_skipped=2, failures=[]),
    )
    answer(there.video.upload, SimpleNamespace(video="v-1"))
    answer(there.video.extract_frames, SimpleNamespace(job_id=JOB))
    said = data.upload(
        "yard", [str(tmp_path / n) for n in ("a.jpg", "more", "clip.mp4")], every=0.5
    )
    assert said.splitlines() == [
        "Uploaded 1 image to yard.",
        "Uploaded 5 images from more, 2 were there.",
        "Taking a frame every 0.5 s of clip.mp4 into /clip: video-1a2b3c4d.",
    ]
    assert there.video.extract_frames.call_args.kwargs["sample_fps"] == 2


@pytest.mark.parametrize(
    ("name", "why"),
    [("nowhere.jpg", "There is no file at"), ("notes.txt", "neither an image nor a video")],
)
def test_what_cannot_be_uploaded_is_told_before_anything_is(
    data: DataTools, tmp_path: Path, name: str, why: str
) -> None:
    (tmp_path / "a.jpg").write_bytes(picture())
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(ToldError, match=why):
        data.upload("yard", [str(tmp_path / "a.jpg"), str(tmp_path / name)])


# ---------------------------------------------------------------------------------------------------------- labeling


def _quote(**more: Any) -> BatchQuote:
    row = {"total_images": 2, "estimated_credits": 50_000, "remaining_credits": 9_000_000}
    return BatchQuote.model_validate({"sufficient": True, **row, **more})


def test_labeling_is_priced_and_starts_only_when_told_to(there: Any, data: DataTools) -> None:
    answer(there.datasets.get, dataset("yard", "car"))
    answer(there.images.iter, [image("a.jpg"), image("b.jpg", annotations=4), image("c.jpg")])
    answer(there.auto_annotate.quote, _quote())
    plan = data.label("yard", ["car", "van"], prompts={"van": "white van"})
    assert (plan.what, plan.micro_usd) == (
        "Label 2 images of yard with SAM 3 (car, van)",
        50_000,
    )
    wanted = [
        {"name": "car", "output_type": "bbox"},
        {"name": "van", "output_type": "bbox", "prompt": "white van"},
    ]
    asked = there.auto_annotate.quote.call_args.kwargs
    assert (asked["images"], asked["classes"]) == (["id-a.jpg", "id-c.jpg"], wanted)

    # A price stands for a while: what a person added to the classes since is still there when it starts.
    answer(there.datasets.get, dataset("yard", "car", "bus"))
    answer(there.datasets.update, dataset("yard"))
    answer(there.auto_annotate.batch, BatchJob(job_id=JOB, status="pending"))
    started = plan.start()
    classes = there.datasets.update.call_args.kwargs["classes"]
    assert [c["name"] if isinstance(c, dict) else c.name for c in classes] == ["car", "bus", "van"]
    assert (started.key, started.kind) == (JOB, "job")
    assert "label-1a2b3c4d" in started.text
    assert there.auto_annotate.batch.call_args.args == ("yard", ["id-a.jpg", "id-c.jpg"])
    assert there.auto_annotate.batch.call_args.kwargs["wait"] is False


def test_labeling_leaves_what_has_labels_unless_asked(there: Any, data: DataTools) -> None:
    answer(there.datasets.get, dataset("yard", "car"))
    answer(there.images.iter, [image("a.jpg", annotations=1), image("b.jpg", annotations=4)])
    with pytest.raises(ToldError, match="Every image of yard has labels"):
        data.label("yard", ["car"])
    answer(there.auto_annotate.quote, _quote(total_images=1))
    data.label("yard", ["car"], redo=True, most=1)
    assert there.auto_annotate.quote.call_args.kwargs["images"] == ["id-a.jpg"]


@pytest.mark.parametrize(
    ("quote", "why"),
    [
        ({"exceeds_max_images": True, "max_images": 1000, "max_classes": 20}, "up to 1,000"),
        ({"sufficient": False}, "costs $0.05 and the organization has $9.00"),
    ],
)
def test_a_labeling_that_cannot_run_says_why(
    there: Any, data: DataTools, quote: dict[str, Any], why: str
) -> None:
    answer(there.datasets.get, dataset("yard", "car"))
    answer(there.images.iter, [image("a.jpg")])
    answer(there.auto_annotate.quote, _quote(**quote))
    assert why in str(data.label("yard", ["car"]).blocked)


def test_a_dataset_that_is_not_there_is_the_platforms_to_say(there: Any, data: DataTools) -> None:
    answer(there.images.iter, missing)
    with pytest.raises(Exception, match="nothing by that name"):
        data.label("nope", ["car"])


# ----------------------------------------------------------------------------------------------------------- taking out


def test_an_export_lands_on_this_device_in_the_format_asked_for(
    there: Any, data: DataTools, tmp_path: Path
) -> None:
    def write(_dataset: str, _export: str, *, output_path: Path) -> Path:
        output_path.write_bytes(b"PK" + b"0" * 2_499_998)
        return output_path

    answer(there.exports.create, export("coco"))
    answer(there.exports.download, write)
    said = data.dataset_export(
        "My yard", "yolo", folder=str(tmp_path), images=True, reviewed=True, classes=["car"]
    )
    assert (tmp_path / "My_yard-yolo.zip").exists()
    assert str(tmp_path / "My_yard-yolo.zip") in said
    assert "(2.5 MB)" in said
    (args, asked) = there.exports.create.call_args
    assert args == ("My yard",)
    assert there.exports.download.call_args.args == ("My yard", asked.pop("name"))
    assert asked == {
        "format": "yolo",
        "include_images": True,
        "class_filter": ["car"],
        "status_filter": "complete",
        "organize_by_split": True,
    }


# ------------------------------------------------------------------------------------- labels made elsewhere, and classes


def _put(images: int = 2, labels: int = 7, lost: tuple[str, ...] = ()) -> AnnotationImportReport:
    return AnnotationImportReport(
        dataset_name="yard",
        images_saved=images,
        annotations_saved=labels,
        unmatched_files=list(lost),
    )


def test_labels_come_with_the_images_from_coco_yolo_and_voc(
    there: Any, data: DataTools, tmp_path: Path
) -> None:
    (tmp_path / "coco.json").write_text("{}")
    answer(there.annotations.import_coco, _put())
    assert data.upload("yard", [], labels=str(tmp_path / "coco.json")) == (
        "Put 7 labels on 2 images."
    )
    assert there.annotations.import_coco.call_args.kwargs == {"coco": tmp_path / "coco.json"}

    yolo = tmp_path / "labels"
    yolo.mkdir()
    (tmp_path / "data.yaml").write_text("names: [car, van]\n")
    (yolo / "a.txt").write_text("1 0.5 0.5 0.2 0.2\n")
    answer(there.annotations.import_yolo, _put(1, 1, ("b.txt",)))
    said = data.upload("yard", [], labels=str(yolo))
    assert said.splitlines() == [
        "Put 1 label on 1 image.",
        "  1 file matched no image of yard: b.txt",
    ]
    sent = there.annotations.import_yolo.call_args.kwargs
    assert sent["class_names"] == ["car", "van"]
    assert list(sent["labels"].values()) == ["1 0.5 0.5 0.2 0.2\n"]

    voc = tmp_path / "xml"
    voc.mkdir()
    (voc / "one.xml").write_text("<annotation><filename>a.jpg</filename></annotation>")
    answer(there.annotations.import_pascal_voc, _put(1, 1))
    data.upload("yard", [], labels=str(voc))
    assert list(there.annotations.import_pascal_voc.call_args.kwargs["xml_by_filename"]) == [
        "a.jpg"
    ]


def test_an_upload_of_nothing_and_labels_that_are_not_there_are_told(
    data: DataTools, tmp_path: Path
) -> None:
    with pytest.raises(ToldError, match="nothing to upload"):
        data.upload("yard", [])
    with pytest.raises(ToldError, match="There is no file or folder"):
        data.upload("yard", [], labels=str(tmp_path / "none"))


def test_classes_are_renamed_merged_and_deleted_with_their_labels(
    there: Any, data: DataTools
) -> None:
    answer(there.datasets.get, dataset("yard", "car", "auto", "junk"))
    answer(there.datasets.update, dataset("yard"))
    answer(
        there.annotations.rename_class,
        lambda d, c, *, new_name: RenameClassResult(
            dataset_id=d,
            old_name=c,
            new_name=new_name,
            images_updated=1,
            annotations_updated=4,
            config_updated=True,
        ),
    )
    answer(
        there.annotations.merge_class,
        lambda d, c, *, into: MergeClassResult(
            dataset_id=d,
            source_name=c,
            target_name=into,
            images_updated=1,
            annotations_updated=2,
            config_updated=True,
        ),
    )
    answer(
        there.annotations.delete_class,
        lambda d, c, **_kw: DeleteClassResult(
            dataset_id=d, name=c, config_updated=True, images_updated=1, annotations_removed=1
        ),
    )
    said = data.dataset_classes(
        "yard", add=["van"], rename={"car": "vehicle"}, merge={"auto": "car"}, remove=["junk"]
    )
    assert said.splitlines() == [
        "Added van.",
        "auto is part of car now, with 2 labels.",
        "Deleted junk and 1 label.",
        "car is vehicle now, on 4 labels.",
    ]
    assert there.annotations.delete_class.call_args.kwargs == {"delete_annotations": True}


def test_a_class_the_dataset_lacks_stops_every_change(there: Any, data: DataTools) -> None:
    answer(there.datasets.get, dataset("yard", "car"))
    with pytest.raises(ToldError, match=r"yard has no class van\. The dataset's classes: car\."):
        data.dataset_classes("yard", rename={"car": "vehicle"}, remove=["van"])
    with pytest.raises(ToldError, match="There is nothing to change"):
        data.dataset_classes("yard")
