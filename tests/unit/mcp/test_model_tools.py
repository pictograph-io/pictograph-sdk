"""The tools for models (``_models``): training, testing, deploying, and what runs meanwhile."""

from __future__ import annotations

import datetime as dt
from itertools import chain, repeat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from PIL.Image import Image as PILImage

from pictograph.exceptions import ServerError
from pictograph.mcp import _models, _patience
from pictograph.mcp._data import DataTools
from pictograph.mcp._desk import ToldError
from pictograph.mcp._models import ModelTools, NewLine, NewZone, _way
from pictograph.mcp._money import Plan
from pictograph.models.auto_annotate import BatchJob
from pictograph.models.credit import CreditLedgerEntry
from pictograph.models.evaluation import EvaluationComputeOptions, ModelEvaluation
from pictograph.models.insights import DatasetInsights
from pictograph.models.training import AugmentationProfiles, TrainingQuote, TrainingRun
from pictograph.models.workflow import Workflow
from tests.unit.mcp.platform import (
    JOB,
    NOW,
    ORG,
    answer,
    box,
    dataset,
    deployed,
    deployment,
    downloads,
    export,
    image,
    job,
    missing,
    model,
    picture,
    price,
    workflow,
)


@pytest.fixture
def models(desk: Any) -> ModelTools:
    return ModelTools(desk)


# ------------------------------------------------------------------------------------------------------------ training


OFFERED = (
    "kestrl_detection",
    "kestrl_segmentation",
    "rfdetr_detection",
    "rfdetr_segmentation",
    "yolox",
)


def _labeled(
    there: Any,
    *,
    drawn: dict[str, int] | None = None,
    offered: tuple[str, ...] = OFFERED,
    **classes: int,
) -> None:
    about = {"class_annotation_counts": classes, "type_counts": drawn or {"bbox": 90}}
    answer(there.datasets.insights, DatasetInsights.model_validate(about))
    profiles = AugmentationProfiles.model_validate({"profiles": {p: {} for p in offered}})
    answer(there.training.augmentation_profiles, profiles)
    made: list[str] = []

    def create(_dataset: str, *, name: str, wait: bool = True, **_kw: Any) -> Any:
        assert len(name) <= 100
        made.append(f"{name} ({len(made)})")  # no two exports of a dataset have one name
        return export(made[-1])

    answer(there.exports.create, create)
    answer(there.exports.wait_for_completion, lambda _d, name, **_kw: export(name))
    answer(there.exports.delete, None)
    answer(there.exports.get, lambda _d, name: export(name, images=300))

    def quote(_d: str, name: str, *, pipeline_type: str, config: dict[str, Any]) -> TrainingQuote:
        return TrainingQuote.model_validate(
            {
                "dataset_id": "id-yard",
                "dataset_name": "yard",
                "export_id": f"id-{name}",
                "export_name": name,
                "image_count": 300,
                "pipeline_type": pipeline_type,
                "requested_gpu_type": "auto",
                "gpu_type": "a10g",
                "epochs": config.get("epochs", 100),
                "classes": config.get("classes") or list(classes),
                "estimate": {
                    "minutes": 10,
                    "high_minutes": 15,
                    "micro_usd_per_minute": 36_000,
                    "total_micro_usd": 360_000,
                },
                "balance": {
                    "budget_remaining_micro_usd": 1,
                    "required_to_start_micro_usd": 1,
                    "covers_estimate": True,
                },
                "can_start": True,
                "config": config,
            }
        )

    answer(there.training.quote, quote)
    there.made = made


def test_a_training_is_priced_from_a_snapshot_and_started_from_the_same_one(
    there: Any, models: ModelTools
) -> None:
    _labeled(there, car=80, van=10)
    plan = models.train("yard", size="nano", epochs=60, name="yard nano")
    assert plan.what == (
        "Train yard nano: KESTRL nano on 300 images, 2 classes (car, van), 60 epochs, about 10 min"
    )
    assert (plan.micro_usd, plan.most_micro_usd) == (360_000, 540_000)
    assert there.training.quote.call_args.kwargs == {
        "pipeline_type": "kestrl_detection",
        "config": {"model_size": "nano", "epochs": 60},
    }

    run = {"organization_id": ORG, "pipeline_type": "rfdetr_detection", "created_at": NOW}
    answer(
        there.training.create,
        TrainingRun.model_validate({"id": JOB, "name": "yard nano", "status": "queued", **run}),
    )
    started = plan.start()
    assert (started.key, "train-1a2b3c4d" in started.text) == (JOB, True)
    assert there.training.create.call_args.args == ("yard", there.made[0])
    assert there.training.create.call_args.kwargs["wait"] is False
    assert len(there.made) == 1


@pytest.mark.parametrize(
    ("drawn", "pipeline"),
    [
        ({"bbox": 90, "polygon": 3}, "kestrl_detection"),
        ({"polygon": 90, "bbox": 3}, "kestrl_segmentation"),
        ({"tag": 40}, "classification"),
        ({"keypoint": 40}, "rfdetr_keypoint"),
    ],
)
def test_the_task_is_how_the_dataset_is_labeled(
    there: Any, models: ModelTools, drawn: dict[str, int], pipeline: str
) -> None:
    _labeled(there, drawn=drawn, car=80)
    models.train("yard", size="nano")
    asked = there.training.quote.call_args.kwargs
    assert asked["pipeline_type"] == pipeline
    # a size is a detector's or a segmenter's; the others have none to choose
    assert ("model_size" in asked["config"]) == pipeline.endswith(("detection", "segmentation"))


@pytest.mark.parametrize(
    ("drawn", "pipeline", "words"),
    [
        ({"bbox": 90}, "rfdetr_detection", "RF-DETR nano"),
        ({"polygon": 90}, "rfdetr_segmentation", "RF-DETR Seg nano"),
    ],
)
def test_a_platform_that_does_not_offer_kestrl_trains_the_family_after_it(
    there: Any, models: ModelTools, drawn: dict[str, int], pipeline: str, words: str
) -> None:
    """An instance of one's own may have it closed, and would refuse every training an agent asks for."""
    _labeled(there, drawn=drawn, offered=OFFERED[2:], car=80)
    plan = models.train("yard", size="nano")
    asked = there.training.quote.call_args.kwargs
    assert (asked["pipeline_type"], asked["config"]["model_size"]) == (pipeline, "nano")
    assert words in plan.what


def test_an_anomaly_model_learns_from_its_normal_images(there: Any, models: ModelTools) -> None:
    _labeled(there, drawn={}, normal=0)
    models.train("line", normal_tag="good")
    assert there.training.quote.call_args.kwargs == {
        "pipeline_type": "patchcore",
        "config": {"normal_tag": "good"},
    }


def test_nothing_is_trained_on_no_labels_or_on_too_many_classes(
    there: Any, models: ModelTools
) -> None:
    _labeled(there, drawn={})
    with pytest.raises(ToldError, match="has no labels to learn from"):
        models.train("yard")
    _labeled(there, **{f"c{n:02}": 40 - n for n in range(20)})
    with pytest.raises(ToldError, match="has 20 labeled classes; a model learns up to 18") as told:
        models.train("yard")
    assert "c00, c01" in str(told.value)
    models.train("yard", classes=["c00", "c01"])
    assert there.training.quote.call_args.kwargs["config"] == {"classes": ["c00", "c01"]}


def test_a_run_that_may_not_start_says_why(there: Any, models: ModelTools) -> None:
    _labeled(there, car=80)
    quote = there.training.quote.side_effect

    def blocked(*a: Any, **kw: Any) -> TrainingQuote:
        why = {"can_start": False, "blocking": [{"code": "x", "message": "Add credit first."}]}
        return quote(*a, **kw).model_copy(
            update=TrainingQuote.model_validate({**quote(*a, **kw).model_dump(), **why}).__dict__
        )

    answer(there.training.quote, blocked)
    assert models.train("yard").blocked == "Add credit first."


# ----------------------------------------------------------------------------------------------------------- snapshots


def test_a_snapshot_serves_again_until_the_dataset_is_changed(
    there: Any, desk: Any, models: ModelTools
) -> None:
    _labeled(there, car=80)
    models.train("yard")
    models.train("yard", size="nano")
    assert len(there.made) == 1
    desk.changed("yard")
    models.train("yard")
    assert len(there.made) == 2


def test_only_what_a_review_accepted_is_trained_on_when_asked(
    there: Any, desk: Any, models: ModelTools
) -> None:
    _labeled(there, car=80)
    models.train("yard")
    with pytest.raises(ToldError, match="No image of yard is accepted yet: review"):
        models.train("yard", reviewed=True)
    about = {"class_annotation_counts": {"car": 80}, "type_counts": {"bbox": 80}}
    done = {**about, "status_counts": {"complete": 12, "annotate": 5}}
    answer(there.datasets.insights, DatasetInsights.model_validate(done))
    models.train("yard", reviewed=True)
    models.train("yard", reviewed=True, size="nano")
    models.train("yard")  # each kind serves again
    assert [c.kwargs.get("status_filter") for c in there.exports.create.call_args_list] == [
        None,
        "complete",
    ]
    assert there.training.quote.call_args.args[1] == there.made[0]
    # an image accepted since belongs in it
    answer(there.images.review, "complete")
    DataTools(desk).review("yard", ["b.jpg"], "accept")
    models.train("yard", reviewed=True)
    assert len(there.made) == 3


def test_only_a_snapshot_something_was_made_from_is_kept(
    there: Any, desk: Any, models: ModelTools
) -> None:
    _labeled(there, car=80)
    models.train("yard")
    desk.changed("yard")
    plan = models.train("yard")
    run = {"organization_id": ORG, "pipeline_type": "rfdetr_detection", "created_at": NOW}
    answer(
        there.training.create,
        TrainingRun.model_validate({"id": JOB, "name": "y", "status": "queued", **run}),
    )
    plan.start()
    desk.close()
    there.exports.delete.assert_called_once_with("yard", there.made[0])


# ------------------------------------------------------------------------------------------------------------- testing


def test_what_is_known_of_a_model_is_free(there: Any, models: ModelTools) -> None:
    row = model("yard nano", class_mapping={"classes": ["car", "van"]}, metrics={"mAP50": 0.7})
    answer(there.models.get, row)
    answer(there.model_evaluations.list, [])
    said = models.evaluate("yard nano")
    assert str(said).splitlines()[:2] == [
        "yard nano: object detection, mAP50 .70.",
        "Finds: car, van.",
    ]


@pytest.mark.parametrize("own", [True, False])
def test_a_test_is_priced_and_says_when_it_flatters(
    there: Any, models: ModelTools, own: bool
) -> None:
    _labeled(there, car=80)
    answer(there.models.get, model("yard nano"))
    answer(there.models.list, [model("yard nano")] if own else [model("another")])
    rate = {"gpus": [{"gpu": "t4", "label": "T4", "cost_per_hour_micro_usd": 1_080_000}]}
    answer(there.model_evaluations.compute_options, EvaluationComputeOptions.model_validate(rate))
    plan = models.evaluate("yard nano", "yard")
    assert isinstance(plan, Plan)
    assert plan.what.startswith("Test yard nano on 300 images of yard")
    assert ("flatters" in plan.what) == own
    assert 5_000 < plan.micro_usd < plan.most_micro_usd < 100_000


def _evaluation() -> ModelEvaluation:
    truth = [box("car", 20, 10, 40, 40).model_dump(mode="json")]
    wrong = [
        box("car", 21, 11, 40, 40, 0.9).model_dump(mode="json"),
        box("van", 120, 50, 40, 40, 0.8).model_dump(mode="json"),
    ]
    tally = {"tp": 1, "fp": 1, "fn": 0, "f1": 0.58}
    return ModelEvaluation.model_validate(
        {
            "id": JOB,
            "organization_id": ORG,
            "model_id": "id-m",
            "dataset_id": "id-yard",
            "status": "completed",
            "evaluated_images": 40,
            "overall_metrics": {
                **tally,
                "map": 0.61,
                "precision": 0.7,
                "recall": 0.5,
                "macro_f1": 0.5,
            },
            "per_class_metrics": [
                {
                    **tally,
                    "class_name": "car",
                    "precision": 0.9,
                    "recall": 0.8,
                    "f1": 0.85,
                    "support": 90,
                },
                {
                    **tally,
                    "class_name": "van",
                    "precision": 0.2,
                    "recall": 0.1,
                    "f1": 0.13,
                    "support": 9,
                },
            ],
            "worst_images": [
                {
                    "image_id": "i",
                    "filename": "a.jpg",
                    "tp": 1,
                    "fp": 1,
                    "fn": 0,
                    "gt_count": 1,
                    "pred_count": 2,
                    "predictions": wrong,
                    "ground_truth": truth,
                }
            ],
        }
    )


def test_a_tests_report_says_where_it_fails_and_shows_it(
    there: Any, desk: Any, models: ModelTools
) -> None:
    answer(there.model_evaluations.get, _evaluation())
    answer(there.models.get, missing)  # deleted since: its scores still stand
    answer(there.datasets.get, dataset("yard", "car"))
    answer(there.images.download, downloads(picture()))
    answer(there.images.get, image("a.jpg"))
    answer(there.credits.history, [])
    words, sheet = models.report(job("evaluation", "completed"))
    said = str(words).splitlines()
    assert said[0] == "On 40 images of yard:"
    assert said[1].startswith("mAP50 .61, precision .70, recall .50")
    assert said.index("  van: .20 .10 of 9") < said.index("  car: .90 .80 of 90")
    assert "  1 a.jpg: 0 missed, 1 wrong" in said
    assert isinstance(sheet, PILImage)
    assert desk.images("yard", ["1"]) == ["a.jpg"]


def test_a_tests_worst_images_keep_the_numbers_a_look_gave_them(
    there: Any, desk: Any, models: ModelTools
) -> None:
    desk.number(("yard",), ["c.jpg", "a.jpg"])
    answer(there.model_evaluations.get, _evaluation())
    answer(there.models.get, missing)
    answer(there.datasets.get, dataset("yard", "car"))
    answer(there.images.download, downloads(picture()))
    answer(there.images.get, image("a.jpg"))
    answer(there.credits.history, [])
    words, _ = models.report(job("evaluation", "completed"))
    assert "  2 a.jpg: 0 missed, 1 wrong" in str(words).splitlines()


def test_a_class_the_model_never_learned_is_no_fault_of_it(there: Any, models: ModelTools) -> None:
    tested = _evaluation()
    assert tested.per_class_metrics is not None
    none = {"tp": 0, "fp": 0, "fn": 3, "precision": 0, "recall": 0, "f1": 0, "support": 3}
    tested.per_class_metrics.append(
        type(tested.per_class_metrics[0]).model_validate({"class_name": "bus", **none})
    )
    answer(there.model_evaluations.get, tested)
    answer(there.models.get, model(class_mapping={"classes": [{"name": "Car"}, {"name": "van"}]}))
    answer(there.datasets.get, dataset("yard", "car"))
    answer(there.images.download, downloads(picture()))
    answer(there.images.get, image("a.jpg"))
    answer(there.credits.history, [])
    said = str(models.report(job("evaluation", "completed"))[0])
    assert (
        "The model was never taught bus (3 labels) and finds none, which lowers the score." in said
    )
    assert "  bus:" not in said
    assert "  van: .20 .10 of 9" in said


# ----------------------------------------------------------------------------------------------------------- deploying

LINE = NewLine(name="gate", start=(0, 0.5), end=(1, 0.5))
DOOR = NewZone(name="door", points=[(0.2, 0.2), (0.4, 0.6)], classes=["person"], stay=5)


@pytest.fixture
def fetched(models: ModelTools, monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """What was brought to this device."""
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        models, "fetch", lambda kind, ref, **kw: calls.append((kind, ref, kw.get("name")))
    )
    return calls


def test_a_model_is_deployed_here_by_default(
    there: Any, models: ModelTools, fetched: list[Any]
) -> None:
    answer(there.models.get, model("yard nano"))
    said = models.deploy("yard nano", name="gate cam")
    assert fetched == [("model", "yard nano", "gate cam")]
    assert str(said).startswith("gate cam is ready on this device.")


def test_lines_and_zones_become_a_workflow_that_watches_them(
    there: Any, models: ModelTools, fetched: list[Any]
) -> None:
    answer(there.models.get, model("yard nano"))
    answer(there.workflows.get, missing)
    answer(there.workflows.create, workflow("gate cam", {}))
    said = models.deploy("yard nano", name="gate cam", lines=[LINE], zones=[DOOR])
    made = there.workflows.create.call_args
    assert (made.args, made.kwargs["environment"]) == (("gate cam",), "edge")
    nodes = {n["id"]: n for n in made.kwargs["graph"]["nodes"]}
    assert [n["type"] for n in nodes.values()] == [
        "source",
        "model",
        "track",
        "measure",
        "visualize",
        "sink",
    ]
    assert nodes["m"]["config"]["confidence_threshold"] == 0.4
    line, door = nodes["ms"]["config"]["geometries"]
    assert line["polyline"]["path"] == [{"x": 0, "y": 500}, {"x": 1000, "y": 500}]
    assert (door["measure"], door["min_dwell_s"], door["classes"]) == ("dwell", 5, ["person"])
    corners = [(p["x"], p["y"]) for p in door["polygon"]["paths"][0]]
    assert corners == [(200, 200), (400, 200), (400, 600), (200, 600)]
    # an edge workflow runs wherever it is opened: it is never deployed
    there.workflows.deploy.assert_not_called()
    assert fetched == [("workflow", "gate cam", None)]
    assert "gate: moving up across it is in" in str(said)


def _made_here(there: Any, models: ModelTools) -> dict[str, Any]:
    """The graph a first deploy made."""
    answer(there.workflows.get, missing)
    answer(there.workflows.create, workflow("gate cam", {}))
    models.deploy("yard nano", name="gate cam", lines=[LINE], confidence=0.6)
    graph: dict[str, Any] = there.workflows.create.call_args.kwargs["graph"]
    return graph


def test_deploying_again_moves_the_lines_and_keeps_what_a_person_changed(
    there: Any, models: ModelTools, fetched: list[Any]
) -> None:
    answer(there.models.get, model("yard nano"))
    graph = _made_here(there, models)
    looks = next(n for n in graph["nodes"] if n["id"] == "v")
    looks["config"] = {"look": {"box": {"width": 5}}}
    answer(there.workflows.get, workflow("gate cam", graph))
    answer(there.workflows.update, workflow("gate cam", graph))
    moved = NewLine(name="gate", start=(0, 0.3), end=(1, 0.3))
    models.deploy("yard nano", name="gate cam", lines=[moved])
    nodes = {n["id"]: n for n in there.workflows.update.call_args.kwargs["graph"]["nodes"]}
    assert nodes["ms"]["config"]["geometries"][0]["polyline"]["path"][0] == {"x": 0, "y": 300}
    assert nodes["v"]["config"] == {"look": {"box": {"width": 5}}}
    assert nodes["m"]["config"]["confidence_threshold"] == 0.6


def test_deploying_the_same_again_changes_nothing(
    there: Any, models: ModelTools, fetched: list[Any]
) -> None:
    answer(there.models.get, model("yard nano"))
    answer(there.workflows.get, workflow("gate cam", _made_here(there, models)))
    models.deploy("yard nano", name="gate cam", lines=[LINE])
    there.workflows.update.assert_not_called()


def test_a_workflow_somebody_built_is_left_alone(
    there: Any, models: ModelTools, fetched: list[Any]
) -> None:
    answer(there.models.get, model("yard nano"))
    built = {"nodes": [{"id": "m", "type": "model"}, {"id": "x", "type": "sam3"}]}
    answer(there.workflows.get, workflow("line 4", built))
    with pytest.raises(ToldError, match="line 4 is a workflow somebody built"):
        models.deploy("yard nano", name="line 4", lines=[LINE])
    there.workflows.update.assert_not_called()
    assert fetched == []


def test_a_workflow_stays_where_it_was_made_to_run(
    there: Any, models: ModelTools, fetched: list[Any]
) -> None:
    answer(there.models.get, model("yard nano"))
    answer(there.workflows.get, workflow("gate cam", _made_here(there, models), "cloud"))
    with pytest.raises(ToldError, match="was made for the cloud"):
        models.deploy("yard nano", name="gate cam", lines=[LINE])


@pytest.mark.parametrize(
    ("lines", "zones", "why"),
    [
        ([NewLine(name="a", start=(0.5, 0.5), end=(0.5, 0.5))], [], "starts where it ends"),
        ([NewLine(name="a", start=(0, 300), end=(1, 300))], [], "each 0 to 1 of the picture"),
        ([], [NewZone(name="z", points=[(0.5, 0.5)])], "needs its corners"),
        ([LINE], [NewZone(name="gate", points=[(0, 0), (1, 1)])], "a name of its own"),
    ],
)
def test_a_place_that_cannot_be_is_told(
    there: Any,
    models: ModelTools,
    fetched: list[Any],
    lines: list[NewLine],
    zones: list[NewZone],
    why: str,
) -> None:
    answer(there.models.get, model("yard nano"))
    with pytest.raises(ToldError, match=why):
        models.deploy("yard nano", lines=lines, zones=zones)


@pytest.mark.parametrize(
    ("x", "y", "said"),
    [(0, -1, "up"), (0, 1, "down"), (1, 0, "right"), (-1, 0.1, "left"), (1, -1, "up and right")],
)
def test_a_way_across_a_line_is_said_in_words(x: float, y: float, said: str) -> None:
    assert _way(x, y) == said


def test_a_cloud_deployment_is_priced_by_the_hour_and_charged_while_it_runs(
    there: Any, models: ModelTools
) -> None:
    answer(there.models.get, model("yard nano"))
    deployed(there)
    answer(there.workflows.get, missing)
    answer(there.deployments.quote, price())
    plan = models.deploy("yard nano", name="gate", where="cloud")
    assert isinstance(plan, Plan)
    assert plan.price == "about $3.99 an hour"
    answer(there.deployments.create, SimpleNamespace(deployment=deployment("gate", "provisioning")))
    started = plan.start()
    assert (started.key, started.kind) == ("id-gate", "deployment")
    assert "wait('gate') says when it answers, or why it does not" in started.text


def test_a_deployment_that_is_up_says_how_it_is_called(there: Any, models: ModelTools) -> None:
    answer(there.models.get, model("yard nano"))
    deployed(there, deployment("gate 2"))
    assert models.deploy("yard nano", name="gate 2", where="cloud") == (
        "gate 2 is in the cloud already. gate 2 answers. Call the endpoint with `pictograph deployments predict 'gate 2' "
        "image.jpg` and the deployment's token in PICTOGRAPH_DEPLOY_TOKEN. The person finds the token in Pictograph: Deployments, "
        "gate 2, Analytics."
    )


@pytest.mark.parametrize(("status", "again"), [("paused", "resume"), ("failed", "create")])
def test_deploying_what_is_not_up_brings_it_up(
    there: Any, models: ModelTools, status: str, again: str
) -> None:
    """A failed one is never resumed (the platform refuses): it is made again."""
    answer(there.models.get, model("yard nano"))
    deployed(there, deployment("gate", status))
    answer(there.deployments.quote, price())
    answer(there.deployments.resume, deployment("gate", "provisioning"))
    answer(there.deployments.delete, None)
    answer(there.deployments.create, SimpleNamespace(deployment=deployment("gate", "provisioning")))
    plan = models.deploy("yard nano", name="gate", where="cloud")
    assert isinstance(plan, Plan)
    plan.start()
    assert there.deployments.resume.called == (again == "resume")
    assert there.deployments.create.called == there.deployments.delete.called == (again == "create")


def test_an_endpoint_in_a_state_from_later_is_told_and_never_made_again(
    there: Any, models: ModelTools
) -> None:
    """It may be running and serving somebody. Only one that is known to be down is woken, or deleted for a new one."""
    answer(there.models.get, model("yard nano"))
    deployed(there, deployment("gate", "resting-for-the-night"))
    answer(there.deployments.pause, deployment("gate", "paused"))
    assert models.deploy("yard nano", name="gate", where="cloud") == (
        "gate is in the cloud already. gate is resting-for-the-night."
    )
    for one in ("delete", "create", "resume", "pause"):
        getattr(there.deployments, one).assert_not_called()
    assert str(models.pause("gate", delete=False)).startswith(
        "Paused gate"
    )  # the platform's to say
    there.deployments.pause.assert_called_once_with("gate")


def test_a_name_deleted_deployments_had_is_free_again(there: Any, models: ModelTools) -> None:
    """The platform keeps their rows. Several of one name are no question to ask an agent: none of them is there."""
    answer(there.models.get, model("yard nano"))
    gone = [deployment("gate", "terminated", id=f"id-{n}") for n in range(2)]
    deployed(there, *gone)
    answer(there.workflows.get, missing)
    answer(there.deployments.quote, price())
    answer(there.deployments.create, SimpleNamespace(deployment=deployment("gate", "provisioning")))
    plan = models.deploy("yard nano", name="gate", where="cloud")
    assert isinstance(plan, Plan)
    plan.start()
    there.deployments.delete.assert_not_called()
    assert models.pause("gate", delete=True) is None  # and none of them is there to stop
    deployed(there, *gone, deployment("gate"))
    said = models.deploy("yard nano", name="gate", where="cloud")
    assert str(said).startswith("gate is in the cloud already.")


@pytest.mark.parametrize(
    ("where", "there_is", "why"),
    [
        ("cloud", {"model_id": "id-other"}, "gate deploys another model already"),
        ("edge", {"model_id": "id-other"}, "gate deploys another model already"),
        (
            "cloud",
            {"environment": "edge"},
            "gate deploys this model for a browser or an iPhone already",
        ),
        ("edge", {}, "gate deploys this model to the cloud already"),
    ],
)
def test_a_name_that_stands_for_something_else_is_refused(
    there: Any, models: ModelTools, where: Any, there_is: dict[str, Any], why: str
) -> None:
    answer(there.models.get, model("yard nano"))
    deployed(there, deployment("gate", **there_is))
    with pytest.raises(ToldError, match=why):
        models.deploy("yard nano", name="gate", where=where)


def test_a_name_means_one_thing_in_the_cloud(there: Any, models: ModelTools) -> None:
    """wait and stop take a name alone."""
    answer(there.models.get, model("yard nano"))
    deployed(there)
    answer(there.workflows.get, workflow("gate", {}, "cloud"))
    with pytest.raises(ToldError, match="Something else is deployed as gate already"):
        models.deploy("yard nano", name="gate", where="cloud")
    answer(there.workflows.get, missing)
    deployed(there, deployment("gate"))
    answer(there.deployments.quote, price())
    plan = models.deploy("yard nano", name="gate", where="cloud", lines=[LINE])
    assert isinstance(plan, Plan)
    with pytest.raises(ToldError, match="Something else is deployed as gate already"):
        plan.start()


def test_lines_in_the_cloud_are_served_from_the_workflows_create(
    there: Any, models: ModelTools
) -> None:
    """Deploying one that is served already is a 409 on the platform: only a failed or a paused one is started."""
    answer(there.models.get, model("yard nano"))
    deployed(there)
    answer(there.deployments.quote, price())
    made: list[Workflow] = []

    def create(name: str, *, graph: dict[str, Any], environment: str) -> Workflow:
        made.append(workflow(name, graph, environment, "provisioning"))
        return made[-1]

    def get(name: str) -> Workflow:
        return made[-1] if made else missing(name)

    there.workflows.create.side_effect = create
    there.workflows.get.side_effect = get
    plan = models.deploy("yard nano", name="gate cam", where="cloud", lines=[LINE])
    assert isinstance(plan, Plan)
    started = plan.start()
    assert (started.key, started.kind) == ("endpoint-gate cam", "deployment")
    graph = made[-1].graph
    served = (("active", None), ("resting-for-the-night", None))
    for status, asked in (*served, ("failed", "deploy"), ("paused", "resume")):
        made.append(workflow("gate cam", graph, "cloud", status))
        for start in ("deploy", "resume"):
            answer(getattr(there.workflows, start), made[-1])
            getattr(there.workflows, start).reset_mock()
        plan = models.deploy("yard nano", name="gate cam", where="cloud", lines=[LINE])
        assert isinstance(plan, Plan)
        plan.start()
        assert there.workflows.deploy.called == (asked == "deploy")
        assert there.workflows.resume.called == (asked == "resume")


def test_what_starts_in_the_cloud_is_waited_for_and_a_failure_is_told(
    there: Any, models: ModelTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deployment that failed 4 s after it was made was never told (2026-12-22, the first one tried live)."""
    monkeypatch.setattr(_models, "PAUSE_S", 0.01)
    stands = iter(
        [
            deployment("gate", "provisioning"),
            deployment("gate", "provisioning"),
            deployment("gate", "failed", error_message="Provisioning failed: no GPU."),
        ]
    )
    there.deployments.list.side_effect = lambda **_kw: [next(stands)]
    assert anyio.run(models.wait, "gate") == [
        "gate did not start: Provisioning failed: no GPU. stop('gate', delete=true) removes the deployment."
    ]
    there.jobs.list.assert_not_called()  # no handle ends so: a thousand jobs are not read for it
    deployed(there)
    answer(there.workflows.get, workflow("gate", {}, "cloud"))
    [said] = anyio.run(models.wait, "gate")
    assert "`pictograph workflows stream gate rtsp://...`" in str(said)
    answer(there.workflows.get, missing)
    with pytest.raises(ToldError, match="No job is named 'gate'"):
        anyio.run(models.wait, "gate")


def test_a_public_model_is_added_to_the_organization_once(there: Any, models: ModelTools) -> None:
    answer(there.models.get, missing)
    answer(there.models.iter, [])
    answer(there.models.fork, model("Street"))
    assert models._model("pictograph-research/street").name == "Street"
    there.models.fork.assert_called_once_with("pictograph-research", "street")
    answer(there.models.iter, [model("Street", slug="street")])
    models._model("pictograph-research/street")
    there.models.fork.assert_called_once()


# ---------------------------------------------------------------------------------------------- what runs, and its cost


def _run(status: str = "running", **more: Any) -> TrainingRun:
    row = {
        "id": JOB,
        "organization_id": ORG,
        "name": "yard nano",
        "pipeline_type": "rfdetr_detection",
        "status": status,
        "created_at": NOW,
    }
    return TrainingRun.model_validate({**row, **more})


def test_a_wait_answers_when_the_job_ends_with_what_it_made_and_cost(
    there: Any, desk: Any, models: ModelTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_models, "PAUSE_S", 0.01)
    states = chain([job(), job()], repeat(job(status="completed")))
    answer(there.jobs.get, lambda _id: next(states))
    answer(there.jobs.list, [job()])
    answer(there.training.get, _run(progress=50, model_id="id-m"))
    answer(there.models.get, model("yard nano", metrics={"mAP50": 0.71}))
    desk.purse.ledger.hold(ORG, JOB, "Train yard nano", 540_000, likely=360_000)
    charge = CreditLedgerEntry(
        id="c",
        operation="training",
        amount=-310_000,
        metadata={"training_run_id": JOB},
        created_at=dt.datetime.now(dt.timezone.utc),
    )
    answer(there.credits.history, [charge])
    (words,) = anyio.run(models.wait, "train-1a2b3c4d")
    assert str(words).splitlines()[0] == "yard nano is trained: object detection, mAP50 .71."
    assert str(words).endswith("Cost: $0.31.")


def test_a_wait_that_runs_out_says_how_far_it_is(
    there: Any, models: ModelTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_patience, "WAIT_S", 5.05)
    monkeypatch.setattr(_models, "PAUSE_S", 0.01)
    answer(there.jobs.list, [job()])
    answer(there.jobs.get, job())
    answer(
        there.training.get, _run(progress=50, current_epoch=30, total_epochs=60, eta_seconds=240)
    )
    (words,) = anyio.run(models.wait, "train-1a2b3c4d")
    assert words == (
        "yard nano: running, 50%, epoch 30 of 60, about 4 min left. "
        "Not done yet: wait('train-1a2b3c4d') goes on waiting."
    )


def test_jobs_are_said_in_words_and_named_for_wait(there: Any, models: ModelTools) -> None:
    labeling = job("auto_annotate", dataset_id="id-yard")
    labeling.detail.update(processed_images=32, total_images=40)
    answer(
        there.jobs.list,
        [labeling, job("export", "completed"), job("video_extract", "completed")],
    )
    answer(there.datasets.get, dataset("yard"))
    assert models.jobs().splitlines() == [
        "label-1a2b3c4d: labeling yard, running, 32 of 40",
        "video-1a2b3c4d: taking a video's frames into, completed",
    ]


def test_a_labeling_that_found_nothing_says_what_to_try(there: Any, models: ModelTools) -> None:
    answer(there.credits.history, [])
    answer(there.datasets.get, dataset("yard"))
    done = {"job_id": JOB, "status": "completed", "processed_images": 4}
    answer(there.auto_annotate.get_batch, BatchJob.model_validate(done))
    (words,) = models.report(job("auto_annotate", "completed", dataset_id="id-yard"))
    assert "Labeled 4 images of yard: 0 drafts." in str(words)
    assert "Try plainer words" in str(words)


def test_a_job_that_failed_says_why(there: Any, models: ModelTools) -> None:
    answer(there.datasets.get, dataset("yard"))
    failed = job("auto_annotate", "failed", dataset_id="id-yard", error="no GPU")
    assert models.report(failed) == ["Labeling yard failed: no GPU."]


def test_a_job_is_stopped_once(there: Any, models: ModelTools) -> None:
    answer(there.jobs.list, [job()])
    answer(there.jobs.get, job())
    answer(there.jobs.cancel, job(status="cancelled"))
    assert models.cancel("train-1a2b3c4d") == "Stopping train-1a2b3c4d."
    # one in a state from later is stopped as long as the platform names a way to
    answer(there.jobs.get, job(status="a-state-from-later", cancel_path="/developer/x/cancel"))
    assert models.cancel("train-1a2b3c4d") == "Stopping train-1a2b3c4d."
    answer(there.jobs.get, job(status="completed"))
    assert models.cancel("train-1a2b3c4d") == "train-1a2b3c4d had already completed."
    there.jobs.cancel.reset_mock()
    answer(there.jobs.list, [job("public_dataset_import")])
    answer(there.jobs.get, job("public_dataset_import"))
    assert models.cancel("import-1a2b3c4d") == (
        "import-1a2b3c4d cannot be stopped: it ends on its own. wait('import-1a2b3c4d') says when."
    )
    there.jobs.cancel.assert_not_called()


def test_a_cloud_deployment_is_paused_and_deleted_only_when_asked(
    there: Any, models: ModelTools
) -> None:
    deployed(there, deployment("gate"))
    answer(there.deployments.pause, deployment("gate", "paused"))
    answer(there.deployments.delete, None)
    assert str(models.pause("gate", delete=False)).startswith("Paused gate")
    there.deployments.delete.assert_not_called()
    assert models.pause("gate", delete=True) == "Deleted gate. The model is kept."
    there.deployments.pause.reset_mock()
    deployed(there, deployment("cam", environment="edge"))
    assert "costs nothing" in str(models.pause("cam", delete=False))
    deployed(there, deployment("cam", "failed", error_message="No GPU."))
    assert "cam did not start: No GPU." in str(models.pause("cam", delete=False))
    there.deployments.pause.assert_not_called()


def test_a_workflow_in_the_cloud_is_paused_and_only_one_made_here_is_deleted(
    there: Any, models: ModelTools, fetched: list[Any]
) -> None:
    answer(there.models.get, model("yard nano"))
    graph = _made_here(there, models)
    deployed(there)
    answer(there.workflows.get, workflow("gate cam", graph, "cloud"))
    answer(there.workflows.pause, workflow("gate cam", graph, "cloud", "paused"))
    answer(there.workflows.delete, None)
    assert str(models.pause("gate cam", delete=False)).startswith("Paused gate cam")
    assert models.pause("gate cam", delete=True) == "Deleted gate cam. The model is kept."
    there.workflows.delete.reset_mock()
    built = {"nodes": [{"id": "m", "type": "model"}, {"id": "x", "type": "sam3"}]}
    answer(there.workflows.get, workflow("line 4", built, "cloud"))
    with pytest.raises(ToldError, match="line 4 is a workflow somebody built, with its runs"):
        models.pause("line 4", delete=True)
    there.workflows.delete.assert_not_called()
    answer(there.workflows.get, missing)
    assert models.pause("line 5", delete=True) is None


def test_the_budget_lists_each_step_at_what_it_cost(
    there: Any, desk: Any, models: ModelTools
) -> None:
    desk.purse.ledger.hold(ORG, "a", "Label 4 images", 50_000)
    desk.purse.ledger.settle(ORG, "a", 42_000)
    desk.purse.ledger.hold(ORG, JOB, "Train yard", 540_000)
    answer(there.credits.history, [])
    answer(there.jobs.get, job())
    assert models.budget().splitlines() == [
        "No budget is set, so the person is asked before anything paid. Spent this month: $0.58.",
        "  Label 4 images: $0.04",
        "  Train yard: $0.54 set aside, running",
    ]


def test_a_charge_that_cannot_be_read_is_an_error_not_a_zero(
    there: Any, models: ModelTools, desk: Any
) -> None:
    desk.purse.ledger.hold(ORG, JOB, "Train yard", 540_000)
    answer(there.credits.history, ServerError("busy", status_code=503))
    with pytest.raises(ServerError):
        models.budget()


# ------------------------------------------------------------------------------------------------------- taking it home


def test_a_model_comes_to_this_device_as_a_file_with_the_lines_that_run_it(
    there: Any, desk: Any, tmp_path: Path
) -> None:
    def write(_model: str, *, output_path: Path, **_kw: Any) -> Path:
        output_path.write_bytes(b"0" * 12_300_000)
        return output_path

    answer(there.models.get, model("Dock people"))
    answer(there.models.download, write)
    said = ModelTools(desk).model_export("Dock people", folder=str(tmp_path))
    path = tmp_path / "Dock_people.onnx"
    assert said.splitlines()[0] == f"Dock people as onnx: {path.resolve()} (12.3 MB)."
    assert "get_model('Dock people', task='object_detection')" in said
    asked = there.models.download.call_args.kwargs
    assert (asked["format"], asked["precision"]) == ("onnx", None)
