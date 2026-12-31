"""``pictograph models {list,get,update,download,fork,delete,predict,evaluate,evaluate-options,evaluations,evaluation,versions,set-version,files,download-file}``."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import typer

from pictograph._image_input import read_image
from pictograph.cli import _inputs
from pictograph.cli._choices import choice as _choice
from pictograph.cli._client import get_client
from pictograph.cli._draw import DRAW_HELP, LOOK_HELP, Drawer
from pictograph.cli._errors import CliError, ExitCode, command_group
from pictograph.cli._format import err_console, print_error, print_json, print_table
from pictograph.exceptions import PollTimeoutError
from pictograph.inference import ClassificationModel

if TYPE_CHECKING:
    from pictograph.client import Client
    from pictograph.models.evaluation import ModelEvaluation
    from pictograph.models.model import ModelVersionEntry

app = command_group(no_args_is_help=True)

# Printed when a --remote batch stops at a 429: hosted capacity is shared by every
# user and resets daily, while a local run has no platform limit at all.
_REMOTE_STOP_HINT = (
    " Hosted capacity is shared and resets daily; drop --remote to run the model on "
    'this device (pip install "pictograph[inference]"), which has no platform limit.'
)


@app.command("list", help="List trained models in your organization.")
def list_models(
    dataset: Annotated[
        str | None, typer.Option("--dataset", help="Only models trained on this dataset.")
    ] = None,
    status: Annotated[
        str | None, typer.Option("--status", help="training, ready or failed.")
    ] = None,
    model_type: Annotated[
        str | None,
        typer.Option(
            "--type",
            help=(
                "object_detection, semantic_segmentation, instance_segmentation, "
                "classification or keypoint_detection."
            ),
        ),
    ] = None,
    limit: Annotated[
        int,
        typer.Option(
            "--limit", "-n", min=1, help="How many to return (pages through the API as needed)."
        ),
    ] = 50,
    json_output: Annotated[bool, typer.Option("--json")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    # Paged: one request takes at most 100 rows, and a larger --limit used to 422.
    models = list(
        client.models.iter(
            dataset=dataset,
            status=status,  # type: ignore[arg-type]
            model_type=model_type,  # type: ignore[arg-type]
            page_size=min(limit, 100),
            max_total=limit,
        )
    )
    if json_output:
        print_json([m.model_dump(mode="json", exclude_none=True) for m in models])
        return
    rows = [
        {
            "name": m.name,
            "id": m.id,
            "type": m.model_type,
            "arch": m.architecture,
            "status": m.status,
            "version": m.version,
        }
        for m in models
    ]
    print_table(rows, title=f"Models ({len(rows)})")


@app.command("get", help="Fetch a single trained model by name or UUID.")
def get_model(
    model: Annotated[str, typer.Argument(help="Model name (org-unique) or UUID.")],
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    result = client.models.get(model)
    print_json(result.model_dump(mode="json", exclude_none=True))


@app.command("update", help="Change a model's name, description, README, visibility or license.")
def update_model(
    model: Annotated[str, typer.Argument(help="The model's name.")],
    name: Annotated[str | None, typer.Option("--name", help="Rename the model to this.")] = None,
    description: Annotated[str | None, typer.Option("--description")] = None,
    readme: Annotated[str | None, typer.Option("--readme")] = None,
    visibility: Annotated[
        str | None, typer.Option("--visibility", help="'public' (Explore) or 'private'. Admin+.")
    ] = None,
    license: Annotated[
        str | None,
        typer.Option("--license", help="A license id, e.g. mit ('custom' with --license-text)."),
    ] = None,
    license_text: Annotated[
        str | None, typer.Option("--license-text", help="A custom license's terms.")
    ] = None,
    hf_mirror: Annotated[
        bool | None,
        typer.Option(
            "--hf-mirror/--no-hf-mirror",
            help="Mirror the model to Hugging Face while public (on by default). Admin+.",
        ),
    ] = None,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    if visibility is not None and visibility not in ("private", "public"):
        raise typer.BadParameter(
            "--visibility must be 'private' or 'public'", param_hint="--visibility"
        )
    client = get_client(api_key)
    result = client.models.update(
        model,
        name=name,
        description=description,
        readme=readme,
        visibility=visibility,  # type: ignore[arg-type]
        license=license,
        license_custom_text=license_text,
        hf_publish_enabled=hf_mirror,
    )
    print_json(result.model_dump(mode="json", exclude_none=True))


# The weights containers `models download` can fetch. This is the DOWNLOAD route's
# own vocabulary (a raw file fetch names the FILE), which is deliberately not the
# loader's `format=` - see `Models.download` for the correspondence. It used to list
# only onnx/pytorch, so `--format safetensors` was refused client-side on a model
# that published one.
_DOWNLOAD_FORMATS = ("onnx", "pytorch", "safetensors", "pte", "engine")


@app.command("download", help="Download a trained model's weights file.")
def download_model(
    model: Annotated[str, typer.Argument(help="Model name (org-unique) or UUID.")],
    output: Annotated[Path, typer.Option("--output", "-o")],
    fmt: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help=(
                "Weights format: 'onnx' (default), 'pytorch' (the native .pth), "
                "'safetensors', 'pte' (ExecuTorch) or 'engine' (TensorRT). A format "
                "the model does not publish is refused, never substituted."
            ),
        ),
    ] = "onnx",
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    if fmt not in _DOWNLOAD_FORMATS:
        raise typer.BadParameter(
            f"--format must be one of {', '.join(_DOWNLOAD_FORMATS)}", param_hint="--format"
        )
    client = get_client(api_key)
    model_id = client.models.get(model).id
    output.parent.mkdir(parents=True, exist_ok=True)
    client.models.download(model=model_id, output_path=output, format=fmt)  # type: ignore[arg-type]
    print_json(
        {
            "model_id": model_id,
            "format": fmt,
            "output_path": str(output),
            "size_bytes": output.stat().st_size if output.is_file() else None,
        }
    )


@app.command(
    "fork",
    help=(
        "Import (fork) a public model into your organization. Name the model as ORG MODEL or "
        "as one org/model (the REF `pictograph explore models` prints)."
    ),
)
def fork_model(
    organization: Annotated[
        str,
        typer.Argument(
            help="Organization slug that owns the source model, or the whole org/model."
        ),
    ],
    model: Annotated[
        str | None,
        typer.Argument(help="The public model's slug or name (omit with org/model)."),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option(
            "--name",
            help="Name for the copy in your organization (default: the source's name).",
        ),
    ] = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    if model is None:
        org, sep, model = organization.partition("/")
        if not sep or not org.strip() or not model.strip():
            raise typer.BadParameter(
                "name the model as ORG MODEL or org/model, e.g. "
                "pictograph-research/pictograph-sceneparse150-m",
                param_hint="organization",
            )
        organization, model = org.strip(), model.strip()
    client = get_client(api_key)
    imported = client.models.fork(organization, model, name=name)
    if json_output:
        print_json(imported.model_dump(mode="json", exclude_none=True))
        return
    print_table(
        [
            {
                "name": imported.name,
                "id": imported.id,
                "type": imported.model_type,
                "status": imported.status,
                "forked_from": imported.forked_from_model_id,
            }
        ],
        title="Imported model",
    )


@app.command(
    "delete",
    help="Delete one or more trained models (requires admin or owner role). "
    "Pass multiple UUIDs for a single server-side bulk delete.",
)
def delete_model(
    model_ids: Annotated[
        list[str], typer.Argument(help="A model name/UUID, or multiple UUIDs for a bulk delete.")
    ],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation prompt.")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    n = len(model_ids)
    prompt = (
        f"Delete model {model_ids[0]!r}? This cannot be undone."
        if n == 1
        else f"Delete {n} models? This cannot be undone."
    )
    if not yes and not typer.confirm(prompt):
        raise typer.Abort()
    client = get_client(api_key)
    if n == 1:
        # Single arg may be a name or a UUID - resolve, then delete by id.
        model_id = client.models.get(model_ids[0]).id
        client.models.delete(model=model_id)
        print_json({"model_id": model_id, "deleted": True})
        return
    # Multiple ids → one atomic server-side bulk delete (no client fan-out).
    result = client.models.bulk_delete(model_ids)
    print_json(result.model_dump(mode="json"))


@app.command(
    "predict",
    help="Run a trained model on images, a video's frames (--video) or a dataset's "
    # `\\[`: Rich renders --help, and read `[inference]` as markup (it dropped it).
    "images (--dataset, read-only): locally (needs: pip install 'pictograph\\[inference]') "
    "or, with --remote, on Pictograph. Images can be paths, globs, URLs or - (stdin).",
)
def predict(
    model: Annotated[str, typer.Argument(help="Model name.")],
    images: Annotated[list[str] | None, typer.Argument(help=_inputs.HELP)] = None,
    confidence: Annotated[
        float, typer.Option("--confidence", "-c", help="Minimum score to keep (0-1).")
    ] = 0.5,
    top_k: Annotated[
        int | None,
        typer.Option(
            "--top-k",
            min=1,
            help="Classification models: at most this many classes. Default: every class "
            "at or above --confidence, best first, or the best one when none is.",
        ),
    ] = None,
    remote: Annotated[
        bool,
        typer.Option(
            "--remote",
            help="Run on Pictograph instead of locally: nothing to install, free, one "
            "hosted call per image or frame from a capacity every user shares each "
            "day - run locally for a video or a dataset of any size.",
        ),
    ] = False,
    video: Annotated[list[str] | None, typer.Option("--video", help=_inputs.VIDEO_HELP)] = None,
    sample_fps: Annotated[
        float | None,
        typer.Option("--sample-fps", min=_inputs.MIN_SAMPLE_FPS, help=_inputs.SAMPLE_FPS_HELP),
    ] = None,
    dataset: Annotated[str | None, typer.Option("--dataset", help=_inputs.DATASET_HELP)] = None,
    directory: Annotated[
        str | None, typer.Option("--directory", help=_inputs.DIRECTORY_HELP)
    ] = None,
    limit: Annotated[int | None, typer.Option("--limit", min=1, help=_inputs.LIMIT_HELP)] = None,
    draw: Annotated[str | None, typer.Option("--draw", help=DRAW_HELP)] = None,
    look: Annotated[str | None, typer.Option("--look", help=LOOK_HELP)] = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
    jsonl: Annotated[
        bool,
        typer.Option(
            "--jsonl",
            help="One JSON object per image or frame, one per line: {input, result} or "
            "{input, error}. Always used for several images, a video or a dataset.",
        ),
    ] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    source = _inputs.parse_source(
        images,
        video=video,
        sample_fps=sample_fps,
        dataset=dataset,
        directory=directory,
        limit=limit,
    )
    # Checked before anything runs: a target that cannot hold what is drawn, a look that is no look.
    drawer = Drawer.open(draw, source, look)
    client = get_client(api_key)
    # A dataset's storage state and first page are checked here, before the model
    # is loaded: a typo in the dataset name should not cost a weights download.
    items = _inputs.open_items(source, client, frames="jpeg" if remote else "array")
    # Resolve the model ONCE, before the first image: an unknown name stops here,
    # and a batch costs one lookup rather than one per image.
    local_model = None if remote else client.models.load(model, confidence=confidence)
    hosted_id = client.models.get(model).id if remote else None

    def run(image: Any) -> Any:
        if local_model is not None:
            if top_k is not None and isinstance(local_model, ClassificationModel):
                return local_model.predict(image, top_k=top_k)
            return local_model.predict(image)
        data, filename = read_image(image)
        return client.models._predict_resolved(
            str(hosted_id),
            data,
            filename,
            confidence=confidence,
            top_k=top_k,
        )

    if jsonl or not source.single_image:
        try:
            _inputs.emit(
                items,
                run,
                stop_hint=_REMOTE_STOP_HINT if remote else "",
                dump=lambda result: result.model_dump(mode="json", exclude_none=True),
                after=(lambda item, image, result: {"drawn": drawer.draw(item, image, result)})
                if drawer is not None
                else None,
            )
        finally:
            if drawer is not None:
                drawer.close()
        return

    (item,) = list(items)
    loaded = item.load()
    result = run(loaded)
    if drawer is not None:
        err_console.print(f"Drawn: {drawer.draw(item, loaded, result)}")
    if json_output:
        print_json(result.model_dump(mode="json", exclude_none=True))
        return
    if result.model_type == "text_recognition":
        said, sure = (
            (result.caption, result.caption_confidence)
            if remote
            else (result.text, result.confidence)
        )
        print_table(
            [{"text": said or "", "confidence": round(float(sure or 0), 4)}],
            title="text_recognition",
        )
        return
    if remote:
        if result.model_type == "anomaly_detection":
            _print_anomaly(
                result.tags[0] if result.tags else None,
                result.anomaly_score,
                result.is_anomalous,
                [
                    (str(a.get("name")), round(float(a.get("confidence") or 0), 4))
                    for a in result.annotations
                ],
            )
            return
        if result.tags:
            print_table(
                [{"class": t} for t in result.tags],
                title=f"{result.model_type} - top classes",
            )
        else:
            print_table(
                [
                    {
                        "name": a.get("name"),
                        "type": a.get("type"),
                        "confidence": round(float(a.get("confidence") or 0), 4),
                    }
                    for a in result.annotations
                ],
                title=f"{result.model_type} - {len(result.annotations)} prediction(s)",
            )
        return
    if result.model_type == "anomaly_detection":
        _print_anomaly(
            result.label,
            result.score,
            result.is_anomalous,
            [(p.name, round(p.confidence or 0, 4)) for p in result.predictions],
        )
    elif result.model_type == "classification":
        rows = [{"class": c.name, "confidence": round(c.confidence, 4)} for c in result.classes]
        print_table(rows, title=f"{result.model_type} - top classes")
    else:
        rows = [
            {"name": p.name, "type": p.type, "confidence": round(p.confidence, 4)}
            for p in result.predictions
        ]
        print_table(rows, title=f"{result.model_type} - {len(rows)} prediction(s)")


# ─────────────────────────── evaluations ───────────────────────────
# `client.model_evaluations` from the CLI. An evaluation runs the model
# over an EXPORT on Pictograph and scores it against that export's labels; the
# labels are never changed. The three commands are the noun's three questions:
# start one (`evaluate`), which exist (`evaluations`), and how did this one do
# (`evaluation`, which also waits, writes the report and cancels).

_EVAL_POLL_INTERVAL = 3.0
_EVAL_TIMEOUT = 1800.0
# The developer API serves the JSON report only (`GET .../{id}/export`); the HTML
# report is built in the app's evaluation view. A report path that asks for HTML
# or PDF is refused up front rather than filled with JSON under that name.
_NOT_JSON_REPORT = (".html", ".htm", ".pdf")

_WaitOption = Annotated[
    bool,
    typer.Option("--wait", help="Block until the evaluation finishes, then print the metrics."),
]
_TimeoutOption = Annotated[
    float,
    typer.Option(
        "--timeout",
        min=1.0,
        help="With --wait: seconds to wait. The evaluation keeps running after the timeout.",
    ),
]
_PollOption = Annotated[
    float,
    typer.Option("--poll-interval", min=0.5, help="With --wait: seconds between status checks."),
]


def _check_thresholds(iou: float, confidence: float) -> None:
    # The API's own bounds for an evaluation, checked here so a typo costs no
    # request: 0 < IoU <= 1, 0 <= confidence <= 1.
    if not 0.0 < iou <= 1.0:
        raise typer.BadParameter("must be above 0 and at most 1", param_hint="--iou")
    if not 0.0 <= confidence <= 1.0:
        raise typer.BadParameter("must be between 0 and 1", param_hint="--confidence")


def _headline(ev: ModelEvaluation) -> tuple[str, float | None]:
    """The metric an evaluation of this model family is read by.

    The server fills exactly one family's headline (ModelEvaluation's own rule):
    mIoU for semantic segmentation, accuracy for classification and text recognition, mAP at the
    evaluation's IoU threshold for detection and instance segmentation, the
    image AUROC for an anomaly model (which also says an accuracy).
    """
    m = ev.overall_metrics
    if m is None:
        return ("", None)
    if m.auroc is not None:
        return ("AUROC", m.auroc)
    if m.miou is not None:
        return ("mIoU", m.miou)
    if m.accuracy is not None:
        return ("accuracy", m.accuracy)
    return (f"mAP@{ev.iou_threshold:g}", m.map)


def _num(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _images(ev: ModelEvaluation) -> str:
    done = f"{ev.evaluated_images}/{ev.total_images}"
    return f"{done} ({ev.failed_images} failed)" if ev.failed_images else done


# What an evaluation may run on (the API's own choices: client.model_evaluations.compute_options()).
_PRECISIONS: tuple[Literal["fp32", "fp16"], ...] = ("fp32", "fp16")
_GPUS: tuple[Literal["t4", "l4"], ...] = ("t4", "l4")


def _print_evaluation(ev: ModelEvaluation) -> None:
    label, value = _headline(ev)
    m = ev.overall_metrics
    anomaly = ev.anomaly_metrics
    text = ev.text_metrics
    # No boxes to match, so no IoU threshold: said while it is running too.
    boxless = (ev.config or {}).get("model_type") in ("anomaly_detection", "text_recognition")
    # One evaluation reads as field / value rows: a dozen columns side by side do not
    # fit a terminal, and Rich would cut the metric names first.
    fields: list[tuple[str, Any]] = [
        ("id", ev.id),
        ("status", ev.status),
        ("progress", f"{ev.progress}%"),
        ("images", _images(ev)),
        *([] if boxless or anomaly or text else [("IoU threshold", ev.iou_threshold)]),
        ("confidence threshold", ev.confidence_threshold),
        ("GPU / precision", f"{ev.gpu_type.upper()} / {ev.precision.upper()}"),
    ]
    if m is not None:
        fields += [
            (label, _num(value)),
            ("precision", _num(m.precision)),
            ("recall", _num(m.recall)),
            ("F1", _num(m.f1)),
        ]
    if anomaly is not None:
        image, pixel = anomaly.image, anomaly.pixel
        fields += [
            ("AUPR", _num(image.average_precision)),
            ("best F1", f"{_num(image.best_f1)} at confidence {image.best_f1_confidence:g}"),
        ]
        if pixel is not None:
            fields += [
                ("pixel AUROC", _num(pixel.auroc)),
                (f"AUPRO (FPR <= {pixel.aupro_fpr_limit:g})", _num(pixel.aupro)),
                ("pixel F1 / IoU", f"{_num(pixel.f1)} / {_num(pixel.iou)}"),
            ]
    if text is not None:
        fields += [
            ("character error rate", _num(m.character_error_rate if m is not None else None)),
            ("accuracy, any case", _num(text.accuracy_any_case)),
        ]
        if text.sure_from is not None:
            fields.append(
                (
                    "99% right from",
                    f"confidence {text.sure_from.confidence:g}, "
                    f"which answers {text.sure_from.answered:.0%} of the images",
                )
            )
    print_table([{"field": k, "value": v} for k, v in fields], title="Model evaluation")
    if ev.error_message:
        print_error(ev.error_message)
    if anomaly is not None and anomaly.by_tag:
        print_table(
            [
                {
                    "tag": t.tag,
                    "anomalous": t.n_anomalous,
                    "normal": f"{t.n_normal} ({'same tag' if t.negatives == 'tag' else 'all'})",
                    "auroc": _num(t.auroc),
                    "recall": _num(t.recall),
                    "false alarms": _num(t.false_alarm_rate),
                }
                for t in anomaly.by_tag
            ],
            title=f"By tag ({len(anomaly.by_tag)})",
        )
    if not ev.per_class_metrics:
        return
    semantic = m is not None and m.miou is not None
    detection = label.startswith("mAP")
    rows: list[dict[str, Any]] = []
    for c in ev.per_class_metrics:
        r: dict[str, Any] = {
            **(
                {"character": "(space)" if c.class_name == " " else c.class_name}
                if text is not None
                else {"class": c.class_name}
            ),
            "support": c.support,
        }
        if semantic:
            r["iou"] = _num(c.iou)
            r["dice"] = _num(c.dice)
        r["precision"] = _num(c.precision)
        r["recall"] = _num(c.recall)
        r["f1"] = _num(c.f1)
        if detection:
            r["ap"] = _num(c.ap)
        rows.append(r)
    print_table(rows, title=f"Per {'character' if text is not None else 'class'} ({len(rows)})")
    if text is not None and text.confusions:
        print_table(
            [
                {
                    "character": t.character or "(nothing)",
                    "read as": t.read_as or "(left out)",
                    "count": t.count,
                }
                for t in text.confusions[:20]
            ],
            title="Taken for another",
        )


def _emit_evaluation(ev: ModelEvaluation, json_output: bool) -> None:
    if json_output:
        print_json(ev.model_dump(mode="json", exclude_none=True))
    else:
        _print_evaluation(ev)


def _wait_for_evaluation(
    client: Client, evaluation_id: str, *, timeout: float, poll_interval: float
) -> ModelEvaluation:
    err_console.print(
        f"[dim]Waiting for evaluation {evaluation_id} (up to {timeout:.0f}s)...[/dim]",
        soft_wrap=True,
    )
    try:
        return client.model_evaluations.wait_for_completion(
            evaluation_id, poll_interval=poll_interval, timeout=timeout
        )
    except PollTimeoutError:
        # The SDK's message names the Python call; on the CLI the next step is a command.
        raise CliError(
            f"Evaluation {evaluation_id} did not finish within {timeout:.0f}s and keeps "
            f"running on Pictograph: wait again with "
            f"`pictograph models evaluation {evaluation_id} --wait`.",
            exit_code=ExitCode.STILL_RUNNING,
            code="wait_timeout",
        ) from None


@app.command(
    "evaluate",
    help="Score a model against one of a dataset's exports, on Pictograph: precision, "
    "recall, F1 and mAP per class (accuracy for a classifier, mIoU for semantic "
    "segmentation, AUROC and AUPRO for an anomaly model against the tags and mask "
    "classes you assign). The export's images and classes are the eval set; your labels are "
    "never changed. The evaluation runs on the model's TensorRT engine at --precision on --gpu (a "
    "model's first evaluation there builds that engine first, not billed), billed by the "
    "second of GPU time. Prints the new evaluation's id at once; --wait blocks until "
    "the evaluation finishes, then prints the metrics.",
)
def evaluate(
    model: Annotated[str, typer.Argument(help="Model name (org-unique) or UUID.")],
    dataset: Annotated[str, typer.Option("--dataset", help="The dataset the export belongs to.")],
    export: Annotated[
        str,
        typer.Option(
            "--export",
            help="A completed export of that dataset. Pick one the model did not train on.",
        ),
    ],
    iou: Annotated[
        float,
        typer.Option(
            "--iou",
            help="Minimum IoU for a prediction to match a labelled object (above 0, at most 1).",
        ),
    ] = 0.5,
    confidence: Annotated[
        float,
        typer.Option("--confidence", "-c", help="Minimum score to keep a prediction (0-1)."),
    ] = 0.5,
    precision: Annotated[
        str | None,
        typer.Option(
            "--precision",
            help="The precision of the model's TensorRT engine: fp16 (the default) or fp32.",
        ),
    ] = None,
    gpu: Annotated[
        str | None,
        typer.Option("--gpu", help="The GPU to evaluate on: t4 (the default) or l4."),
    ] = None,
    normal_tag: Annotated[
        list[str] | None,
        typer.Option(
            "--normal-tag",
            help="Anomaly model: an export tag that marks a NORMAL image (repeat for more; "
            "default: the tag the model trained on).",
        ),
    ] = None,
    anomalous_tag: Annotated[
        list[str] | None,
        typer.Option(
            "--anomalous-tag",
            help="Anomaly model: an export tag that marks an ANOMALOUS image (repeat for more; "
            "default: 'anomalous').",
        ),
    ] = None,
    mask_class: Annotated[
        list[str] | None,
        typer.Option(
            "--mask-class",
            help="Anomaly model: a class whose polygons and boxes outline the anomalies - the maps "
            "are then scored pixel by pixel (repeat for more; default: the model's anomaly label, "
            "else 'defect', when the export has that class).",
        ),
    ] = None,
    no_mask: Annotated[
        bool,
        typer.Option("--no-mask", help="Anomaly model: score no pixels (no mask class)."),
    ] = False,
    wait: _WaitOption = False,
    timeout: _TimeoutOption = _EVAL_TIMEOUT,
    poll_interval: _PollOption = _EVAL_POLL_INTERVAL,
    json_output: Annotated[bool, typer.Option("--json")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    _check_thresholds(iou, confidence)
    precision_choice = _choice("--precision", precision, _PRECISIONS)
    gpu_choice = _choice("--gpu", gpu, _GPUS)
    if no_mask and mask_class:
        raise typer.BadParameter(
            "--no-mask scores no pixels; drop --mask-class", param_hint="--no-mask"
        )
    client = get_client(api_key)
    created = client.model_evaluations.create(
        model,
        dataset=dataset,
        export=export,
        iou_threshold=iou,
        confidence_threshold=confidence,
        precision=precision_choice,
        gpu=gpu_choice,
        normal_tags=normal_tag or None,
        anomalous_tags=anomalous_tag or None,
        mask_classes=[] if no_mask else (mask_class or None),
    )
    if not wait:
        if json_output:
            print_json(created.model_dump(mode="json", exclude_none=True))
        else:
            print_table(
                [{"id": created.id, "status": created.status, "images": _images(created)}],
                title="Evaluation started",
            )
            err_console.print(
                f"[dim]Follow the evaluation: pictograph models evaluation {created.id} --wait[/dim]",
                soft_wrap=True,
            )
        return
    ev = _wait_for_evaluation(client, created.id, timeout=timeout, poll_interval=poll_interval)
    _emit_evaluation(ev, json_output)


@app.command(
    "evaluate-options",
    help="The GPUs an evaluation runs on (each with the memory and the price of an hour) and the "
    "precisions of the model's TensorRT engine: --gpu and --precision on evaluate.",
)
def evaluate_options(
    json_output: Annotated[bool, typer.Option("--json")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    offer = client.model_evaluations.compute_options()
    if json_output:
        print_json(offer.model_dump(mode="json"))
        return
    print_table(
        [
            {
                "gpu": g.gpu,
                "label": g.label,
                "vram": f"{g.vram_gb} GB" if g.vram_gb else "",
                "cost_per_hour_micro_usd": g.cost_per_hour_micro_usd,
                "default": "yes" if g.gpu == offer.default.gpu else "",
            }
            for g in offer.gpus
        ],
        title="GPUs (--gpu on evaluate)",
    )
    print_table(
        [
            {
                "precision": pr.precision,
                "label": pr.label,
                "default": "yes" if pr.precision == offer.default.precision else "",
                "description": pr.description,
            }
            for pr in offer.precisions
        ],
        title="Precisions (--precision on evaluate)",
    )


@app.command(
    "evaluations",
    help="List your organization's model evaluations, newest first. Name a model, "
    "--dataset, or both to narrow the list.",
)
def list_evaluations(
    model: Annotated[
        str | None, typer.Argument(help="Only this model's evaluations (name or UUID).")
    ] = None,
    dataset: Annotated[
        str | None,
        typer.Option("--dataset", help="Only evaluations against this dataset's exports."),
    ] = None,
    limit: Annotated[
        int,
        typer.Option(
            "--limit", "-n", min=1, help="How many to return (pages through the API as needed)."
        ),
    ] = 50,
    json_output: Annotated[bool, typer.Option("--json")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    pager = client.model_evaluations.iter(model=model, dataset=dataset, page_size=min(limit, 100))
    evaluations = list(itertools.islice(pager, limit))
    if json_output:
        print_json([e.model_dump(mode="json", exclude_none=True) for e in evaluations])
        return
    rows = []
    for e in evaluations:
        label, value = _headline(e)
        rows.append(
            {
                "id": e.id,
                "status": e.status,
                "model_id": e.model_id,
                "score": f"{label} {_num(value)}" if value is not None else None,
                "images": _images(e),
                "created": e.created_at.isoformat(timespec="seconds") if e.created_at else None,
            }
        )
    print_table(rows, title=f"Model evaluations ({len(rows)})")


@app.command(
    "evaluation",
    help="Show one model evaluation: status and metrics, overall and per class. "
    "--wait blocks until the evaluation finishes; --report writes the full report as JSON; --cancel "
    "stops a pending or running one.",
)
def show_evaluation(
    evaluation_id: Annotated[
        str,
        typer.Argument(help="Evaluation id, from `models evaluate` or `models evaluations`."),
    ],
    wait: _WaitOption = False,
    timeout: _TimeoutOption = _EVAL_TIMEOUT,
    poll_interval: _PollOption = _EVAL_POLL_INTERVAL,
    report: Annotated[
        Path | None,
        typer.Option(
            "--report",
            help="Write the finished evaluation's full report to this JSON file: every "
            "metric, the PR curves, the confusion matrix and the best and worst images "
            "(the app's Download JSON). The HTML report is made in the app.",
        ),
    ] = None,
    cancel: Annotated[
        bool, typer.Option("--cancel", help="Cancel a pending or running evaluation.")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    if cancel and (wait or report is not None):
        raise typer.BadParameter(
            "cannot be combined with --wait or --report", param_hint="--cancel"
        )
    if report is not None and report.suffix.lower() in _NOT_JSON_REPORT:
        raise typer.BadParameter(
            "the CLI writes the JSON report (name the file .json); the HTML report is "
            "made in the app, from the evaluation's Report button",
            param_hint="--report",
        )
    client = get_client(api_key)
    if cancel:
        _emit_evaluation(client.model_evaluations.cancel(evaluation_id), json_output)
        return
    if wait:
        ev = _wait_for_evaluation(
            client, evaluation_id, timeout=timeout, poll_interval=poll_interval
        )
    else:
        ev = client.model_evaluations.get(evaluation_id)
    if report is None:
        _emit_evaluation(ev, json_output)
        return
    if ev.status != "completed":
        # The API answers 409 here; say what to do next instead.
        running = ev.status not in ("failed", "cancelled")
        why = (
            f"is still {ev.status} ({ev.progress}%). Add --wait to write the report once the evaluation ends."
            if running
            else f"ended {ev.status}, so it has no report."
        )
        raise CliError(
            f"Evaluation {ev.id} {why}",
            exit_code=ExitCode.CONFLICT,
            code="evaluation_not_finished" if running else "evaluation_has_no_report",
            details={"id": ev.id, "status": ev.status},
        )
    data = client.model_evaluations.report(ev.id)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(data, indent=2) + "\n")
    print_json(
        {
            "evaluation_id": ev.id,
            "report_path": str(report),
            "size_bytes": report.stat().st_size,
            "schema_version": data.get("schema_version"),
        }
    )


# ───────────── versions, the pin, and the file manifest ─────────────


def _version_label(v: ModelVersionEntry) -> str:
    if v.version_label:
        return v.version_label
    return f"v{v.version_number}" if v.version_number is not None else v.version_id


def _pick_version(versions: list[ModelVersionEntry], wanted: str, model: str) -> ModelVersionEntry:
    """The version ``wanted`` names: its id, its label (``2.0.0``) or its number (``2``)."""
    key = wanted.strip()
    number = key[1:] if key[:1] in ("v", "V") and key[1:].isdigit() else key
    for v in versions:
        if key in (v.version_id, v.version_label) or (
            number.isdigit() and v.version_number == int(number)
        ):
            return v
    known = ", ".join(_version_label(v) for v in versions) or "none"
    raise CliError(
        f"Model {model!r} has no version {wanted!r} (versions: {known}).",
        exit_code=ExitCode.NOT_FOUND,
        code="version_not_found",
        fix=f"List the versions with `pictograph models versions {_quoted_arg(model)}`.",
    )


def _quoted_arg(value: str) -> str:
    return f"'{value}'" if any(c.isspace() for c in value) else value


def _size(n: int | None) -> str | None:
    if n is None:
        return None
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024  # type: ignore[assignment]
    return None


@app.command(
    "versions",
    help="List a model's versions: label, status, precision, architecture, headline "
    "metric, and which one is current (what downloads, deployments and auto-annotate use).",
)
def model_versions(
    model: Annotated[str, typer.Argument(help="Model name (org-unique) or UUID.")],
    json_output: Annotated[bool, typer.Option("--json", help="Print the payload as JSON.")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    payload = client.models.versions(model)
    if json_output:
        print_json(payload.model_dump(mode="json", exclude_none=True))
        return
    rows = []
    for v in payload.versions:
        label, value = _version_metric(v.metrics)
        rows.append(
            {
                "version": _version_label(v),
                "status": v.status,
                "precision": v.precision,
                "architecture": v.architecture,
                "metric": f"{label} {_num(value)}" if value is not None else None,
                "current": v.is_current,
                "latest": v.is_latest,
                "created": v.created_at.date().isoformat() if v.created_at else None,
                "id": v.version_id,
            }
        )
    pin = "pinned" if payload.pinned_version_id else "follows the newest ready version"
    print_table(rows, title=f"Versions of {model} ({len(rows)}; {pin})")


def _version_metric(metrics: dict[str, Any]) -> tuple[str, float | None]:
    """The headline metric a version's training recorded (``headline_metric`` /
    ``headline_value``, which training writes for every pipeline), else the first of
    the usual keys an older run carries, else what its training measured: an anomaly
    model's run measures no AUROC (its evaluation writes the headline), so until then
    its final loss (EfficientAD) or memory bank (PatchCore, a count: shown whole)."""
    name, value = metrics.get("headline_metric"), metrics.get("headline_value")
    if isinstance(name, str) and isinstance(value, int | float):
        return name, float(value)
    for key in ("mAP", "mAP50", "miou", "accuracy", "oks", "f1"):
        found = metrics.get(key)
        if isinstance(found, int | float):
            return key, float(found)
    for key in ("final_loss", "memory_bank_size", "normalized_score_p95"):
        found = metrics.get(key)
        if isinstance(found, int | float) and not isinstance(found, bool):
            return key, found
    return "", None


@app.command(
    "set-version",
    help="Pin the version a model serves everywhere (downloads, deployments, auto-annotate): "
    "promote a new one or roll back. The pin survives later trainings. --clear follows the "
    "newest ready version again. Admin role.",
)
def set_model_version(
    model: Annotated[str, typer.Argument(help="Model name (org-unique) or UUID.")],
    version: Annotated[
        str | None,
        typer.Argument(help="The version, by label (2.0.0), number (2 or v2) or id."),
    ] = None,
    clear: Annotated[
        bool, typer.Option("--clear", help="Remove the pin: follow the newest ready version.")
    ] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    if (version is None) == (not clear):
        raise typer.BadParameter("give a VERSION, or --clear (not both).", param_hint="VERSION")
    client = get_client(api_key)
    version_id: str | None = None
    if version is not None:
        version_id = _pick_version(
            client.models.versions(model).versions, version, model
        ).version_id
    payload = client.models.set_current_version(model, version=version_id)
    current = next((v for v in payload.versions if v.is_current), None)
    print_json(
        {
            "model": model,
            "current_version": _version_label(current) if current else None,
            "current_version_id": payload.current_version_id,
            "pinned": payload.pinned_version_id is not None,
        }
    )


@app.command(
    "files",
    help="List a model version's downloadable files: weights (ONNX, PyTorch, safetensors, "
    "ExecuTorch, TensorRT; fp32 / fp16), config.json, README.md and LICENSE.md.",
)
def model_files(
    model: Annotated[str, typer.Argument(help="Model name (org-unique) or UUID.")],
    version: Annotated[
        str | None,
        typer.Option(
            "--version", help="Which version (label, number or id); the current one by default."
        ),
    ] = None,
    all_versions: Annotated[
        bool, typer.Option("--all-versions", help="Every version's files.")
    ] = False,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the manifest as JSON.")
    ] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    if version is not None and all_versions:
        raise typer.BadParameter(
            "give --version or --all-versions, not both.", param_hint="--version"
        )
    client = get_client(api_key)
    manifest = client.models.files(model)
    labels = {v.version_id: _version_label(v) for v in manifest.versions}
    if all_versions:
        files = manifest.files
    else:
        chosen: ModelVersionEntry | None
        if version is not None:
            chosen = _pick_version(manifest.versions, version, model)
        else:
            chosen = next(
                (v for v in manifest.versions if v.is_current),
                manifest.versions[0] if manifest.versions else None,
            )
        files = [
            f for f in manifest.files if chosen is not None and f.version_id == chosen.version_id
        ]
    if json_output:
        print_json([f.model_dump(mode="json", exclude_none=True) for f in files])
        return
    rows = [
        {
            "name": f.name,
            "version": labels.get(f.version_id, f.version_id),
            "format": f.format,
            "runtime": f.runtime,
            "precision": f.precision,
            "target": f.target_key,
            "size": _size(f.size_bytes),
            "stale": f.stale,
        }
        for f in files
    ]
    print_table(rows, title=f"Files of {model} ({len(rows)})")
    if any(f.stale for f in files):
        err_console.print(
            "[dim]A stale TensorRT engine will not load on the current runtime; a stale "
            ".pte still loads.[/dim]",
            soft_wrap=True,
        )


@app.command(
    "download-file",
    help="Download one file of a model's manifest by name (see pictograph models "
    "files): weights of any format, config.json, README.md or LICENSE.md.",
)
def download_model_file(
    model: Annotated[str, typer.Argument(help="Model name (org-unique) or UUID.")],
    filename: Annotated[str, typer.Argument(help="The file's name, from models files.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Where to write the file.")],
    version: Annotated[
        str | None,
        typer.Option("--version", help="Which version (label, number or id); the current one."),
    ] = None,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    version_ref: str | None = None
    if version is not None:
        version_ref = _pick_version(
            client.models.versions(model).versions, version, model
        ).version_id
    output.parent.mkdir(parents=True, exist_ok=True)
    path = client.models.download_file(
        model, filename=filename, version=version_ref, output_path=output
    )
    print_json(
        {
            "model": model,
            "file": filename,
            "output_path": str(path),
            "size_bytes": path.stat().st_size if path.is_file() else None,
        }
    )


def _print_anomaly(
    label: str | None,
    score: float | None,
    anomalous: bool | None,
    regions: list[tuple[str, float]],
) -> None:
    """An anomaly model's answer: the image's label, normalized score and decision, then its
    anomalous regions (each at its highest score) - none on an image labelled normal."""
    print_table(
        [
            {
                "label": label if label is not None else "-",
                "score": round(score, 4) if score is not None else "-",
                "anomalous": "-" if anomalous is None else ("yes" if anomalous else "no"),
            }
        ],
        title="anomaly_detection",
    )
    if regions:
        print_table(
            [{"name": name, "type": "polygon", "peak": peak} for name, peak in regions],
            title=f"{len(regions)} anomalous region(s)",
        )
