# Training

Training reads a **completed export** of a dataset and produces a model you can
download, deploy, or run locally. Pick the pipeline by what the user wants to
predict.

## Pipelines

| `pipeline` | Predicts | Trains on | Use when |
|---|---|---|---|
| `kestrl_detection` | boxes | `bbox`, `polygon` | **the first choice for boxes**: Pictograph's own network, more accurate than RF-DETR at about its speed |
| `kestrl_segmentation` | per-instance masks | `polygon` | **the first choice for masks**: you need each object outlined separately |
| `rfdetr_detection`, `rfdetr_segmentation` | boxes, per-instance masks | as KESTRL's | speed in a browser counts more than accuracy |
| `yolox` | boxes | `bbox`, `polygon` | fast detection, tight edge budget |
| `semantic_segmentation` | per-pixel class map | `polygon` | regions, not objects - no instance identity |
| `classification` | one label per image | image tags | whole-image labels, no geometry |
| `rfdetr_keypoint` | points grouped per object | `keypoint` + `instance_id` | pose, landmarks |
| `patchcore` | normal or anomalous, and where | images tagged `config`'s `normal_tag` | finding defects with no defect labeled; trains in a minute or two |
| `efficientad` | normal or anomalous, and where | images tagged `config`'s `normal_tag` | the same, faster at inference; trains in about 40 minutes |
| `parseq` | the text in the image | images with a caption | plates, serial numbers, labels: one line of text in a tight crop; trains in a few minutes |

`rfdetr_keypoint` is query-based and top-down: the `instance_id` grouping **is** the
supervision signal. Keypoints with no `instance_id` cannot teach multi-instance
pose. See `references/annotations.md`.

A KESTRL model runs in a cloud deployment, in a browser, on an iPhone, in Pictograph local and from its `.onnx` file.

Each pipeline maps to one inference task, which is what `get_model(task=...)`
expects: `yolox` / `rfdetr_detection` / `kestrl_detection` → `object_detection`;
`rfdetr_segmentation` / `kestrl_segmentation` → `instance_segmentation`; `rfdetr_keypoint` → `keypoint_detection`;
`semantic_segmentation` and `classification` are the tasks' own names;
`patchcore` / `efficientad` → `anomaly_detection`; `parseq` → `text_recognition`.

An anomaly model learns only what normal looks like. Tag the good images, then name the tag:

```python
run = client.training.create(
    dataset="capsules",
    export="v1",
    pipeline_type="patchcore",
    name="capsule-check",
    config={"normal_tag": "good", "anomaly_label": "defect"},
)
```

Its result has `score`, `is_anomalous` and the outlined regions. The docs' "Find defects" guide walks
the whole path, from photos to a live camera.

A text recognition model learns to read from images' captions, one line of text an image. It has no classes, so name none.
Write the captions first, then export and train:

```python
client.images.bulk_caption(
    dataset="plates",
    captions={
        "/a.jpg": "KA 05 MN 8812",
        "/b.jpg": "BJ 44 KLM",
    },
)
client.exports.create(
    dataset="plates",
    name="v1",
    format="pictograph",
    include_images=True,
    wait=True,
)
run = client.training.create(
    dataset="plates",
    export="v1",
    pipeline_type="parseq",
    name="plate-reader",
    config={"model_size": "small"},
)
```

The images are crops of the text itself, not whole scenes: a plate, not a car. The model reads the characters its captions
use, digits and capitals always as whole sets, and texts up to `config`'s `max_characters` (from the captions by default).

## End to end

```python
# A training run is always ON AN EXPORT. Restricting classes is a property of
# the export, so it is chosen here rather than at train time.
client.exports.create(
    dataset="road-signs",
    name="road-signs-2026-07",
    format="pictograph",
    include_images=True,
    class_filter=["stop_sign", "yield"],
    wait=True,
)

run = client.training.create(
    dataset="road-signs",
    export="road-signs-2026-07",
    pipeline_type="yolox",
    name="road-signs-detector",
    wait=True,
    timeout=7200.0,
)
print(run.status, run.metrics)
if run.model_id:
    client.models.download(
        model=run.model_id,
        output_path="./yolox.onnx",
    )
```

The export is its own explicit step. `client.training.create` never mints one for
you, so an export that came out empty is caught before a GPU is billed. Pass
`status_filter="complete"` on the export when only images marked finished should
be trained on.

Kick off and walk away:

```python
run = client.training.create(
    dataset="road-signs",
    export="road-signs-2026-07",
    pipeline_type="yolox",
    name="road-signs-detector",
    wait=False,
)

# later, or in another process
run = client.training.get(
    run=run.id,
)
print(run.status, run.progress, run.current_epoch, "/", run.total_epochs)
if run.status == "completed":
    model = client.models.get(
        model=run.model_id,
    )
```

`client.training.cancel(run_id=run.id)` stops an in-flight run.

## Starting from an export you already have

```python
run = client.training.create(
    dataset="road-signs",
    export="my-export",
    pipeline_type="yolox",
    name="road-signs-v2",
)
```

The export must already be in `completed` status.

## GPU selection

`gpu_type` is `auto` unless you name one: the cheapest tier the run's planned peak
memory fits - estimated from the platform's measured runs and the export's most crowded
image - which is also the cheapest run (a faster tier never saves its price in time). The
decision is recorded on the run's `config`. `pictograph train quote` shows the tier it
picks, each tier's cost and what each is planned to need (`planned_mib`). Name `a10g`,
`a100` or `h100` only to choose a tier yourself: one the run does not fit may run out of
memory.

Training runs on one GPU, always (multi-GPU training was removed in 1.69.106).

Training is charged for the GPU time used: on success, or on a cancel after the first
epoch (which keeps a model of the epochs done). A failed run is free. Quote a run before
you start it: `client.training.quote(...)` (CLI `pictograph train quote`) takes
`create`'s arguments, runs the checks `create` runs (so it raises what `create` would),
and returns the tier the run would use, what `auto` picks, whether the config fits each
tier and its price per minute, how much of each class the export can train on
(`class_support`), the estimate the app shows (`estimate.minutes`, the `low_minutes` to
`high_minutes` most runs like it take, and `estimate.total_micro_usd`: made from the export's
images - how many train and validate, their native size, their annotations - and the run's
settings, fit to the platform's runs), `can_start` and `blocking`. It writes nothing and
charges nothing.
`client.credits.estimate("training_a10g", quantity=<minutes>)` prices any number of
minutes on one tier.

## Configuration

Leave `config` out unless the user asks for a setting. Each pipeline and each model
size has its own defaults, tuned on benchmark datasets and the same ones the app's form
opens with (the docs' training guide lists them). A setting you name is used as you name
it; the others stay at the defaults of the model you chose. Common keys:

| Key | Notes |
|---|---|
| `model_size` | RF-DETR, KESTRL, YOLOX, EfficientAD and PARSeq: which size. |
| `architecture` | `classification`, `semantic_segmentation` and `patchcore`: which network, such as `resnet50` or `Segformer`. `semantic_segmentation` takes an `encoder` too. |
| `epochs` | Number of passes over the data (`max_steps` for EfficientAD). |
| `batch_size` | Lower it when memory is tight. |
| `learning_rate` | Every pipeline but PatchCore, which has no training loop. |
| `image_width`, `image_height` | The input size, in pixels. |
| `class_overrides` | `{source: target}` - train `bus` **as** `truck`, collapsing the model's class set. Stored annotations are never modified; every target must be a selected class. |

Unrecognized keys are ignored by the pipeline.

`config` also accepts a **path** to a JSON file - most usefully a `config.json`
downloaded from an earlier model with `client.models.download_file(...)`. That
closes the reproducibility loop: retrain with the exact settings that produced a
model.

### Class order is the class index

For every pipeline, a class's index in the configured class list is its index in
the trained model. `models.class_mapping` records the effective list. Do not
re-derive indices from a directory listing or an alphabetical sort - they will not
match.

For a segmentation model the order also decides overlaps: the later class is on top.
Pixels that two outlines share go to it, and an object lying wholly under later
classes is not trained. List a part after the thing it lies on: `["car", "plate"]`,
never `["plate", "car"]`. A run that lost objects this way says how many in
`run.metrics["covered_objects"]`.

### Precision

Models carry a `precision` of `fp32` (default) or `fp16`. fp16 halves the weights
while keeping fp32 inputs and outputs, so it drops into the same serving path.
Most pipelines support it; `rfdetr_keypoint` is fp32 only.

Precision affects which artifacts exist to download - see `references/inference.md`.

## Versions

Train into an **existing** model instead of creating a new one:

```python
run = client.training.create(
    dataset="road-signs",
    export="export-v2",
    pipeline_type="yolox",
    name="road-signs-v2",
    version_of="Road Sign Detector",
)
```

The target must be in your organization and share the task type. The new version
goes live unless the model is pinned.

```python
payload = client.models.versions(
    "Road Sign Detector",
)
for v in payload.versions:
    print(v.version_number, v.version_label, v.status, v.is_current, v.metrics)

older = next(v for v in payload.versions if v.version_label == "1.0.0")
client.models.set_current_version(
    "Road Sign Detector",
    version=older.id,
)
```

Pinning a version is how you roll back without retraining. Local inference caches
by model **and** version, so a rollback is picked up rather than served stale.

## Dataset size

There is no fixed image-count floor. Below three annotated images the split falls
back to training on everything; at three or more it guarantees at least one image
each in train and val. The real constraint is having enough annotated images for
the model to learn anything, plus enough credit to start.

Check what will actually train:

```python
ds = client.datasets.get(
    "road-signs",
)
print(ds.image_count, ds.completed_image_count)
```

## When a run fails

```python
run = client.training.get(
    run=run.id,
)
print(run.status, run.error_message)
```

| Symptom | Cause |
|---|---|
| `num_samples=0` | No annotated images survived the export - usually a `status_filter` that excluded everything, or annotations whose `name` is not a class on the dataset. |
| out-of-memory | Lower `batch_size` or `image_width` / `image_height`, or move up a GPU tier (or use `gpu_type="auto"`). |
| geometry mismatch | Polygon annotations sent to a box-only pipeline, or keypoints with no `instance_id` to `rfdetr_keypoint`. |
| `PaymentRequiredError` | Below the minimum spendable balance. Read `credit_cost` / `upgrade_url`. |
| `PollTimeoutError` | The wait elapsed; the run is still going. Re-poll with `client.training.get(run_id=...)`. |

## Evaluating a trained model

Score a model against a held-out export:

```python
evaluation = client.model_evaluations.evaluate(
    model.name,
    dataset="road-signs",
    export=holdout_export.name,
    iou_threshold=0.5,
    confidence_threshold=0.5,
)
```

`evaluate` blocks until the run finishes; `create` returns immediately and you poll
with `get` / `wait_for_completion`. The result carries per-class metrics, a
confusion matrix, confidence buckets and the worst-performing images - the input to
deciding whether to relabel or retrain.

It runs on the model's TensorRT engine - the one a deployment of it serves - at
`precision="fp32"` (default) or `"fp16"`, on `gpu="t4"` (default) or `"l4"`
(`client.model_evaluations.compute_options()` prices each), billed by the GPU time a
completed run takes. A model's first evaluation on a GPU at a precision builds that
engine first (not billed): the evaluation stays `pending` meanwhile and its
`engine_build` says so.

From the CLI:

```bash
pictograph models evaluate signs-detector --dataset road-signs --export holdout --wait
pictograph models evaluate signs-detector --dataset road-signs --export holdout --precision fp16 --gpu l4
pictograph models evaluate-options                     # the GPUs (priced) and precisions
pictograph models evaluations signs-detector
pictograph models evaluation <evaluation-id> --report evaluation.json
```

Without `--wait`, `evaluate` prints the evaluation's id at once;
`pictograph models evaluation <id> --wait` waits for it later. Score on an export
the model did not train on.

## CLI

`train start` takes the dataset AND the completed export to train on, in that
order - the same two-step the SDK enforces.

```bash
pictograph exports create road-signs --name road-signs-2026-07 --include-images
pictograph train quote road-signs road-signs-2026-07 --pipeline yolox --gpu auto
pictograph train start road-signs road-signs-2026-07 --pipeline yolox --gpu auto
pictograph train start road-signs road-signs-2026-07 -p rfdetr_detection \
  --config '{"model_size": "nano"}' --no-wait   # or --config config.json
pictograph train status <run-id>
pictograph train wait <run-id>
pictograph train cancel <run-id>
pictograph models list --json
```
