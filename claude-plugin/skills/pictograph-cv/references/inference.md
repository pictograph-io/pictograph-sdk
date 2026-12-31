# Inference - running a trained model

Three places a Pictograph model runs. All three return the **same typed result
classes**, so code that consumes predictions never branches on where they came from.

| Where | Call | Needs |
|---|---|---|
| Edge - your machine | `get_model` / `load_model` | `pip install "pictograph[inference]"` |
| Remote - a deployed endpoint | `DeploymentClient(...).infer()` | the endpoint URL + its `pk_deploy_` token |
| Remote - one-off, no deployment | `client.models.predict(...)` | an API key; spends compute credit |

## The seven tasks

One model class and one result class per task. `task=` narrows the return type at
the call site, and it is **verified** against the model's real task - a mismatch
raises rather than handing back a class whose `predict` returns another shape.

| `task=` | Model class | Result class | `predictions` are |
|---|---|---|---|
| `object_detection` | `DetectionModel` | `DetectionResult` | `BBoxAnnotation` |
| `instance_segmentation` | `InstanceSegmentationModel` | `InstanceSegmentationResult` | `PolygonAnnotation \| BBoxAnnotation` |
| `semantic_segmentation` | `SemanticSegmentationModel` | `SemanticSegmentationResult` | `PolygonAnnotation` |
| `keypoint_detection` | `KeypointModel` | `KeypointResult` | `KeypointAnnotation` |
| `classification` | `ClassificationModel` | `ClassificationResult` | - see `.classes` |
| `anomaly_detection` | `AnomalyModel` | `AnomalyResult` | `PolygonAnnotation`, the regions; see `.is_anomalous` |
| `text_recognition` | `TextRecognitionModel` | `TextRecognitionResult` | - see `.text` |

Omit `task=` and you get the `AnyModel` / `AnyResult` union, which narrows with
`isinstance` or by matching on `result.model_type`.

Per-task extras:

- `InstanceSegmentationResult.polygons` - only the instances whose mask
  polygonized. The union exists because a mask that is empty or below the area
  floor degrades to its box; both carry `bounding_box`, so a box-only consumer can
  ignore the distinction.
- `KeypointResult.points` - every predicted point, flat.
  `KeypointResult.instances` - the same points grouped into objects by
  `instance_id`, ordered ascending, with unassociated points as their own
  single-element groups sorted last.
- `ClassificationResult.classes` - ranked, highest first, never empty.
  `.top` is therefore non-optional. `.tags` is just the names.
- `AnomalyResult.score` and `.is_anomalous` - the image's own answer; its regions are the `predictions`.
- `TextRecognitionResult.text` and `.confidence` - what the image says and how sure the model is of all of it;
  `.characters` holds each character with its own confidence. An image without text gives `""`.

Every result also carries provenance: `backend`, `device`, `providers`,
`inference_ms`.

## Edge - by name

```python
from pictograph import get_model, DetectionModel, DetectionResult

model: DetectionModel = get_model("Shelf Detector", task="object_detection")
result: DetectionResult = model.predict(
    "photo.jpg",
)

for p in result.predictions:
    print(p.name, round(p.confidence, 2), p.bounding_box)

model.close()
```

Weights download and cache on first use (`~/.pictograph/models`, or the
`PICTOGRAPH_CACHE_DIR` directory). The cache key includes the model's current version, so a
retrained model is re-fetched rather than served stale.

`predict` accepts a file path, an `http(s)` URL, raw bytes, a PIL image, or a
decoded **BGR** numpy array (`cv2.imread` order). `predict_batch(list)` returns one
result per image, in order.

Models are context managers, and should be closed - an ONNX session and a CUDA/MPS
allocator both hold memory the garbage collector will not promptly return:

```python
with get_model("Shelf Detector", task="object_detection") as model:
    results = model.predict_batch(
        ["a.jpg", "b.jpg"],
        confidence=0.4,
    )
```

## Edge - fully offline

`load_model` takes local files and makes no API call. Point it at the weights and
the `config.json` from the model's file bundle (`client.models.files(...)` lists
them; `client.models.download_file(...)` fetches one).

```python
from pictograph import load_model

model = load_model("shelf.onnx", "config.json", task="object_detection")
```

**`format=` defaults to the weights' own suffix**, so the call shape never changes:

```python
load_model("model.onnx", cfg, task="classification")  # ONNX Runtime
load_model("xnnpack-fp32.pte", cfg, task="classification")  # ExecuTorch
load_model("sm75-trt10.13.3.9-fp16.engine", cfg, task="classification")  # TensorRT
```

A `.pth` / `.safetensors` checkpoint is **not** an executable graph - it is rebuilt
from its training pipeline's own model definition, which needs the model record. So
`load_model` refuses it and points you at `get_model(name, format="safetensors")`.

## The five formats

The same trained weights are published in every executable form. You name the
**weights file**; the runtime that executes it follows from that and is never asked
for separately. Pick by what the hardware is; the model class and the result type do
not change.

| `format=` | File | Runtime | For |
|---|---|---|---|
| `pytorch` | `.pth` | PyTorch | the training checkpoint - fine-tuning, research |
| `safetensors` | `.safetensors` | PyTorch | the same `nn.Module` from the parity-gated container |
| `pte` | `.pte` | ExecuTorch | portable edge - phones, ARM boards, embedded CPU |
| `onnx` | `.onnx` | ONNX Runtime | the default; runs anywhere |
| `engine` | `.engine` | TensorRT | NVIDIA, lowest latency |

A KESTRL model runs from its `.onnx` file alone: no other format of it can be loaded or built yet.

```python
get_model("Detector", task="object_detection")  # onnx
get_model("Detector", task="object_detection", format="pte")
get_model("Detector", task="object_detection", format="engine")
get_model("Detector", task="object_detection", format="safetensors")
```

**A format the model does not publish is refused, never substituted** - the error
names the formats it does have. Not every version carries both native containers:
keypoint models trained before 2026-07-31 publish `safetensors` but no `.pth`.

Install the one you want:

```bash
pip install "pictograph[inference]"              # ONNX Runtime
pip install "pictograph[inference,torch]"        # + PyTorch
pip install "pictograph[inference,executorch]"   # + ExecuTorch
pip install "pictograph[inference,tensorrt]"     # + TensorRT (NVIDIA only)
```

`model.backend` reports which runtime actually ran it.

### A TensorRT `.engine` is not portable (important)

A plan is compiled for **one GPU architecture, one TensorRT version and one
precision**. Copying it to another machine fails at load. The loader checks before
deserializing and refuses with a message naming both the built-for target and your
device, rather than surfacing a raw crash.

Because of that, `format="engine"` defaults `target=` to **this machine's**
SM - fetching any other engine would be downloading a file that provably cannot run
here. Name it explicitly (`target="sm80"`, …) only when building for elsewhere.

A `.pte` **is** portable across devices for its lowering backend, which defaults to
`xnnpack` (portable CPU).

### `precision=` and `target=`

- `precision` is `"fp32"` or `"fp16"`. `pte` and `engine`
  artifacts are published per precision, so this selects which one to fetch. For
  `onnx` a precision differing from the model's own fetches a derived graph.
- The two native formats serve the version's checkpoint as-is. A checkpoint has no
  derived form, so asking for a precision it was not trained at raises rather than
  quietly handing back the other file.
- `target` is the GPU architecture for `engine`, and the lowering backend
  for `pte`. It does not apply to the other three.

### `device=` - the one hardware argument

`device=` picks the HARDWARE, on **both** loaders, with the same values and the same
meaning on every format:

| `device=` | means |
|---|---|
| `"auto"` (default) | the best hardware available for these weights |
| `"cpu"` | the CPU only - reproducible, instant to load, right for CI and parity work |
| `"cuda"` / `"cuda:1"` | an NVIDIA GPU; the index picks one on a multi-GPU box |
| `"mps"` | Apple's accelerator |

```python
get_model("Detector", task="object_detection", device="cuda")
load_model("weights.pth", cfg, task="classification", device="cuda:1")
load_model("model.onnx", cfg, task="classification", device="cpu")
```

**You never name an execution provider.** It is derived from `(device, format)`:
`mps` reaches torch's MPS backend for a `.pth` and CoreML for an `.onnx`; `cuda`
reaches TensorRT for an `.engine` and CUDA for an `.onnx`. A pairing that does not
exist - a `.engine` on the CPU, a `.pte` on CUDA - raises and names what that format
CAN run on.

**A device that cannot be honoured raises**, naming what IS available; it is never
silently downgraded to the CPU. `"auto"` is the exception and the only one: it never
promised particular hardware, so it degrades down the ladder and warns.

`model.device` reports what **ran**, which can be more specific than what you asked
for - `device="mps"` on an `.onnx` reports `"coreml"`, because that is the mechanism
that got you there. That is what tells you a CUDA request really landed on CUDA.

`PICTOGRAPH_INFERENCE_THREADS` caps the ONNX Runtime thread pool - set it in a
container, where the default sizes from host cores rather than the cgroup limit.

## Remote - a deployed endpoint

```python
from pictograph import DeploymentClient, DetectionResult

with DeploymentClient(
    "https://workflows.pictograph.io/us-east/<deployment-slug>/predict",
    "pk_deploy_...",
    task="object_detection",
) as dc:
    result: DetectionResult = dc.infer("photo.jpg")  # path | URL | bytes
    for p in result.predictions:
        print(p.name, round(p.confidence, 2), p.bounding_box)
```

`infer` returns the same typed result classes as a local model - it is not a
dict, and `result["predictions"]` is wrong. Use `infer_raw()` if you specifically
want the endpoint's untouched JSON body.

Per-call overrides: `confidence=`, `class_filter=[...]`, `top_k=`.

`task=` is checked against the `model_type` the endpoint reports on every response,
so pointing a detector client at a classifier endpoint raises instead of silently
producing an empty result.

What a remote result reports is what the endpoint reports: `backend` is
`"tensorrt"` (a deployment runs a TensorRT engine of the model), `device` is
`"cuda"` (or `"remote"` when the endpoint reports none - never a fabricated
`"cpu"`), and `inference_ms` is the engine's own time for the request. `providers`
is empty.

Errors map to the same typed hierarchy as `Client`, with the endpoint's own error
as `e.code`: `deployment_not_active` (`ConflictError`, 409) until the deployment is
active, `deployment_starting` (503) when a scaled-to-zero deployment's container did
not start in time, `overloaded` (503), `inference_timeout` (504). Inference is
side-effect-free, so a `429`, a `5xx` and a network blip are retried with backoff (a
`Retry-After` sets the wait); set `max_retries=0` for a latency-strict caller. A
scaled-to-zero deployment's first request waits while its container starts; the
default `timeout` (150 s) outlasts that.

### Standing one up

A deployment runs on a GPU - `t4` (16 GB), `l4` (24 GB) or `a100` (40 GB); there is
no CPU tier - on PRT, Pictograph's realtime engine: a TensorRT engine of the model,
built for that GPU at the deployment's `precision` (`"fp32"`, the default, serves the
model as trained; `"fp16"` is faster, accuracy-equivalent, not output-identical).

```python
quote = client.deployments.quote(
    gpu_type="t4",
    min_containers=0,
    max_containers=1,
)
print(quote.cost_per_hour_micro_usd, quote.billing_note)  # what it costs while it is up
created = client.deployments.create(
    "Shelf Detector",
    gpu_type="t4",
    precision="fp32",
)
print(created.auth_token)  # pk_deploy_..., shown once
deployment = client.deployments.wait_until_active(created.deployment)
```

`create` answers at once with `status` `"provisioning"`; the deployment turns
`"active"` when its server is up - about a minute when the model's engine is already
built for that GPU and precision, a few minutes for a model's first deployment there,
which builds it first (`deployment.engine_build` shows the build). `wait_until_active`
raises `ApiError` with `code` `job_failed` (its `error_message` says why) or
`job_cancelled` (paused or deleted while waiting), and `PollTimeoutError` when its
`timeout` runs out. The CLI waits with `--wait`:

```bash
pictograph deployments create "Shelf Detector" --gpu t4 --precision fp32 --wait
```

Manage deployments with `client.deployments` (`create`, `wait_until_active`,
`quote`, `pause`, `resume`, `update`, `list`). Deployments bill by uptime and by the data
their requests send through the endpoint (per GiB: `quote().transfer_per_gib_micro_usd`), not
per call: pause one to stop the meter, or scale to zero (`min_containers=0`) to bill only
while a container is up. A deployment has no request ceiling unless you set one
(`rate_limit_rpm`, requests a minute). `update` changes
`min_containers`, `max_containers`, `scaledown_window` or `rate_limit_rpm` (`0` removes it)
after it was created - only what you give it - and a live deployment takes a scaling change at
once, with no redeploy (`pictograph deployments update <name> --min-containers 0`).

### What it logged

Every frame, event, capture and stream status a deployment or a workflow runs is in its Live
log, read by name and filtered at the server:

```python
summary = client.deployments.logs_summary(
    deployment="Shelf Detector",
    since="1d",
    interval="1h",
)
for bucket in summary.buckets:  # every hour of the day, the empty ones too
    print(bucket.start, bucket.frames, bucket.classes)
print(summary.totals.events, summary.totals.triggers)

latest = client.deployments.logs(
    deployment="Shelf Detector",
    since="1h",
    order="newest",
    annotations=False,
)
for record in latest:  # newest first, each without its annotations
    print(record.time, record.kind, record.summary)
```

Count with `logs_summary` before reading records: it is one request, whatever the window.
`logs` reads every page for you as you loop (`live=True` gives records as they arrive), and
`annotations=False` makes its pages several times lighter when the counts and classes
(`record.summary`) are enough. `classes=`, `min_confidence=`, `kinds=`, `triggers=` and
`session=` narrow both at the server. `client.workflows.logs` and `logs_summary` read a
workflow's log the same way. In the CLI: `pictograph deployments logs <name> --since 1h --order
newest` and `pictograph deployments logs-summary <name> --since 1d`.

## Remote - one-off, no deployment

```python
result = client.models.predict(
    "Shelf Detector",
    image="photo.jpg",
    confidence=0.5,
)
print(result.model_type, result.annotations, result.tags)
```

This returns `ModelPredictResult` (raw annotation dicts plus `tags`), not one of
the typed classes - it is the convenience path for a single image when you
have neither a local runtime nor a deployment. It spends compute credit.

## Getting the files yourself

```python
manifest = client.models.files(
    "Shelf Detector",
)
for f in manifest.files:
    print(f.name, f.runtime, f.precision, f.target_key, f.size_bytes, f.stale)

client.models.download(
    "Shelf Detector",
    output_path="./model.onnx",
    format="onnx",
)
client.models.download_file(
    "Shelf Detector",
    filename="config.json",
    output_path="./config.json",
)
```

`format=` is `onnx` / `pytorch` / `safetensors` / `pte` / `engine`, with
`precision=` and `target=` as above. A file marked `stale` was built against an
older pinned toolchain: advisory for `.onnx` and `.pte` (they still load), but
**blocking** for `.engine`, which TensorRT refuses to deserialize across versions.

## CLI

```bash
pictograph models predict "Shelf Detector" photo.jpg --json    # local
pictograph models predict "Shelf Detector" photo.jpg --remote  # server-side
pictograph models predict "Shelf Detector" 'frames/*.jpg' https://example.com/a.jpg   # JSON Lines, one per image
cat photo.jpg | pictograph models predict "Shelf Detector" - --remote --json          # image bytes on stdin
pictograph models predict "Shelf Detector" --video aisle.mp4 --sample-fps 2          # a video's frames, one line each
pictograph models predict "Shelf Detector" --dataset shelves --directory /val --limit 100   # a dataset's images, read-only
pictograph models download "Shelf Detector" --output ./m.onnx
pictograph deployments predict <deployment-id> photo.jpg \
  --token pk_deploy_... --endpoint https://workflows.pictograph.io/us-east/<deployment-slug>/predict
```

An image argument is a file path, a glob (quote it: the CLI expands it), an
`http(s)` URL (fetched on this machine) or `-` for bytes on stdin. More than one
image, or `--jsonl`, prints one JSON object per line, `{"input", "result"}` or
`{"input", "error", "error_type", "error_code"}`, in the order given; one failure does
not stop the rest, and the exit code is 1 if any failed. An error that would fail every
remaining input the same way (a rejected key or role, no credit, hosted capacity spent for
the day) stops the batch, with a note on stderr, and exits with that error's own code
(2 key, 3 role or plan, 7 credit, 8 rate limit).

`--video` (a path, URL or `-`; repeat for several) decodes the video on this machine
(OpenCV, from `pictograph[inference]`) and runs every `round(fps / sample_fps)`-th frame -
the frames a workflow samples from the same file - adding `frame` and `t` (seconds) to
each line. `--dataset` (optionally `--directory /val`, exactly that folder) reads one of
your datasets' images and adds `image_id`; it writes nothing, and a dataset in cold
storage must be restored first. `--limit N` stops after N images or frames. A local
model receives each decoded frame (a BGR array) itself; a hosted model and a deployment
receive it as a JPEG. For a long video or a large dataset run locally: `--remote` spends
one hosted call per image from a capacity shared by every user each day.

## Workflows - write one without guessing

A workflow runs a graph of blocks (Source, Model, Filter, Track, Measure, Visualize,
Sink, ...) over a video, an image, a dataset or an export, on Pictograph. Write one from
a template, read each block's card, and check it before you save or run it:

```bash
pictograph workflows templates
pictograph workflows templates line_counter -o graph.json
pictograph workflows nodes measure
pictograph workflows validate --graph graph.json
pictograph workflows create "Door counter" --graph graph.json
pictograph workflows run "Door counter" --file entrance.mp4 --sample-fps 10
```

A template's graph lacks only what is yours to give: the model (its id, from
`pictograph models get <name>`) and the line or zone a Measure block counts (in pixels of
a frame of what it will run on). Its Source block holds no input: each run names its own
(`run --file`, `--dataset`, `--export`; in Python, `validate(graph, source=...)` checks a graph
against one). `nodes <block>` prints a
block's card: every setting, the values it may hold, what a run does without it, and the
rules the validator holds the block to. `validate` runs every check a run's start would -
the source, the models and the annotations sinks are looked up in your organization -
with nothing saved or started, and exits 6 with every issue on its block when the graph
would not run. `create --template <key>` makes a workflow straight from a template; `get`,
`create` and `update` print what a run of it would still be refused for (`validation`).

In Python:

```python
report = client.workflows.validate(
    graph=graph,
)
for issue in report.errors:
    print(issue.node_id, issue.message)
```
