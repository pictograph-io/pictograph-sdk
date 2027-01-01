<div align="center">

<img src="https://storage.googleapis.com/pictograph-assets/logos/FullLogo_Transparent_NoBuffer.png" alt="Pictograph" height="64">

<h3>Pictograph</h3>

<p><strong>Real-time vision tools for agents and developers.</strong></p>

<p>Label images with SAM3, train small task-specific models, and run them on live video:<br>on your own device, in the browser, or on a GPU endpoint.</p>

[![PyPI](https://img.shields.io/pypi/v/pictograph?color=3e62b0&label=pypi)](https://pypi.org/project/pictograph/)
[![Python](https://img.shields.io/pypi/pyversions/pictograph?color=3e62b0)](https://pypi.org/project/pictograph/)
[![License](https://img.shields.io/badge/license-MIT-3e62b0)](https://github.com/pictograph-io/pictograph-sdk/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-pictograph.io-3e62b0)](https://pictograph.io/docs)

<p>
<a href="https://pictograph.io/docs">Docs</a> ·
<a href="https://pictograph.io/docs/quick-start">Quick start</a> ·
<a href="https://pictograph.io/docs/api-reference">API reference</a> ·
<a href="https://app.pictograph.io">App</a>
</p>

</div>

---

Four ways in. Same API underneath, so you can move between them.

| | |
|---|---|
| **Agents (MCP)** | Claude Code, Codex, Antigravity CLI · [guide](https://pictograph.io/docs/agents/mcp) |
| **Python** | `pip install pictograph`, this repo |
| **CLI** | `pip install "pictograph[cli]"` · [reference](https://pictograph.io/docs/cli) |
| **REST** | Any language, `X-API-Key` header · [reference](https://pictograph.io/docs/api-reference) |

<!-- mcp-name: io.github.pictograph-io/pictograph -->

## For your agent

`pictograph mcp` is an MCP server for Claude Code, Codex and Antigravity CLI. Your agent labels images, trains a
model, runs it on images or live video, and is told when something happens on a camera.

```bash
pip install "pictograph[mcp]"
pictograph login

# Claude Code
claude plugin install pictograph --marketplace pictograph-io/pictograph-sdk

# Codex
codex plugin marketplace add pictograph-io/pictograph-sdk
codex plugin add pictograph@pictograph

# Antigravity CLI
agy plugin install https://github.com/pictograph-io/pictograph-sdk/tree/main/claude-plugin
```

Any other agent: `pictograph mcp` prints the entry for the agent's settings file.

Then ask: *"Watch my loading dock. Tell me when somebody stays in the red zone for more than 30 seconds."*
The agent picks the events that matter: a line crossed, one way or both; a zone entered or left; somebody
in a zone too long; the average stay there; how many are inside; or a picture every so often. Each time one
happens the agent gets the picture, what happened and what led up to it:

```text
Dwell in Red zone over 30 s, 14:03:22
person #41 has been in Red zone for 30 s.
[the picture, with person #41 marked]
Before that:
14:02:51 person #41 entered Red zone
14:03:05 person #40 crossed Door, out
In view now: person 2, forklift 1. Door: 12 in, 9 out. Red zone: 1 inside.
```

The model runs on your own device, free, and the video stays there. A step that costs money says its price
and asks you first. [Agent monitor](https://pictograph.io/docs/agents/monitor)

In Claude Code, the plugin can ask for your API key and keep the key in your system's credential store ([what goes where](https://github.com/pictograph-io/pictograph-sdk/blob/main/claude-plugin/README.md)).

[![pictograph MCP server](https://glama.ai/mcp/servers/pictograph-io/pictograph-sdk/badges/score.svg)](https://glama.ai/mcp/servers/pictograph-io/pictograph-sdk)

The tools, one by one, are on [the server's Glama page](https://glama.ai/mcp/servers/pictograph-io/pictograph-sdk).

## Quick start

```bash
pip install pictograph
```

Upload a directory, draft labels from a text prompt, review them, then export and train.

```python
from pictograph import AnnotateReport, Client, TrainingRun, UploadReport

client = Client()  # reads PICTOGRAPH_API_KEY

uploaded: UploadReport = client.images.upload_from_directory(
    dataset="road-signs",
    source_path="./road_signs",
)
print(f"{uploaded.images_uploaded} images uploaded")

labelled: AnnotateReport = client.auto_annotate.dataset(
    dataset="road-signs",
    classes=[("stop_sign", "bbox"), ("yield", "bbox")],
)
print(f"{labelled.annotations_added} annotations added")

# They are drafts: a person reviews them before you train. Start with the images
# whose drafts scored under 0.5 (the app's review stage approves an image or sends it back).
for image in client.images.list(
    dataset="road-signs",
    min_confidence_lt=0.5,
):
    print("review first:", image.filename)

client.exports.create(
    dataset="road-signs",
    name="road-signs-v1",
    format="pictograph",
    include_images=True,
    wait=True,
)

run: TrainingRun = client.training.create(
    dataset="road-signs",
    export="road-signs-v1",
    pipeline_type="yolox",
    name="road-signs-detector",
)
print("Trained model:", run.model_id or run.status)
```

A class is a `(name, output_type)` pair, where the output type is `bbox`,
`polygon` or `tag`, because auto-annotation has to know what shape to produce.
Training runs on an **export**, never on a dataset directly: you create the
export, see what went in, then train on that export.

The same thing from the shell:

```bash
pictograph login
pictograph images upload-directory road-signs ./road_signs
pictograph auto-annotate dataset road-signs --classes "stop_sign:bbox,yield:bbox"
pictograph images list road-signs --min-confidence-lt 0.5    # review the drafts that scored under 0.5
pictograph exports create road-signs --name road-signs-v1 -f pictograph --include-images
pictograph train start road-signs road-signs-v1 --pipeline yolox --gpu a10g --name road-signs-detector
pictograph models download "road-signs-detector" -o ./yolox.onnx
```

Or over REST:

```bash
curl -s https://api.pictograph.io/api/v1/developer/datasets/ \
  -H "X-API-Key: $PICTOGRAPH_API_KEY"
```

Resources are addressed by **name** everywhere: datasets, images by path, exports, models, deployments.
The only ids you meet are the image ids a list returns, which a few bulk calls take (`images.bulk_tag`,
`batch.delete`).

## Typed

Responses are Pydantic models. Failures are typed exceptions.

```python
from pictograph.exceptions import NotFoundError, PaymentRequiredError, RateLimitError

try:
    client.datasets.get(dataset="does-not-exist")
except NotFoundError:
    ...
```

Transient failures retry with backoff, and writes carry an idempotency key so a
retry cannot apply twice.

## Async

Every method has an async twin with the same signature, except two that work on your own device:
`datasets.as_pytorch` and `models.load`.

```python
import asyncio
from pictograph import AsyncClient

async def main() -> None:
    async with AsyncClient() as client:
        datasets = await client.datasets.list(limit=5)
        print([d.name for d in datasets])

asyncio.run(main())
```

## Run a model on your own camera, offline

```bash
pip install "pictograph[cli]"
pictograph local models add pictograph-research/PG-Persons-M    # a public model, or one you trained
pictograph local deployments create PG-Persons-M --name door
pictograph local deployments run door --source rtsp://user:password@10.0.0.20/live
```

The model runs on macOS + Apple silicon (Core ML, on the Neural Engine) or Linux + CUDA (TensorRT), with no
compute charge and no network. `pictograph local ui` does the same on a page, and builds workflows that
track, count and time what the model finds. [Pictograph local](https://pictograph.io/docs/pictograph-local)

| Guide | |
|---|---|
| [Find defects](https://pictograph.io/docs/guides/find-defects) | Train on photos of good parts only (PatchCore, EfficientAD), then inspect live |
| [Count line crossings](https://pictograph.io/docs/guides/count-line-crossings) | People or vehicles, each way, and how long they stay |

## Deploy, then stream live video

Deploy a trained model on a GPU, then send single images or a live stream. An RTSP
camera, a browser webcam (WebRTC) or a video file comes back as one result per frame.

```python
from pictograph import Client, CreatedDeployment, DetectionResult

client = Client()
created: CreatedDeployment = client.deployments.create(
    model="road-signs-detector",
    gpu_type="t4",
    precision="fp16",
)
deployment = client.deployments.wait_until_active(
    deployment=created.deployment,
)
infer = client.deployments.connect(
    deployment=deployment,
    api_key=created.auth_token,
    task="object_detection",
)

with infer.open_stream(source="rtsp://camera.example.com:554/live") as stream:
    for frame in stream.frames():
        result: DetectionResult = frame.result
        print(frame.index, [p.name for p in result.predictions])
```

```bash
pictograph deployments create "road-signs-detector" --gpu t4 --precision fp16 --wait
pictograph deployments stream road-signs-detector rtsp://camera.example.com:554/live --token pk_deploy_...
```

See [Deployments](https://pictograph.io/docs/deployments), and [Workflows](https://pictograph.io/docs/workflows) to track,
count and time what the model finds.

## Run models on your own hardware

```python
from pictograph import get_model

model  = get_model(name="signs-detector", task="object_detection")
result = model.predict(image="test.jpg")
```

Weights download and cache on first use. ONNX, PyTorch, ExecuTorch and TensorRT
are supported targets. Predictions run on your machine and report nothing: the SDK turns
off ONNX Runtime's default telemetry to Microsoft. See [local inference](https://pictograph.io/docs/local-inference).

## Score predictions offline

`pictograph.metrics` scores detections against ground truth by IoU, with no network:

```python
from pictograph.metrics import evaluate_detections

metrics = evaluate_detections(predictions_by_image, truth_by_image, iou_threshold=0.5)
```

## Documentation

Full reference at [pictograph.io/docs](https://pictograph.io/docs).

[Quick start](https://pictograph.io/docs/quick-start) ·
[Installation](https://pictograph.io/docs/installation) ·
[Authentication](https://pictograph.io/docs/authentication) ·
[Draft labels](https://pictograph.io/docs/guides/auto-annotate) ·
[Train](https://pictograph.io/docs/guides/train) ·
[Deployments](https://pictograph.io/docs/deployments) ·
[Workflows](https://pictograph.io/docs/workflows) ·
[Pictograph local](https://pictograph.io/docs/pictograph-local) ·
[Model files in Python](https://pictograph.io/docs/local-inference) ·
[Agents](https://pictograph.io/docs/agents/mcp) ·
[API reference](https://pictograph.io/docs/api-reference) ·
[CLI](https://pictograph.io/docs/cli) ·
[Annotation format](https://pictograph.io/docs/annotation-format) ·
[Errors](https://pictograph.io/docs/error-handling) ·
[Rate limits](https://pictograph.io/docs/rate-limits) ·
[Async client](https://pictograph.io/docs/async-client)

Requires Python 3.10 or newer. Extras: `[cli]`, `[mcp]`, `[inference]`,
`[executorch]`, `[tensorrt]`, `[torch]`, `[all]`.

## Contributing, security, license

[CONTRIBUTING.md](https://github.com/pictograph-io/pictograph-sdk/blob/main/CONTRIBUTING.md) has the development setup and the checks a
change must pass. Report vulnerabilities per [SECURITY.md](https://github.com/pictograph-io/pictograph-sdk/blob/main/SECURITY.md), not as a
public issue.

The SDK is MIT licensed, see [LICENSE](https://github.com/pictograph-io/pictograph-sdk/blob/main/LICENSE). Two model architectures are
vendored so local inference works without pulling their full training stacks;
both are Apache-2.0 and keep their own licence and attribution alongside the
code:

| Component | Upstream | Licence |
|---|---|---|
| `pictograph.inference._rfdetr` | [RF-DETR](https://github.com/roboflow/rf-detr) (Roboflow) | [Apache-2.0](https://github.com/pictograph-io/pictograph-sdk/blob/main/src/pictograph/inference/_rfdetr/LICENSE) · [NOTICE](https://github.com/pictograph-io/pictograph-sdk/blob/main/src/pictograph/inference/_rfdetr/NOTICE) |
| `pictograph.inference._yolox` | [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Megvii) | [Apache-2.0](https://github.com/pictograph-io/pictograph-sdk/blob/main/src/pictograph/inference/_yolox/LICENSE) · [NOTICE](https://github.com/pictograph-io/pictograph-sdk/blob/main/src/pictograph/inference/_yolox/NOTICE) |
