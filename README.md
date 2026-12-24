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

Five ways in. Same API underneath, so you can move between them.

| | |
|---|---|
| **Agents (MCP)** | `claude mcp add pictograph -- pictograph mcp`, or Cursor, Codex, VS Code · [guide](https://pictograph.io/docs/agents/mcp) |
| **Python** | `pip install pictograph`, this repo |
| **CLI** | `pip install "pictograph[cli]"` · [reference](https://pictograph.io/docs/cli) |
| **REST** | Any language, `X-API-Key` header · [reference](https://pictograph.io/docs/api-reference) |
| **Claude Code** | `/plugin install pictograph --marketplace pictograph-io/pictograph-sdk` · [guide](https://pictograph.io/docs/agents) |

<!-- mcp-name: io.github.pictograph-io/pictograph -->

## Eyes for your agent

`pictograph mcp` is an MCP server that watches a webcam, a video or an `rtsp://` camera with a model
running on your own device. It follows every frame, not snapshots: it tells your agent what came into
view, what crossed a line and how long it stayed, and shows it any moment. An agent that takes MCP events
is woken when something happens. Watching is free, and the video stays on the device.

```bash
pip install "pictograph[mcp]"
pictograph login
claude mcp add pictograph -- pictograph mcp    # Codex, Cursor, VS Code: `pictograph mcp` prints how
```

Then ask: *"Watch my camera and tell me when someone comes in."* The agent reads what happens as
short lines, and looks before it concludes:

```text
@4.1 + person#18 F5 .8
@4.9 > car#12 line.gate in
@12.0 S car:5[F3,G3,H4,E7,F7] person:1[F5] line.gate:2in/0out
```

It also makes the models: it labels your images with SAM3, trains, tests and deploys. A step that
costs money says its price and asks you first. Works with Claude Code, Cursor, Codex, VS Code and Gemini CLI.

[![pictograph MCP server](https://glama.ai/mcp/servers/pictograph-io/pictograph-sdk/badges/score.svg)](https://glama.ai/mcp/servers/pictograph-io/pictograph-sdk)

Its tools, one by one, are on [its Glama page](https://glama.ai/mcp/servers/pictograph-io/pictograph-sdk).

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
export, see what went into it, then train that.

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

Every method has an async twin with the same signature, except four that work on your machine:
`images.augment`, `images.tile`, `datasets.as_pytorch` and `models.load`.

```python
import asyncio
from pictograph import AsyncClient

async def main() -> None:
    async with AsyncClient() as client:
        datasets = await client.datasets.list(limit=5)
        print([d.name for d in datasets])

asyncio.run(main())
```

## Run it on your own camera, offline

```bash
pip install "pictograph[cli]"
pictograph local models add pictograph-research/PG-Persons-M    # a public model, or one you trained
pictograph local deployments create PG-Persons-M --name door
pictograph local deployments run door --source rtsp://user:password@10.0.0.20/live
```

It runs on macOS + Apple silicon (Core ML, on the Neural Engine) or Linux + CUDA (TensorRT), with no
compute charge and no network. `pictograph local ui` does the same on a page, and builds workflows that
track, count and time what the model finds. [Pictograph local](https://pictograph.io/docs/pictograph-local)

| Guide | |
|---|---|
| [Find defects](https://pictograph.io/docs/guides/find-defects) | Train on photos of good parts only (PatchCore, EfficientAD), then inspect live |
| [Count line crossings](https://pictograph.io/docs/guides/count-line-crossings) | People or vehicles, each way, and how long they stay |
| [Your model in Frigate](https://pictograph.io/docs/guides/frigate) | Your own classes with YOLOX or RF-DETR, and the fix for wrong RF-DETR labels |

## Deploy, then stream live video

Deploy a trained model on a GPU, then send it single images or a live stream. An RTSP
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

See [deployments](https://pictograph.io/docs/deployments) and [streams](https://pictograph.io/docs/streams).

## Run models on your own hardware

```python
from pictograph import get_model

model  = get_model(name="signs-detector", task="object_detection")
result = model.predict(image="test.jpg")
```

Weights download and cache on first use. ONNX, PyTorch, ExecuTorch and TensorRT
are supported targets. Predictions run on your machine and report nothing: the SDK turns
off ONNX Runtime's default telemetry to Microsoft. See [local inference](https://pictograph.io/docs/local-inference).

## Agents

**Claude Code:** install the CLI, then the plugin. In Claude Code:

```text
/plugin install pictograph --marketplace pictograph-io/pictograph-sdk
```

Paste your API key when it asks. Claude Code keeps it in your system's credential store and
hands it to the `pictograph` commands it runs (`pip install "pictograph[cli]"`). The plugin may
run `pictograph` commands and read files without asking; anything else still asks. It sends data
only to Pictograph ([what goes where](https://github.com/pictograph-io/pictograph-sdk/blob/main/claude-plugin/README.md)). On Claude Code older than
2.1.275, run `/plugin marketplace add pictograph-io/pictograph-sdk`, then
`/plugin install pictograph@pictograph`.

Without the plugin, `pictograph agents install-skill` copies the same skill into
`~/.claude/skills/` (`--target claude-ai` zips it for claude.ai).

**Your own agent:** the tool registry, with Claude and OpenAI adapters
(`pip install "pictograph[agents]"`):

```python
from pictograph.agents import Toolkit

tools = Toolkit(client).as_anthropic_tools()   # or .as_openai_tools()
```

## Offline utilities

No network needed, so an existing local dataset can be brought into typed models
before uploading anything.

| | |
|---|---|
| `pictograph.formats` | Read and write COCO, YOLO, Pascal VOC |
| `pictograph.metrics` | Score detections against ground truth by IoU |
| `pictograph.augment` | Transform images, remapping annotation geometry with them |
| `pictograph.tile` | Slice images into a grid, clipping annotations per tile |

## Documentation

Full reference at [pictograph.io/docs](https://pictograph.io/docs).

[Quick start](https://pictograph.io/docs/quick-start) ·
[Installation](https://pictograph.io/docs/installation) ·
[Authentication](https://pictograph.io/docs/authentication) ·
[API reference](https://pictograph.io/docs/api-reference) ·
[CLI](https://pictograph.io/docs/cli) ·
[Agents](https://pictograph.io/docs/agents) ·
[Annotation format](https://pictograph.io/docs/annotation-format) ·
[Auto-annotation](https://pictograph.io/docs/api-reference/auto-annotate) ·
[Local inference](https://pictograph.io/docs/local-inference) ·
[Deployments](https://pictograph.io/docs/deployments) ·
[Streams](https://pictograph.io/docs/streams) ·
[Export conversion](https://pictograph.io/docs/export-conversion) ·
[Async client](https://pictograph.io/docs/async-client) ·
[Error handling](https://pictograph.io/docs/error-handling) ·
[Rate limits](https://pictograph.io/docs/rate-limits)

Requires Python 3.10 or newer. Extras: `[cli]`, `[agents]`, `[inference]`,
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
