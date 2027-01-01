# Changelog

All notable changes to the Pictograph Python SDK are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses conservative [Semantic Versioning](https://semver.org/):
ordinary changes bump the **patch** version; a genuinely substantial new
capability bumps the **minor** version.

Each version's date is the day it reached PyPI, in Pacific time. A version with no date
was never published on its own.

## [1.70.60] - 2027-01-01

### Changed
- A bulk call takes names, and its result answers in them: `models.bulk_delete`, `exports.bulk_delete`, `training.bulk_cancel`,
  `workflows.bulk_delete`, and `deployments.bulk_pause`, `bulk_resume` and `bulk_delete`, on both clients and in the CLI. Ids work as
  before. A name your organization does not have is listed in `not_found`, and the rest is done. For workflows and deployments such a
  name raised `NotFoundError` before, and nothing was done.
- `exports.bulk_delete(exports, dataset=...)` and `pictograph exports bulk-delete v1 v2 --dataset road-signs`: an export's name is unique
  in its dataset alone.

### Fixed
- The help of `training.wait_for_completion` and `jobs.wait_for_completion` said "a current" where it meant a run and a job.

## [1.70.59] - 2027-01-01

### Fixed
- Pictograph local's engine 0.1.15, on a Mac and on an NVIDIA device: a tracked object's text follows what the object shows. A display, a
  clock or a board kept the first text that three readings agreed on for as long as it was in view. Each text is now checked every two
  seconds, and a new one is there a second or two after the change. A plate keeps its number while something passes in front of it.
- A `read` event comes for such a new text once it has stayed for two seconds, so a running clock is no event a second.

## [1.70.58] - 2027-01-01

### Changed
- Pictograph local's engine 0.1.14, on a Mac and on an NVIDIA device: the label of a line that was read hides no line any more. With no
  room beside its line it goes under it, or over it. Between tightly printed lines it stays on its own.
- `pictograph mcp`: an agent that trains a segmentation model is told that the order of `classes` decides where outlines overlap. The
  later class is on top.

## [1.70.57] - 2026-12-31

### Fixed
- Pictograph local: a video file that is paused keeps its outlines. About every second pause, the page drew the picture the run stood
  at without them.

## [1.70.56] - 2026-12-31

### Added
- `pause()` and `resume()` on a deployment's stream: the stream goes on while its model rests, and `paused` says so. A deployment whose
  engine cannot do it answers that it cannot.

### Changed
- Pictograph local's engine 0.1.13, on a Mac and on an NVIDIA device:
  - A long line of text is read in pieces that are joined again. Of a page of eight lines the engine before read two, this one all eight.
  - What comes into view is read or judged once all of it is there, and a part is called good or defect once three looks agree. It was
    called by its first look.
  - A picture full of labels is read over several frames, so the picture keeps its pace.
  - A page of the local UI can pause a camera's run.

### Fixed
- On a Mac with an M2, text was read wrong at FP16, the default there, and a plate came out as a row of the letter X. Pull the workflow,
  the deployment or the model again to have the program that reads right. The engine now proves a text model by the text it reads, and
  refuses one that reads another.
- `monitor` shows an event's object in the event's picture. For something that had just come into view, the picture was often from the
  moment before.
- A video file watched again no longer begins with the objects of its last play leaving the view.

## [1.70.55] - 2026-12-31

### Added
- Five tools in `pictograph mcp`, so an agent can do the rest of the work too:
  - `workflow` makes a workflow from a ready-made use case (read license plates, inspect parts, count at a line) or from a graph of
    blocks, and `workflow_look` shows what one can be built of. A graph is checked whole before anything is saved.
  - `history` says what a deployment or a workflow recorded: each event's count, by the hour or the day, and what was read.
  - `dataset_classes` adds, renames, merges and deletes classes. `model_export` brings a model's file to this device.
- `monitor` tells an agent when a workflow has read a text (`text_read`, one plate alone with `text`), when a condition begins and
  what a question was answered.
- `upload` takes the images' labels along: a COCO file, or a folder of YOLO or Pascal VOC files.
- The plugin installs in Codex: `codex plugin marketplace add pictograph-io/pictograph-sdk`, then
  `codex plugin add pictograph@pictograph`. Codex had the skill from it, and no server.
- Antigravity CLI installs the same plugin:
  `agy plugin install https://github.com/pictograph-io/pictograph-sdk/tree/main/claude-plugin`. `pictograph mcp` prints a line for it, and
  `pictograph agents install-skill --target antigravity` adds the skill alone.

### Changed
- Installed by the plugin, one `monitor` call waits up to an hour in Codex (50 seconds before) and in Antigravity CLI.

### Removed
- Gemini CLI: the line `pictograph mcp` printed for it, and `pictograph agents install-skill --target gemini`. Google moved its accounts to
  Antigravity CLI.

### Fixed
- `pictograph local workflows update`, `secret set`, `export` and `bench` take a workflow made on this device before its first run. They
  said there was no such workflow.
- `pictograph local workflows update --graph ... --captures ...` saves both. The captures were dropped without a word.
- `pictograph mcp --read-only` spends nothing. `predict` could still run SAM3 there, inside a budget.
- With `PICTOGRAPH_OUTPUT=json` set, `pictograph mcp` printed its settings and ended, and the agent had no tools.
- `pictograph init` writes a file whose commands all run, and that names the documentation agents read.
- The help of `cancel_run`, `cancel_batch`, `training.bulk_cancel`, `jobs.cancel`, `BatchQuote` and `webhooks create` said what is not
  so of what is charged, refunded or shown again.

## [1.70.54] - 2026-12-31

### Changed
- One word for one thing in every training pipeline. A run's `config` names its network with `architecture` (classification and
  PatchCore said `backbone`) and its rate with `learning_rate` (classification said `lr_fine_tune`, EfficientAD `lr`), and the
  semantic segmentation pipeline is called `semantic_segmentation` (it was named after a library, `sm_pytorch`). The former
  words are still taken, and an older SDK still reads its runs in them.
- `architecture` takes the name you know a network by as well: `"ResNet-50"` is `resnet50`. A network that a pipeline does
  not train is refused before the run starts, with the list of those it does.

### Fixed
- `load_model` said the architecture of a semantic segmentation model was `sm_pytorch` and of a classifier `classifier`. It says
  the network's: `Segformer`, `resnet50`, from a `config.json` of any date.

## [1.70.53] - 2026-12-31

### Changed
- The images a stream captures are deleted after 90 days. The record of an older capture stays in the live log, with
  `None` as its `url`, and `capture.download()` says so. An image saved into a dataset is not affected.

## [1.70.52] - 2026-12-31

### Changed
- The help of every method and command names a thing by its name alone, where about 140 places said "name or id".
  Ids that older scripts send are still taken.

### Fixed
- `pictograph train status`, `wait`, `cancel` and `logs` asked for a run's UUID. The run's name works.
- `training.get` and `training.cancel` were said to take the most recent of two runs that share a name. The platform
  refuses such a name (`ConflictError`), lists both runs and cancels neither; a new run is always given a name of its own.
- `workflows.bulk_delete` was said to list an unknown name in `not_found`. An unknown name raises `NotFoundError`, and
  nothing is deleted.
- The help of `workflows.wait_for_run` said "current" where a run was meant.
- The bundled skill says that an image goes by its path alone, and that `version_of` takes the model's name.
- `TrainingRunWarning` describes `images_deleted`: images of the export that were deleted from the dataset since.

## [1.70.51] - 2026-12-31

### Added
- A segmentation run counts the objects it left out because they lie wholly under a class later in `classes`:
  `run.metrics["covered_objects"]`, and the warning `objects_covered` for a class that lost more than a tenth of its
  objects. A class with nothing left is not in the model, for the reason `covered`. The platform counts them for every
  SDK version; this one describes them.

### Fixed
- `TrainingRunWarning` names every `code` a run can carry. It said there was one.

## [1.70.50] - 2026-12-30

### Added
- Pictograph local's engine 0.1.12, on a Mac and on an NVIDIA device: a workflow with several Filters, Crops and
  Conditions, a Read block, a condition that must hold for a while, speeds and sizes in real units, and blurred
  classes runs on a device of your own. A workflow saved from now on asks for this engine: install this version, and
  the engine comes with it.
- One more use case in `client.workflows.templates()`: `read_text`, which reads what a model of yours finds, and brings
  a public model for its Read block. `sample.credit.generated` says that no camera filmed a clip.
- A text recognition model can be deployed, run in a workflow and evaluated by everyone.

### Fixed
- On a device of your own, a Read block runs at the precision its model came at, as a Model block does.

## [1.70.49] - 2026-12-30

### Added
- What an evaluation says of a text recognition model: `ModelEvaluation.text_metrics` (`EvalTextMetrics`) has the share read
  right in any case, the answers at each confidence, the lowest confidence from which 99% of the answers are right
  (`sure_from`: a threshold for a Read block or for auto-annotate), the readings by length, and which character is taken for
  which. `overall_metrics.character_error_rate` is new, and `pictograph models evaluation` prints them. Evaluating a text
  model is not open to everyone yet.
- `client.workflows.nodes()` says which blocks may be connected to a block (`takes`), and the least and the most a number may
  be (`min`, `max`).

### Changed
- A zone nobody gave a color is drawn in `#69edff`, as in the app.
- A Mac says which engine it runs when it pulls a model or a workflow, as a CUDA device does, so the platform hands out what
  that engine reads.

## [1.70.48] - 2026-12-30

### Added
- A workflow made from a template can run at once. `client.workflows.templates()` says which templates do (`sample`: the
  video, its size, and who filmed it) and with which public model (`models`); `client.workflows.create(name,
  template_key="traffic")` imports the model into your organization once (`imported_models` names what was imported) and
  draws the lines and zones. New templates: `people_count`, `room_occupancy`, `restricted_area`.

## [1.70.47] - 2026-12-30

### Added
- `client.alert_channels` (and `pictograph alert-channels`): where a workflow's alerts go. Add a Slack channel by the address your Slack app gives for it, or members of your organization by
  email; list, change, test and remove channels; read what was sent to one and send an alert again. Changing them takes an owner's or an admin's key.
- A workflow log's `answer` event says what an Ask block's question was answered, and how likely each answer was (`LogEvent.answer`). A workflow's `live_outputs` count its questions and alerts,
  with why the last one was not asked or reached nobody. Workflows whose blocks ask and alert are not open to everyone yet; until they are, these stay empty.

## [1.70.46] - 2026-12-30

### Added
- Logs, by what a workflow's blocks said of a frame: `text=` keeps the records a text was read on, `case=` ("Queue:Long") those one of the workflow's Conditions
  found to be that case (`deployments.logs` and `workflows.logs`, their live and page forms, and `--text`, `--case` in the CLI). A record says it too:
  `conditions`, `calculated`, and on an event `text` and its `objects`. Workflows whose blocks read text and name their cases are not open to everyone yet; until
  they are, these stay empty.

## [1.70.45] - 2026-12-30

### Fixed
- The release notes and the help of 1.70.44 said that a Mac's CPU reads text 2.5 times as fast as Core ML. On a Mac with nothing else to do they are level (20 and 22 ms a line); what the CPU
  saves is the 8 seconds Core ML takes to load the model. No behaviour changed.

## [1.70.44] - 2026-12-30

### Added
- `Export.caption_count`: how many of an export's images have a caption, the text a text recognition model learns to read.

### Changed
- On a Mac, `device="auto"` runs a text recognition model on the CPU: Core ML reads a line no faster and takes about 8 seconds to load the model, the CPU under one.
  `device="coreml"` still runs the model on Core ML.

## [1.70.43] - 2026-12-30

### Added
- Text recognition: a model that reads the text in an image, one line an image. `training.create(..., pipeline_type="parseq")` learns it from the images'
  captions and takes no classes; `pictograph train` and the MCP server's `train(task="read")` do the same.
- `get_model("Plate reader", task="text_recognition")` is a `TextRecognitionModel`, and its `predict` a `TextRecognitionResult`: `text`, `confidence`, and
  `characters`, each with its own confidence. It runs from the model's ONNX or PyTorch file, on your own machine.
- `models.predict` answers a text recognition model's `caption` and `caption_confidence`.
- `auto_annotate` with a text recognition model writes the images' captions. A caption a person wrote is never replaced.
- `datasets.insights(...)`: `captions`, how many images have one and how long the longest is.

## [1.70.42] - 2026-12-29

### Added
- An image's caption: the text in the image, one line, at most one an image - what a text recognition model learns to read.
  `Image.caption` and `Image.caption_confidence` (the confidence of the model that read the text; `None` for a person's).
- `images.set_caption(dataset, image, caption=...)` writes one, or clears it with `None`; `images.bulk_caption(dataset, {path: text})` writes many,
  with `replace="model"` to leave alone what people wrote; `images.bulk_upload(..., captions=[...])` uploads images with their text.
- `images.list(..., captioned=True)` and `images.iter(..., captioned=False)`: the images with a caption, or without one.
- `pictograph images caption <dataset> <image> "text"`, `--clear`, and `--from-file captions.csv` for many; `pictograph images list --captioned`.
- The MCP server shows captions in `dataset_look` and writes them with `fix(caption=...)`.

## [1.70.41] - 2026-12-29

### Fixed
- Nothing changes for your code. The package's type check passes beside anyio 4.17, and the public repository's own check of the built wheel, red since 1.70.35, imports what the package has.

## [1.70.40] - 2026-12-29

### Fixed
- `pictograph local`: the names on its cards, in its lists and in its menus keep the feet of their letters. A g, a y or a p was cut at the bottom of its line.
- `pictograph local`: a table's menus open above their button where the window ends, and follow it as the page scrolls.

## [1.70.39] - 2026-12-29

### Fixed
- What a cancelled training costs, in the words of `training.cancel`, `training.quote` and the bundled skill: after its first epoch a run keeps a model of the
  epochs trained so far and is charged for the time trained; before that, and for a failed run, nothing. They called every cancelled run free.

## [1.70.38] - 2026-12-29

### Fixed
- `pictograph local`: a license copied from another device is refused in the engine's own words again, the same on the command line and in the run.

## [1.70.37] - 2026-12-29

### Changed
- The help of every public method, sync and async, and of the MCP server's tools names what each sentence is about. No behaviour changed.

## [1.70.36] - 2026-12-29

### Fixed
- `predict` in the MCP server answered every picture with an error in 1.70.35: it could not read the platform's own annotations. It runs your
  models on images now, as described below, for boxes, masks, poses, classes and anomalies.

## [1.70.35] - 2026-12-29

For agents, the MCP server is now the one way in: it does the work itself, and tells an agent when something happens on a camera. What other
libraries do as well has left the SDK and the CLI.

### Added
- **Agent monitor.** `monitor` in the MCP server waits until something you chose happens on a stream, and gives the agent the picture of that moment
  under its event, with what led up to it and who is in view now. The events: a line crossed (in, out or both), a zone entered or left, somebody in
  a zone longer than you say, the average stay there, how many are in it, an object coming into view, and a picture at an interval (Passive capture,
  or Active capture while a class is in view). What happens while the agent works is kept for the next answer.
- `predict` in the MCP server runs one of your models on image files, folders, links or a dataset's images, free, and shows what it finds. With
  `sam3`, `predict` finds whatever you describe, and says the price per image first.
- `dataset_export` in the MCP server brings a dataset's labels to this device in any export format.
- `pictograph mcp` prints the setup line for Claude Code, Codex and Gemini CLI. `--wait` says how long one call may wait, for Codex once its
  `tool_timeout_sec` is raised.
- `pictograph agents install-skill --target codex` (or `gemini`) puts the skill in `~/.agents/skills`, which both read.
- `client.credits.estimate("sam3_image")` prices SAM3 on one image.

### Changed
- `pictograph --help` lists the commands by the part of the work they do: Data, Label, Train, Deploy, Monitor, Agents, Account.
- The MCP server writes times as a clock (`14:03:22`, or `1:04` into a video file) and names objects as they are drawn (`person #41`). `look` and
  `capture` take those times. `capture` calls its rules `passive`, `active`, `events` and `unsure`.
- `look(grid=true)` draws a ruler from 0 to 1, the numbers a line or a zone is placed by.
- Error messages, `--help` and the reference name the thing they are about, where they used to say "it".

### Removed
- The MCP server's `events` tool and its running text feed: `monitor` took their place.
- `pictograph.agents` (the tool registry and its Claude and OpenAI adapters), the `[agents]` extra, `pictograph agents list-tools` and
  `export-tools`. Both companies' agent SDKs connect to the MCP server.
- `client.tools` and `pictograph tools`, the cards of your vision tools. The MCP server runs the models itself.
- `pictograph.formats`: `to_coco`, `from_coco` and the YOLO and Pascal VOC pairs. An export writes any of eleven formats
  (`client.exports.create(..., format=...)`), and `client.annotations.import_coco` / `import_yolo` / `import_pascal_voc` still put a label file onto
  a dataset.
- `client.images.augment` and `client.images.tile`, `pictograph.augment`, `pictograph.tile`, their commands, and the `augment` argument of
  `datasets.as_pytorch`. Augmentation while a model trains is unchanged (`training.create(config={"augmentation": ...})`).

## [1.70.34] - 2026-12-28

Pictograph local's engine for a Mac is 0.1.11. The Linux + CUDA engine is unchanged (0.1.10).

### Added
- Each second of a run on a Mac's camera says how old its frames were as they came (`camera_ms` in `run_stats`), from the camera's own time. That
  is the camera's share of the delay: 44 to 66 ms for a Logitech C920 by USB, 44 for an iPhone beside the Mac.

### Changed
- An RF-DETR Nano runs faster on a Mac with an M2 or newer: 7.6 ms a frame instead of 9.1 on an M2 Pro (the larger ones as before). A model you
  have gets it from `pictograph local models refresh NAME`; the platform prepares it the first time it is asked, so ask again a few minutes later.
- A camera's frames are timed by when they were taken, not by when they came: a tracker, a dwell and a cooldown read that time.

### Fixed
- A camera that goes silent but stays connected is opened again after 10 seconds. A run stood still on its last frame before, and a service waited
  five minutes.
- macOS's camera effects stay out of the frames a model reads: Center Stage does not move the picture under your lines and zones, and a raised thumb
  draws nothing into it.

## [1.70.33] - 2026-12-28

### Fixed
- One test asked an agent's `stream` once where the answer says to ask again, and failed on a slow runner, so the repository's CI was red. The package is
  as in 1.70.32.

## [1.70.32] - 2026-12-28

### Fixed
- A value the platform adds after this release no longer fails the call that reads it. A run's status, a model's task, a member's role, an export's
  format and every other answered field that lists its values also take any other string, and a wait goes on past a status it does not know. What you
  send is checked as before.
- `pictograph mcp` leaves an endpoint or a job in such a state alone: it says the state, never deletes the endpoint to make a new one, and keeps its
  cost set aside in the agent's budget.

### Changed
- Those fields are typed `Literal[...] | str`. A strict type checker now asks you to narrow one before you hand it to a method that takes the listed
  values.

## [1.70.31] - 2026-12-27

### Changed
- Pictograph local on macOS + Apple silicon runs a KESTRL model on the Mac's Neural Engine: a KESTRL Seg Medium went from 17 results a second to
  the camera's 30 on an M2 Pro. On an M1 it runs on the GPU. `pictograph local models refresh` brings this to the models you have.
- `pictograph local deployments list --json` and the local UI say where each model runs on this Mac.

## [1.70.30] - 2026-12-27

### Fixed
- `pictograph mcp`: against a platform that does not offer KESTRL, an agent's `train` makes an RF-DETR model. It was refused.

## [1.70.29] - 2026-12-27

### Added
- Pictograph local runs KESTRL models on macOS + Apple silicon, on the Mac's GPU.

### Changed
- `pictograph mcp`: an agent's `train` makes a KESTRL model for boxes and for masks, as the web app's form does. `size` works as before.

### Fixed
- Linux + CUDA: a KESTRL model runs at `fp16` unless you ask for `fp32`, as every other model does. Pulling one at its default precision was
  refused.

## [1.70.28] - 2026-12-27

### Added
- Pictograph local saves frames on your device, with what the model found in them: Passive capture, a frame every so many seconds, and
  Active capture, a frame every so many seconds while any class you pick is in view. Each is on or off by itself, in the local UI's
  Output row or with `pictograph local deployments update NAME --captures '{"active_capture": {"every_s": 5, "classes": ["person"]}}'`.
  Together they save at most one frame a second, an active one first; the oldest frames go once they take 10 GiB (`budget_bytes`).
- `pictograph local deployments captures NAME` says how many frames are saved and where, and `--upload DATASET` sends them, with their
  annotations, in the same folders. Nothing is sent before you ask. A workflow's runs save passive frames.
- KESTRL, Pictograph's own detection and instance segmentation networks: `pipeline_type="kestrl_detection"` and `"kestrl_segmentation"`, `model_size` `nano` to
  `2xlarge`. They are the recommended choice for boxes and for instance masks, and what the web app's form opens on. `PipelineType`, the CLI's `--pipeline` help, the
  agent tools' schema and the bundled skill name them. A KESTRL model runs in the cloud, in a browser and from its `.onnx` file, not yet on an iPhone or in Pictograph
  local on a Mac ([training guide](https://pictograph.io/docs/guides/train#kestrl)).

### Fixed
- macOS + Apple silicon: a long run whose model was slower than its camera, or a file run at full speed, crashed as it ended and left no
  summary (engines 0.1.4 to 0.1.8).
- `pictograph local uninstall` refused a home with a model added on its own as "not a Pictograph local home". It now also says how many
  captured frames would go.
- The local UI's Storage counts every model on the device, once each: one added on its own was left out.
- A setting changed just before a run begins is that run's from its start.

### Changed
- Pictograph local runs engine 0.1.9.

## [1.70.27] - 2026-12-27

### Fixed
- A training run or a quote of a pipeline this SDK does not know yet is read like any other: `TrainingRun.pipeline_type`
  and `TrainingQuote.pipeline_type` are plain strings. One such run in an organization made `client.training.list()`
  raise for all of them.
- Loading a detector or mask model of a family newer than the SDK from its PyTorch weights (`get_model(...,
  format="pytorch")`) says so and names the way out (its ONNX file, or a newer SDK), in place of an error about tensors.

## [1.70.26] - 2026-12-26

### Fixed
- On Python 3.10, `pictograph mcp` described every optional argument twice over, so an agent read some 700 tokens more at
  the start of each session than on a newer Python. What it reads is now the same on every version.

## [1.70.25] - 2026-12-26

### Added
- A YOLOX Nano trained since 2026-12-26 runs on your own device from its weights (`format="pytorch"`). It is YOLOX's own
  Nano now, with depthwise convolutions, and reaches a higher mAP than the Nano trained before. Both kinds load: the
  weights say which one they are.

### Changed
- `training.create` and `training.quote` with a setting left out train and price exactly what the web app's form opens with.
  They did not: a detection run that named nothing trained 50 epochs at four times the app's batch, and a classification run
  another network. The defaults now come from one table on the server, measured on public benchmark datasets; the
  [training guide](https://pictograph.io/docs/guides/train#hyperparameters) lists them. A setting you send is used as sent.
- The skill for coding agents, its script and the docs' examples start a run without `config`, so what an agent copies trains
  with those defaults. The skill's table names the keys that exist: `image_width` and `image_height`, never `image_size`.

## [1.70.24] - 2026-12-26

### Added
- Active capture on a deployment's stream: a frame every so many seconds while any class you pick is in view, saved with the
  model's predictions into a dataset folder. `client.deployments.edge_stream(..., outputs={"active_capture": {"dataset": "Yard",
  "every_s": 5, "classes": ["person"]}})`, the same on `DeploymentClient.open_stream` and `pictograph deployments stream
  --outputs`. Name no `classes` and it looks for every one. Passive capture and Active capture are each on or off by themselves,
  with a folder each; together they save at most one frame a second, an active one first. New models:
  `WorkflowActiveCaptureOutput`, `WorkflowWrittenActiveCapture`.

## [1.70.23] - 2026-12-24

### Fixed
- Instance segmentation run on your own device draws each object as it is. A stray speck no longer stretches an object's box, a small object
  keeps its real parts, and an object the model answers twice is one: doubles are told by their masks, not their boxes, so two crossed poles, or
  a rider and the one behind, stay two. The platform's models and deployments do the same since 2026-12-24.

### Changed
- The workflows `pictograph mcp` builds follow objects with BoT-SORT, the platform's default tracker since 2026-12-24.
- Pictograph local runs engine 0.1.8, on macOS + Apple silicon and on Linux + CUDA: the same masks; objects followed by
  BoT-SORT, and more steadily where a workflow names ByteTrack; and a camera whose picture changes size keeps its lines,
  zones and tracks where they are.

## [1.70.22] - 2026-12-24

### Removed

- The `datumaro` export format. The API no longer makes it; `cvat` or `coco` carry the same boxes, polygons and
  attributes.

## [1.70.21] - 2026-12-24

### Changed
- The README's guides are the two that exist: finding defects and counting line crossings.
- The MCP registry's title says what the server is: "Pictograph: computer vision for live cameras".

## [1.70.20] - 2026-12-24

### Added
- `pictograph train start --pipeline` and `train quote --pipeline` name `patchcore` and `efficientad` in their help, with
  the tag they need. Both have trained since 1.69.218, and nothing in the help said so. The bundled skill's training page
  and its `scripts/train.py` (`--normal-tag`) know them too.

### Changed
- What PyPI, the README and the MCP registry say this package is: an MCP server that watches a live camera on your own
  device, first; the README shows a model running offline on a camera, and links the guides to finding defects
  and counting line crossings.

## [1.70.19] - 2026-12-24

### Fixed
- `auto_annotate.dataset(mode="text")` refuses a `tag` class before any request (sync and async). It asked SAM3 for
  polygons under the tag class's name: annotations of a type their class is not, on an image the tag never reached. A tag
  class is labeled by a trained classifier (`model=`); a SAM3 or Nano Banana 3 batch refuses one too (the API, since
  2026-12-24).
- Docstrings that said what is not so: `ConfigurationError` is raised for a missing API key (and, as its subclasses, a
  missing or unrunnable Pictograph local engine), never for a base URL or the config file; `PaymentRequiredError` is a
  plan limit reached (images, storage, an import that does not fit) as well as too little credit, `credit_cost` /
  `credits_remaining` being `None` then; an `Augmenter` seed repeats every variant except a `Noise` op's pixel pattern
  (Pillow's own RNG); `training.create(wait=True)` / `wait_for_completion` wait 2 hours by default, while a run may take up
  to 24 (the trainer's ceiling), so give a long one more.

## [1.70.18] - 2026-12-24

### Fixed
- `exports.download` (and its async twin) survive a dropped connection. The ZIP streamed through an httpx client of its own,
  so a connection lost mid-download or a host that did not answer escaped as a raw `httpx` error, never retried. It now
  comes through the client's download engine, as `models.download` does, still in one request: a request the network drops,
  or a passing `5xx` answers, is made again under the client's retry policy, and what still fails is a `NetworkError` or a
  `RequestTimeoutError`; an expired link fails at once with `ApiError`. A body longer than its `Content-Length` is refused.
- `pictograph exports create --help` and `pictograph datasets export --help` list every format the SDK exports to (they
  left out `yolo_obb`, `yolo_pose` and `dota`); the list comes from `ExportFormat`.
- `auto_annotate.batch` documents that SAM3 and Nano Banana 3 refuse a `tag` class (a trained classifier's): the API now
  answers one with a `ValidationError` instead of writing annotations of a type no reader takes.

## [1.70.17] - 2026-12-23

### Added
- `stream.ended` is `"no_video"` when a cloud stream got no video for two minutes: its camera was unplugged, or never
  answered. The deployment ends such a stream now, whichever version reads it; it ran, and was billed, for up to four hours.

### Changed
- A stream's container stops about 30 seconds after its last stream, whatever `scaledown_window` is. Image requests and
  workflow runs keep the window you set.

## [1.70.16] - 2026-12-23

### Added
- **Pictograph local: add a model once, then make anything of it on the device.** `pictograph local models add
  street-detector` brings one of your organization's models, `models add organization/model` a public one. Every deployment
  and workflow you make of it after needs no network. `models list`, `get`, `refresh` and `delete` keep them.
- **The workflow builder, on your device.** In the local UI, Workflows > New opens the app's own builder: start from a use
  case, pick a model that is here, and draw its lines and zones on a picture from your camera, an image or a video. It saves
  as you go and runs offline, on the spec Pictograph's own compiler makes. A workflow you pulled opens in it too, and what you
  change stays on the device.
- `pictograph local workflows create NAME --graph FILE` and `workflows update NAME --graph FILE --name NEW`: the same from a
  file.

### Changed
- The local UI's Add brings models alone: your organization's, or any public one from Explore, whose search finds yours too.
  New makes a deployment or a workflow of what is here.
- `pictograph local deployments create` makes a deployment of a model that is here at once, offline too.
- On macOS + Apple silicon (engine 0.1.7) a model is made ready for the Neural Engine once, whatever runs it. Each deployment
  and workflow of it did that again: 7 to 36 seconds.
- After an update of Pictograph or of macOS, the local UI makes your models ready again as it opens, so the next run does not
  wait for it.

## [1.70.15] - 2026-12-23

### Changed
- A line or a zone counts an object once it has stayed over it for about a tenth of a second, and not again for a second.
  A box that wavered on a line was counted each time it touched it. The Track block's `cooldown_s` sets the second, 0
  (count every time) to 3600; it is each track's own, so nobody else waits.
- FP16 is the default precision everywhere: a cloud deployment, a workflow's Model block and an evaluation that name none
  run at FP16, as the edge and Pictograph local already did. It is faster and accuracy-equivalent. Nothing you have deployed
  changes; `precision="fp32"` serves the model as trained.
- A count shows: the line or the zone and the object it counted light up in one color for a moment, live, in a run's video
  and in Pictograph local.
- Pictograph local on macOS + Apple silicon (engine 0.1.6) shows a fast camera without lag: results come in about half the
  time (RF-DETR Seg Medium from a 50 a second stream on an M2 Pro: 54 ms, from 102), and each frame waits for its own
  boxes.

### Added
- A frame's `measures` name the tracks a zone counted on it, `entered` and `exited`, as a line's `crossings` do.

### Fixed
- `pictograph mcp` names who entered or left a zone from the engine's own count.
- A stream's address is shown, logged and sent without the credentials in its query (`?token=***`), as it was without its
  password.

## [1.70.14] - 2026-12-23

### Added
- `pictograph mcp` tells an agent as it happens. One that takes MCP events (in beta in Claude Code) subscribes to a stream
  once, `stream.happened`, and ends its turn: it is woken with the lines when something happens, at most every 10 seconds
  unless it asks for another pace. It may name classes, or only what crosses a line or enters a zone.
- `pictograph mcp`'s `events` takes `places`: only what happens at the lines and zones named, `["line.gate"]`. A busy zone no
  longer wakes an agent that waits for a line.
- Pictograph local's engine 0.1.5, on macOS + Apple silicon and on Linux + CUDA: **a keypoint model's pose is one object**. A
  person has one track number, drawn once, and crosses a line or enters a zone once: 0.1.4 counted each of their joints. A
  line or zone may name joints (`left_ankle`), and then reads the person by them: over a line when the first of them is, back
  when none still is. Its class is its skeleton's name (`person`), and a person found by a detector too is the same one.

### Changed
- `pictograph mcp`: a person seen by a keypoint model is one object, by the track their joints share, and a zone that names
  a joint is entered by whoever reaches in. A crossing is told to who asked for people, whichever joint crossed.

### Fixed
- `pictograph mcp` on Linux + CUDA: **an agent can look.** `look`, a stream's first picture and `capture` had no picture there
  since 1.70.11: the engine sent video alone. Engine 0.1.5 gives a connection its own stills on both platforms.
- `pictograph mcp`: the first `stream` of a model on a device answers within a minute, however long it takes, and says what it
  waits for. On Linux + CUDA, where the engine's 10 GB come first, a second call held the agent for minutes.
- The live view and an annotated video draw a pose's bones. A model trained on Pictograph had only its points drawn.
- macOS + Apple silicon: a video file left looping no longer grows by about 5 MB an hour.
- Linux + CUDA: an RTSP camera whose clock is wrong no longer gives its frames impossible times and latencies (0.1.4's known
  issue). Its clock is used while it can be right, and corrected while it cannot.

## [1.70.13] - 2026-12-23

### Added
- `pictograph local device enroll`, `status` and `remove`: this device's license, which a local deployment's outputs and
  its heartbeat need (first 10 devices free, $9.99 a month for each additional device; an admin's API key). A device that
  costs money is asked about before it is enrolled: `--yes` accepts the price, and a script or `--json` is refused with
  it (exit 7) otherwise. Everything else runs without a license: predictions, the local UI, the log, the metrics file. A
  run on a device with no license says so once and goes on without them. Checked offline too.
- Pictograph local's engine 0.1.4, on macOS + Apple silicon and on Linux + CUDA:
  - A file watched whole, every frame of it answered, in order, as fast as the device answers them: `"every_frame": true`
    beside a `source` on a run's live WebSocket, or `--every-frame` on the engine's `run`.
  - A connection to a run's live WebSocket can ask for its own stills, at its own rate and size, whatever the live view
    is (macOS + Apple silicon).
  - A stabilized workflow keeps its camera's rate on macOS + Apple silicon: the motion runs on the Mac's GPU.
- The local UI is the web app's own: Deployments, Workflows and This device in its shell, a card for each model with
  what it is, where it runs and what it is doing now, whoever started it, and each run's Analytics - its frames,
  detections and latency, a timeline and its classes.

### Changed
- A Mac's engine is called `silicon`, in `--accelerator` and in `local_bundle(accelerator=...)`; it was `apple`, which both
  now refuse. A bundle an earlier version pulled is read as it is.
- A log budget is kept as you said it, from 16 MiB up; a smaller one is refused. Both engines raised one under 128 MiB to
  128 MiB without a word.
- RF-DETR models run on the architecture of RF-DETR 1.13.2, which now trains them. Models trained before give the same
  answers, to the last digit. An RF-DETR segmentation model run from its PyTorch weights is faster: Seg Medium took 169 ms a
  photo on an M2 Pro's processor, from 201.

### Fixed
- macOS + Apple silicon: a run that was giving results no longer ends itself with "no frame"; a stream that comes back is
  answered as fast as before it dropped; a run with a webhook or a heartbeat no longer grows by about 20 MB an hour; a
  file's first three seconds are answered at its own rate.
- Linux + CUDA: a stream that drops is opened again without restarting the container, however long it was gone, and
  `source_lost` and `source_recovered` are sent for a short drop too; a file's first frames are no longer lost.
- Linux + CUDA: `pictograph local doctor` finds an NVIDIA video library that Docker gives no container, and prints the command
  that lists it. It said the device was ready, and every run failed with a missing plug-in. A run there now says it has no
  video decoder.
- Both: a run's log is within its budget from its start.
- `load_model("model.pth", ...)` finds an RF-DETR checkpoint named without a folder. It looked for it in a model cache and said
  it did not exist.
- `pictograph mcp`: a file watched whole says the frames it is missing were skipped by its rate. It said the device was
  busy.
- `pictograph mcp` in Claude Code: a tool that may take a while (`stream`, `deploy`, `wait`, `events`) and fails says why.
  The agent was told "Handler returned an invalid result".

### Known issues
- Linux + CUDA: a camera's frames are timed by the camera's own clock, even when it is wrong. After a camera froze without
  closing its connection and then resumed, frame times (and the latency shown) ran ahead by the length of the freeze until it
  next reconnected. Results keep coming. The next engine fixes it.

## [1.70.12] - 2026-12-22

### Fixed
- `pictograph mcp`'s `overview` on Linux: a device with no NVIDIA GPU is told it cannot run a model, and why. It said it
  runs models. Its cameras are listed by name, as on a Mac.
- The repository's type check passes on Linux.

## [1.70.11] - 2026-12-22

### Added
- **Eyes for agents: `pictograph mcp`**, an MCP server that Claude Code, Cursor, Codex, VS Code and other agents start
  on your device. The agent watches a camera, a video or an `rtsp://` stream with a model that runs there, free: it
  reads what happens as short lines (`events`), looks at any moment or at one object up close (`look`), and saves the
  frames the model is unsure of as drafts to correct (`capture`). It makes the models too: it uploads and labels images
  with SAM3 or a model of yours, corrects labels, trains, tests and deploys, and counts what crosses a line or enters a
  zone. A step that costs money says its price and asks you first. `--budget 5` lets the agents on the device spend up
  to $5 a month without asking; `--read-only` leaves out every tool that changes your organization or spends.
  `pip install 'pictograph[mcp]'`, then `claude mcp add pictograph -- pictograph mcp`; run by hand, `pictograph mcp`
  prints how to connect each agent. Guide: [MCP server](https://pictograph.io/docs/agents/mcp).
- The Claude Code plugin connects that server, with the API key entered for the plugin.
- Pictograph local's page opens on a run that is going already, an agent's or another window's, and shows it live. It
  asked what to start.

### Fixed
- `draw_annotations` draws a box one or two pixels wide or high. It raised a `ValueError`.

## [1.70.10] - 2026-12-20

### Fixed
- The repository's test job may run 30 minutes. Python 3.10 runs the suite slowest, 12 to 15 minutes and more, and a
  15-minute limit cancelled it on 1.70.8 and 1.70.9, so the repository's CI never finished green. The package is as in
  1.70.9.

## [1.70.9] - 2026-12-20

### Fixed
- `pictograph local doctor --bundle` closes the system's `os-release` file once it has read the system's name, on
  Linux. It left the file open.
- The test suite passes on Linux again, and on a machine without Docker: the support bundle's test reads its services
  as the Mac it installed them on (on Linux it asked systemd's journal for their errors, which held none), and the
  pinned-GPU restart test is given its Docker.

## [1.70.8] - 2026-12-20

### Fixed
- `training.create()` documents the input sizes each anomaly model takes: a multiple of 32 from 128 (PatchCore) or 256
  (EfficientAD) to 512. It said 128 to 512 for both, and the platform refuses an EfficientAD run below 256, whose
  network cannot read a smaller picture.

## [1.70.7] - 2026-12-18

### Fixed
- `pictograph local deployments run --headless` (and `workflows run`) ends when its engine does, even one that ends the
  moment it starts on a busy machine. The engine's end could go unread, and the command waited for lines that would never
  come.

## [1.70.6] - 2026-12-18

### Fixed
- `auto_annotate.dataset()`'s report and `pictograph auto-annotate similar` say what a batch could not do in the job's
  own words ("26 images were not searched: not enough compute credits."), a completed one too. They said only how many
  images failed, and nothing when every image got something but a prompt got no answer. `BatchJob.error_message` is
  documented.

## [1.70.5] - 2026-12-18

### Fixed
- One `Client` shared by more than ten threads (a `max_workers` past 10, or threads of your own) and one
  `DeploymentClient` shared by more than twenty keep the connections they open. They closed the ones past that as
  surplus, sometimes the one a call was about to use: most calls opened a new connection, and now and then one waited
  out its timeout on a closed one.

## [1.70.4] - 2026-12-17

### Added
- Nano Banana 3 drafts a batch: `client.auto_annotate.batch(..., model="gemini-nano-banana-3")`, the same in
  `quote` and `dataset` (and their async twins), `pictograph auto-annotate batch|dataset|quote --model
  gemini-nano-banana-3`, and the `auto_annotate_dataset` agent tool. It paints every instance of each class's prompt
  and writes the class's shape. It takes no deposit: each search (an image, a unique prompt) is charged once, as it
  answers, so a job costs its `estimated_credits` or less, a search that fails costs nothing and a cancelled job stops
  charging. Up to 32 prompts a job; it scores nothing, so `confidence_threshold` does not apply.
- A prompt per class: `BatchClass(name="wheel", output_type="keypoint", prompt="car wheel")`, a `prompt` key in a
  class dict, or `--prompt "wheel=car wheel"` (repeat it for more classes) in the CLI. A class with none is searched by
  its name; classes that share a prompt share one search. SAM3 takes prompts too; a trained model refuses them.
- Two more shapes for SAM3 and Nano Banana 3 classes: `output_type="obb"` (the rotated box around each mask) and
  `output_type="keypoint"` (one point at each mask's centre of mass). `BatchOutputType` names all five.
- `BatchQuote.max_classes` and `exceeds_max_classes`: the most a job searches for (32 prompts for Nano Banana 3) and
  whether these classes are past it.

### Changed
- `dataset(mode="text")` searches a class by its prompt and saves what it finds under the class's name; an `obb` or
  `keypoint` class is refused there with `ValueError` (the per-image text prompt returns polygons and boxes).

## [1.70.3] - 2026-12-13

### Changed
- The credit-estimate examples name Nano Banana 3, the platform's default image model since 2026-12-13:
  `image_generate_gemini_nano_banana_3` and `image_edit_gemini_nano_banana_3` in `client.credits.estimate`'s
  docstring, the CLI's `pictograph credits estimate` help and the agent tool's `operation` description (they named
  Gemini 3.1 Flash's pair, which still estimates). Nano Banana 2.1 has its pair too (`..._nano_banana_2_1`).

## [1.70.2] - 2026-12-12

### Changed
- `from_coco` reads an RLE mask at the cost of the mask, not of its photo: 1,000 small masks on one
  1440x1080 photo take 0.2 s where they took 5 to 12 s, the same polygons. Each mask was painted and
  scanned at the photo's full size, so a segment-everything file with thousands of masks took minutes.
- `decode_rle` refuses runs no mask has (an infinity, a length past 64 bits) with `ValueError`, as it
  refuses runs that do not cover the mask.

## [1.70.1] - 2026-12-11

### Changed
- Grayscale takes its chance. A bare `grayscale` op grayed EVERY variant (`p` 1.0), so a dataset
  augmented with it lost its colour images. `Grayscale()` and `{"op": "grayscale"}` are now a
  coin flip, like a flip (`p` 0.5); pass `p` for another share (`{"op": "grayscale", "p": 0.3}`
  grays about 30% of the variants, `p=1.0` every one).
- The CLI's `--grayscale` takes that chance: `pictograph augment dataset road-signs --grayscale 0.3`.
  A bare `--grayscale` is refused (it needs its value), as is a value outside 0 to 1.

### Fixed
- `build_ops` refuses a `p` that is not a number from 0 to 1, for every op. `p` 1.5 applied an
  op every time and `NaN` too, without a word; both now raise `ValueError` (the app's augment
  routes answer 400).

## [1.70.0] - 2026-12-08

### Added
- A search's best matches first. `explore.datasets()` / `explore.models()` (and `iter_*`, sync and async) and the CLI's
  `explore datasets|models --sort` take `"relevance"`, the order Explore calls "Best match": a name match, then a class
  the dataset holds or the model predicts by how much of it there is, then a tag by how many images carry it. It is
  the default with `search` now: `sort` defaults to `None`, which sends no order, and the API answers a search best
  match first and anything else newest first. Pass `sort="recent"` for the old order. A search still reads whole
  words (the app's search also reads the word being typed as the start of a word; the API's does not).

## [1.69.247] - 2026-12-08

### Changed
- `explore.datasets(search=)` / `explore.models(search=)` (and `iter_*`, sync and async) and the CLI's
  `explore datasets|models --search` say what a search matches since the API's change of 2026-12-08: whole words,
  never part of one, of a dataset's name, the classes it holds or the tags a meaningful share of its images carry (a
  tag naming an object only for a dataset that labels none: its classes say what it holds); of a model's name or the
  classes it predicts. "person" also finds "people", "pedestrian" and "human"; "car" is no longer found in "card".
  The calls themselves are unchanged, and the results keep `sort`'s order.

## [1.69.246] - 2026-12-05

### Added
- `pictograph local deployments|workflows start NAME --at-boot`: on a Mac, a service that starts at each boot with no
  one logged in, as you (an administrator's password is asked once). It takes an `rtsp://` stream or a video file.
- RTSP streams on macOS + Apple silicon (`--source rtsp://...`), decoded on the hardware, opened again when they drop.
- `health.metrics_dir`: each engine writes its numbers for Prometheus into node_exporter's textfile folder (rate,
  latency, drops, each output's deliveries and failures, `pictograph_local_up`).
- `pictograph local restart`: every service started again on this SDK's engine (after an upgrade, a Linux service
  keeps its engine image until it starts again; `doctor` names each one).
- `pictograph local uninstall` (`--keep-data`): every service, the engine's images and, asked first, the local home.
- `--gpu N` (or a GPU's UUID) on `pictograph local deployments|workflows run` and `start`: a Linux machine with several
  NVIDIA GPUs runs that deployment on that GPU alone (every deployment ran on the first one before). A service keeps its
  GPU through a restart and an upgrade.
- The local UI offers a Stream URL on a Mac too.

### Changed
- The engines are 0.1.3 on both platforms (the Linux + CUDA image `ghcr.io/pictograph-io/pictograph-local-cuda:0.1.3`).
- The Linux + CUDA engine image is trimmed to what a run uses (no kernel headers, compilers, profilers or GStreamer
  ugly plugins; Ubuntu's security fixes applied), scanned before each release (a fixable HIGH or CRITICAL
  vulnerability stops it), and signed with its SBOM attached: `cosign verify --key
  https://pictograph.io/keys/pictograph-local-cosign.pub ghcr.io/pictograph-io/pictograph-local-cuda:0.1.3`.
- A source is handed to the engine by its environment (a run) or a file of your own (a service), never its command
  line: every user of a machine can read a running program's arguments, and a camera's address can hold its password.
- `pictograph local ui` takes no `--api-key`: set `PICTOGRAPH_API_KEY` or run `pictograph login`.
- The local UI keeps its token for its tab alone (sessionStorage).
- The local UI's hub closes a connection idle for 60 s and takes at most 64 at once; the macOS engine's server likewise
  (64 connections, 10 s to finish a request, 1 MiB a message).
- On Windows every `pictograph local` command says it runs on macOS + Apple silicon and Linux + CUDA.

### Fixed
- A Linux + CUDA engine's container keeps no Docker log (`--log-driver none`): a service's stats line a second
  grew Docker's own log file without a cap.
- An export of a bundle from before versions could carry a model folder its manifest named outside the bundle.
- The macOS engine refuses a bundle whose manifest names a file outside its folder.
- The Linux + CUDA engine no longer prints a stream's password (an RTSP camera's address) on stdout or keeps it in a
  run's log folder; the macOS engine hides it too.

## [1.69.245] - 2026-12-04

### Added
- Pictograph local sends results to your systems: a bundle's `outputs` (`pictograph local deployments update NAME
  --outputs JSON|@FILE`) take webhooks (signed as Pictograph's), MQTT, TCP, UDP and files, and on Linux + CUDA also
  Kafka, Redis and AMQP. Each run's events go to every output; `streams` adds stats or frames. Secrets come from the
  environment or `pictograph local deployments secret set NAME KEY` (the value on stdin, kept 0600).
- `health`: a heartbeat to a URL of yours with alerts (the engine started, a source lost or back, a watchdog restart,
  an output failing), and a watchdog that restarts a stalled live run. A service runs with a 5-minute watchdog.
- Offline, every output and heartbeat must be on the machine's own network; none is ever Pictograph's platform.
- `pictograph local deployments rollback NAME`: a pull keeps the version before it. A pull or refresh never touches
  the files a running run holds, and `--keep N` sets how many versions stay.
- The air gap: `pictograph local deployments export NAME --output FILE` / `import FILE` (each file checked, no network
  or API key needed), and `pictograph local engine export` / `import` for the Linux + CUDA image.
- `pictograph local doctor --bundle FILE`: what to send support, never a key or a secret in it.
- `pictograph local doctor` on Linux + CUDA checks the NVIDIA driver's video libraries: `decoder` fails when NVDEC's
  (libnvcuvid) is missing, since the engine decodes video on the GPU alone, and `encoder` warns when NVENC's is missing
  (the live view needs it). Each names the driver package to install.
- (The workflows commands have the same.)

### Changed
- The macOS + Apple silicon engine is 0.1.2, signed with Pictograph's Developer ID and notarized by Apple: a camera
  service is asked for the camera once, not after every update.
- The Linux + CUDA engine image is 0.1.2, the macOS engine's version (one number for both): no x264 or FFmpeg code
  in it, its base pinned by digest. Video decodes and encodes on the GPU alone, so the driver needs its decode and
  encode libraries (a full driver install has both).
- A Linux camera is given to its container by its stable `/dev/v4l/by-id` name.
- The CLI refuses a Linux + CUDA model graph whose SHA-256 does not match the platform's.

### Fixed
- Log times are read correctly on Python 3.10 (Ubuntu 22.04's default).
- A pulled workflow fires its events (line crossings, zone entries and exits, dwell): its bundle compiled none.

## [1.69.244] - 2026-12-03

### Changed
- A training run or quote that names no GPU starts on the recommended one (`gpu_type="auto"`): the cheapest GPU the
  run's planned memory fits, estimated from the platform's measured runs, which is also the cheapest run.
  `client.training.create` and `quote` (and their async twins), `pictograph train start` and `quote` (`--gpu`), and the
  `train_pipeline` and `quote_training_run` agent tools all defaulted to `"a10g"`, so a run that named no GPU never met
  the estimate and started on an A10G its plan could exceed. Name `"a10g"`, `"a100"` or `"h100"` to choose one yourself.

### Fixed
- `training.create`'s docstring no longer describes the retired RF-DETR rule (an A100 or an H100 whatever the run
  needed).
- The bundled skill's training examples no longer pin `gpu_type="a10g"`.

## [1.69.243] - 2026-12-03

### Fixed
- The bundled skill's Live log example (`references/inference.md`, "What it logged") names each argument on a line of
  its own, as every other example the SDK ships does (1.69.241 and 1.69.242 wrote two calls on one line each).

## [1.69.242] - 2026-12-03

### Changed
- **`gpu_type="auto"` is the cheapest GPU the run's planned memory fits**, from THE VRAM estimate the server now fits
  to the platform's measured runs (the hand-calibrated anchors it replaced planned an older RF-DETR that took up to
  twice the memory, and an RF-DETR "performance floor" recommended an H100 whatever a run needed). The cheapest tier
  that fits is also the cheapest run: a faster tier never saves its price in time. A segmentation or keypoint plan
  reads the export's most crowded image; a run that ran out of memory raises its model's margin at once. The agent
  tool, the CLI's help, the bundled skill and the model's description say so.

### Added
- `TrainingQuoteTier.planned_mib`: what the run is planned to need on that tier (its estimate x margin x the
  allocator's fragmentation, plus the card's overhead); `pictograph train quote` prints it.

## [1.69.241] - 2026-12-03

### Added
- **`deployments.logs_summary` / `workflows.logs_summary`** (and `pictograph deployments|workflows logs-summary`): a
  Live log counted per bucket of time in one request - each bucket's frames, annotations, events, captures and status
  records, each class's frames and each trigger's events, every bucket of the window (the empty ones too) and the
  totals, as `LogSummary` (`LogSummaryBucket`, `LogCounts`). The server counts them from the log's light columns, so a
  day's summary costs about what one page of records does. `interval` sets a bucket's length (`"15m"`, `"1h"`, a
  `timedelta`); without it the window comes in about 200 buckets. It takes the log's filters (`since`, `until`,
  `kinds`, `classes`, `min_confidence`, `session`, `triggers`). The CLI prints a row a bucket (only the columns the
  window holds) and the totals, or the whole summary with `--json`.
- **`logs(..., order="newest")`**: the history newest first, the latest records at once (`--order newest`). A live
  connection stays oldest first.
- **`logs(..., annotations=False)`**: each record without its annotations and tags, which are most of what a frame
  weighs, so pages are several times lighter and faster; each record's new `summary` (`LogRecordSummary`) says how
  many annotations it held, which classes and the confidence range (`--no-annotations`, whose table shows them).
- **`logs(..., triggers=[...])`**: only these triggers' events and captures (`--trigger`).
- `since` and `until` take a Unix time too, in seconds or milliseconds (`1795111200`, as a number or as text), and a date
  (`"2026-11-20"`).

### Changed
- A history read asks for 100 records first, so the first records come at once, and then 1,000 a page, the most the
  API answers, so a long read takes fewer requests (it asked for 500 a page).

## [1.69.240] - 2026-12-03

### Added
- **`training.quote` estimates from the export's data** (the server's estimate, the one the app's training modal shows,
  was rebuilt on the platform's completed runs): `TrainingQuoteEstimate` adds `low_minutes` / `high_minutes` (most runs
  like this one land between them), `basis` (`"data"`: made from the export's images; `"config"`: they could not be
  read) and `dataset` (`TrainingEstimateData`: the training and validation images as the trainer splits them, their
  mean native size, annotations per image); `TrainingClassSupport.dataset` carries the same. The estimate itself now
  reads the images, their native size and annotations, the epochs, model size, resolution, batch and GPU - the rule it
  replaced read only `epochs` (2 minutes each, 10 to 60) and its median miss on the platform's runs was ~400%; held out
  by export, the new one's is ~22%, within 2x for ~92% of runs. A run is still billed once, on success, for the GPU time
  it used. `pictograph train quote` prints the new fields.

## [1.69.239] - 2026-12-03

### Fixed
- **`DetectionMetrics.mean_average_precision` and `macro_f1` average over the classes with ground truth**, as pycocotools
  averages AP (it skips a category with none). A class only the model predicts used to enter both means as a 0, so
  predictions scored against a set that labels fewer classes than the model knows read low: 8 classes found perfectly by
  a 50-class model read an mAP of 0.16 instead of 1.0. Such a class is still listed in `per_class` (its
  `average_precision` is `0.0`, its `support` 0) and its false positives still count in the pooled `precision`; a class
  with ground truth the model never finds still counts as 0. The server's model evaluations score the same way, and the
  `pictograph metrics evaluate` CLI prints these numbers.
- `EvalClassMetrics` and `EvalOverallMetrics` say so: a server row for a class with no ground truth carries no `ap` (read
  as `0.0`), and a semantic-seg row no `iou` / `dice`.

## [1.69.238] - 2026-12-03

### Fixed
- **Loading a keypoint model's `.pth` no longer warns that its class names disagree with the model record.** The check
  compared the checkpoint's object classes (the skeleton template's, e.g. `["head"]`) with the record's class list, which
  for a keypoint model is its joints, so every keypoint `.pth` load logged that the record "would have mislabelled every
  box" while every joint came out named right. A keypoint checkpoint is now compared with the record's keypoint schema's
  object classes; a detection or segmentation checkpoint with the record's classes, as before. A real disagreement still
  warns, and the checkpoint's names are still the ones used.

## [1.69.237] - 2026-12-03

### Fixed
- **A 16-bit or 32-bit grayscale image (near-infrared, thermal, depth, medical) reads as the platform shows it in
  every SDK reader**: `draw_annotations` (THE look), `Datasets.as_pytorch()`, the client-side `pictograph.augment` /
  `pictograph.tile` engines and `client.images.augment` / `tile`, and a Pillow image handed to a model's `predict`.
  Pillow's `convert("RGB")` clipped such an image to white; it now keeps a 16-bit image's high byte (what OpenCV, and
  so `predict` given a path or bytes, already read) and reads a 32-bit image by its range (`pictograph._image_depth`).
- **A TIFF with 32-bit float or integer samples can be predicted on**: OpenCV cannot open one, so `predict` (a path or
  bytes) read it through Pillow by the same rule instead of failing with "Could not read image".

## [1.69.236] - 2026-12-02

### Fixed
- **`client.batch.copy`'s docstring, its async twin's and `pictograph images copy --with-annotations`'s help say a copy
  keeps its image's split**, as it has since 1.69.231: the docstring said "never its split", and the other two named
  only the tags.

## [1.69.235] - 2026-12-02

### Changed
- **A bare filename in `client.auto_annotate.dataset(images=[...])`, its quote and the CLI's `auto-annotate dataset
  --images` is the image of that name at the dataset ROOT**, as on every per-image call: it named every image of that
  name in every folder, so one video frame's name annotated - and was billed for - each folder's frame of that name. A
  bare name that lives only in folders is a `NotFoundError` naming the paths to pass (`val/x.jpg`).

## [1.69.234] - 2026-12-02

### Added
- **A public dataset bigger than your plan imports what fits, and its rest later into the same copy**:
  `client.datasets.import_public(..., partial=True)` takes the images your plan has room for (each split in its share),
  and `into="<your copy>"` brings the images a copy lacks into it (after an upgrade) instead of making a second
  dataset; the CLI's `datasets import-public --partial` / `--into`. The result says `source_images` and `partial`. A
  refusal (`PaymentRequiredError`) now also counts your plan's storage, and its detail says how many images would fit
  (`fits_images`).

### Changed
- `batch.copy_to_dataset`: copies count toward your plan's image and storage limits like an upload (the platform now
  refuses one past them, before anything is copied); the docstring said they did not.

## [1.69.233] - 2026-12-02

### Changed
- **A deployment's or workflow endpoint's `pk_deploy_` token is read from `PICTOGRAPH_DEPLOY_TOKEN`**:
  `pictograph deployments predict` / `stream` and `pictograph workflows stream` / `watch` take it from the variable
  when `--token` is not given (`--token` still wins). A token on the command line lands in shell history and is
  readable by any user via `ps`; the account key already read `PICTOGRAPH_API_KEY` and a connector's source key
  `PICTOGRAPH_SOURCE_KEY`. A missing token names both, and a token's one showing at create names the variable.

### Fixed
- `gpu_type="auto"` was described as "the cheapest tier the config fits" everywhere (`training.create`, the CLI's
  `--gpu`, the agent tools, the bundled skill). For RF-DETR it is not: its speed floor gives an A100 to nano / small
  backbones and an H100 to larger ones and to keypoints, where it trains much faster at a higher price per minute.
  The words now say so (`pictograph train quote` shows the tier and each tier's cost).

## [1.69.232] - 2026-12-01

### Changed
- **Pictograph local's engine comes with the SDK on a Mac with Apple silicon**: `pip install 'pictograph[cli]'` installs
  `pictograph-local-engine` (0.1.1, pinned exactly) - there is no `[local]` extra to know to ask for (a Mac installed
  without it had no engine, and the local UI said it had no camera). The engine's wheel installs on every Mac with
  Apple silicon; where it cannot run, the SDK says why.

### Added
- **THE Run view's File tab in the local UI is the app's**: drop an image or a video on the stage, or Choose a file -
  copied into `~/.pictograph/local/media` (never off the machine; the same bytes kept once, the least recently used let
  go past 40 files or 20 GiB) and run from there (`POST /api/local/bundles/{kind}/{name}/media`). On a Mac an image is
  answered once, and again as its confidence moves (engine 0.1.1); a video plays on a loop. Run again runs the last
  file. A file the bundle's engine does not open is refused, in words, before a byte is copied.
- `pictograph local doctor`, the CLI and the local UI say when a Mac cannot run the engine: macOS before 26 (read
  from the kernel, never the compatibility version an older Python reads), an Intel Mac, or an Intel Python under
  Rosetta on Apple silicon (`EngineUnsupportedError`, exit 6).

### Fixed
- **A missing engine is said as itself, with the one command that brings it**: the fix is
  `pip install 'pictograph-local-engine==<the pinned version>'` and the docs link the guide's Install section
  (`https://pictograph.io/docs/pictograph-local#install`) - never `PICTOGRAPH_LOCAL_ENGINE`, a developer's variable,
  or the general installation page. The doctor, the CLI's errors, the hub's status (the engine's `state`: `ready`,
  `missing`, `unsupported`, `failed`, `none`) and the local UI's warning all say it.
- The local UI never reads a camera list the engine could not give as "This Mac has no camera": it says why, with
  Try again; a missing engine is its own card on every tab of the Run view.
- A pull or create on a Mac without the engine says it was not prepared, and why (it said "Pulled" alone).
- `pictograph local cameras` and the hub's camera list read the engine on any Mac (an Intel Python on Apple silicon
  read Linux's camera list and found none), and the V4L2 cameras on Linux (the hub asked the Mac's engine there).
- A Mac's local UI offers no Stream URL (its engine takes no RTSP stream yet): its camera card is its webcams; camera
  access off offers a file instead.

## [1.69.231] - 2026-11-30

### Fixed
- **A copy into another folder of the same dataset keeps the image's split** (`client.batch.copy`,
  `pictograph images copy --to /folder`), as a copy into another dataset already did: the report's `carried` names it.
  Without it, copies were split again on their own - a training run's split fill put copies of train images in val and
  test, while the app showed their originals' splits.

## [1.69.230] - 2026-11-30

### Changed
- **`images.bulk_tag` returns a `BulkTagResult`, not a count.** `processed`, `tags`, `added`, and three things the
  count never said: `failed` - each id that is not an image of the dataset, with the reason (and, for an image of
  another of your datasets, `dataset` and `path`: where it is); `not_tag_classes` - when adding, the tags no tag class of
  the dataset is named for, which the app's Tags panel does not show; and `classes_created`. New `create_classes=True`
  adds those tags as tag classes first, as the app's Tag picker does (sync and async).
- **`pictograph images tag`** prints the same report, warns about each tag that is not a tag class (with the fix),
  takes `--create-class`, refuses a non-id before any request, and exits 1 when an id was not tagged, like every bulk
  command. Its help says how tags and tag classes relate, and that `pictograph search tags` finds auto-tags.
- **`batch.copy` returns a `CopyResult`** whose `carried` says what the copies kept (`tags`, plus `annotations` and
  `stage` with `copy_annotations=True`); `CopyToDatasetResult.carried` is `annotations`, `tags`, `split` and `stage`.
  `pictograph images copy` reports it, and its help says a copy keeps its tags. `BatchFailure` gains `dataset` and
  `path` for an id that is an image of another of your datasets.

### Added
- **`pictograph classes list --type tag`** lists a dataset's tag classes: the names the app's Tags panel shows
  (`--type` takes any class type).
- **Every image the CLI prints carries its `path`** (`images list`, `get`, `upload`), and `images bulk-upload` lists each
  uploaded image's `id`, `path` and `directory_path` under the `dataset` they belong to: an id is what `images tag`
  and the bulk commands take, a path what `images get` takes.

### Fixed
- **An annotation of type `tag` says what to do.** A tag class labels whole images and is applied with `images.bulk_tag`
  (`pictograph images tag`); an annotation of type `tag` is refused with that, instead of pydantic's "does not match any
  of the expected tags". `annotations save` / `bulk-save` read "1 validation error for annotations".
- **Where an image's labels live**, in the docstrings and help of `Image` (`annotation_count`, `tags`), `images.get`,
  `annotations.get`, `classes add --type tag` and `search tags`: an image's tags are not annotations.

## [1.69.229] - 2026-11-30

### Added
- **Pictograph local on Linux with an NVIDIA GPU.** A CUDA bundle runs in the engine's Docker image,
  `ghcr.io/pictograph-io/pictograph-local-cuda:0.1.0`, pulled on the first run and pinned by its digest (TensorRT on a
  T4 or newer; NVIDIA driver 580 or later, Docker and the NVIDIA Container Toolkit). `pictograph local doctor` on Linux
  reports the image and the video devices.

### Fixed
- **Pictograph local's Linux engine, isolated**: the container runs as you, with no added privileges, a read-only
  root, its own network and only its bundle, log and source mounted; a source never rides a process's arguments; the
  local UI opens with a one-time code; a timed run under the CLI ends cleanly; a systemd service whose run ended is
  never marked failed.

## [1.69.228] - 2026-11-30

### Fixed
- **The local UI's "Add to this machine"** (`pictograph local ui`): it sits below the page's header at the page's own
  width, every column sorts on click, and it closes while a pull builds or downloads - the pull keeps going, the page
  follows it (an amber dot on "Add to this machine", its state in the dot's tooltip), lists the new bundle when it
  ends, and picks a running pull up again after a reload.
- **Pictograph local, tightened before wider use**: a service's settings are checked where every service starts, the
  local home is readable by you alone, a model's archive is capped, and the CLI's tables never print a control
  character.

## [1.69.227] - 2026-11-29

### Added
- **`pictograph local`: a deployment or a workflow on your own machine, offline.** `pictograph local deployments pull
  NAME` (or `create MODEL`, `workflows pull NAME`) keeps the platform's bundle in `~/.pictograph/local/`, prepared for
  this machine; `run NAME` runs it - a Mac's Neural Engine (FP16) or GPU (FP32) with Core ML - with the local UI at its
  run, or `--headless` printing the engine's lines as JSON; `start NAME` keeps it running as a launchd agent (macOS) or
  a systemd user unit (Linux), `stop NAME` ends it; `update`, `logs [--live]`, `bench`, `list`, `get`, `delete`;
  `pictograph local ui`, `cameras`, `doctor` and `mode offline|connected`. Every run's log is the cloud log's records,
  kept within a disk budget; the local UI's Analytics reads it offline. `pip install 'pictograph[cli,local]'` brings
  the Mac engine (the `pictograph-local-engine` wheel).
- `deployments.local_bundle`, `models.local_bundle` and `workflows.local_bundle`: what Pictograph local runs a
  deployment, a model or a workflow with (`LocalBundle`).

## [1.69.226] - 2026-11-29

### Added
- **A model's tag carries its confidence.** `Image.tag_confidences` lists each of the image's `tags` that a model set
  (a classifier's label, an anomaly model's verdict) with its confidence, as `TagConfidence(name, confidence)` - an
  annotation's own syntax. A tag a person set has none (1.0). Pictograph JSON exports write the same entries as
  `image_tag_confidences`, right after `image_tags`.

### Changed
- **One classifier rule everywhere.** `models.predict(...)` (sync and async), a loaded model's `predict` /
  `predict_batch`, and `pictograph models predict` (locally and with `--remote`) answer every class at or above the
  confidence, best first, or the best class when none clears it. `top_k=` only caps how many (it was 3 hosted and 1
  locally by default); the hosted call sends it only when given.

## [1.69.225] - 2026-11-29

### Changed
- **A classifier tags every class at or above the threshold by default.** `auto_annotate.batch(...)` (sync and async)
  sends no `top_k` unless one is given: with a classifier model, each image is tagged with every class whose
  probability reaches `confidence_threshold`, best first - or its single best class when none does. `top_k=` caps how
  many (it was `1` by default, one tag per image). The shared classifier decode takes `top_k=None` as no cap.

## [1.69.224] - 2026-11-26

### Changed
- **A PatchCore run names its backbone, and ResNet-18 is the default.** `training.create(...,
  pipeline_type="patchcore")` trains on ResNet-18 - a memory bank a quarter as wide (384 dimensions), its distances a
  quarter the cost: realtime, and the size for a phone - labelled `PatchCore-R18`; `config={"backbone":
  "wide_resnet50_2"}` trains on anomalib's default (finer regions), labelled `PatchCore`. Another backbone is refused
  with the two named.

### Fixed
- **The vendored PatchCore converts to Core ML.** Its patch distances' floor is written `0.0` where anomalib writes
  `0`: the same value on a float tensor and the same ONNX graph, and the form coremltools takes (it refused the integer
  bound on a float tensor).

## [1.69.223] - 2026-11-25

### Fixed
- **An EfficientAD model halved for an FP16 graph stays half.** The vendored `imagenet_norm_batch` built its ImageNet
  mean and standard deviation as float32, promoting a half input back to float32 at the networks' entry (a float input
  against half weights is refused). Its constants now take the input's dtype: bit for bit anomalib's at float32 (a test
  holds it), half in and half out at FP16.

## [1.69.222] - 2026-11-25

### Fixed
- **`deployments.connect(..., task="anomaly_detection")` type-checks.** Every other task had its typed overload on
  `Deployments.connect` and `DeploymentClient`; anomaly detection matched none (mypy: no overload variant), though the
  call worked. It narrows to `DeploymentClient[AnomalyResult]` now, and a test holds every task in `TaskName` to its
  overload on both.

## [1.69.221] - 2026-11-25

### Changed
- **`pictograph models versions` shows what an anomaly model's training measured until it is evaluated.** Its run
  measures no AUROC (an evaluation writes the headline), so its row's metric was empty: it is the final loss
  (EfficientAD) or the memory bank (PatchCore, a whole count) now, and the evaluation's AUROC once one has run.

## [1.69.220] - 2026-11-25

### Fixed
- **The CLI starts on every typer the SDK accepts.** `pictograph deployments predict --anomaly-map` (1.69.218) was
  typed `Literal["png", "float16"]`, and typer builds every command when the CLI starts: on typer 0.12 - 0.18 (the
  SDK accepts `typer>=0.12`) EVERY `pictograph` command failed before it ran ("RuntimeError: Type not yet supported").
  The flag is a plain option checked in the command now (`png` / `float16`, any case; a bad value exits 6, `INVALID`,
  before any request), and a test holds every command's parameters to no `Literal`.

## [1.69.219] - 2026-11-25

### Added
- **Evaluate an anomaly model.** `model_evaluations.create` / `evaluate` take its assignment - `normal_tags` and
  `anomalous_tags` (the export's tags that mark normal and anomalous images) and `mask_classes` (classes whose polygons
  and boxes outline the anomalies; `[]` scores no pixels) - and `ModelEvaluation.anomaly_metrics`
  (`EvalAnomalyMetrics`) holds what came back: the image AUROC, AUPR, ROC and PR curves, the operating point and the
  confidence that maximizes F1, a breakdown by tag (`EvalAnomalyTagMetrics`: per category, per defect type), and with
  mask classes the pixel AUROC, AUPR, AUPRO, precision, recall, F1 and IoU. The overall metrics say `tn`, `auroc` and
  `average_precision`; a worst or best image its `anomaly_score`. `pictograph models evaluate --normal-tag
  --anomalous-tag --mask-class` (each repeatable) and `--no-mask`; `pictograph models evaluation` prints them.
- A deployment stream's frames from an anomaly model carry its score and decision (`DeploymentStream.frames()` gives
  an `AnomalyResult`, its label from the record's tag).

## [1.69.218] - 2026-11-25

### Added
- **Run anomaly models locally.** `get_model(..., task="anomaly_detection")` / `load_model(...)` return an
  `AnomalyModel` in every format (`onnx`, `pte`, `engine`, `pytorch`, `safetensors`), and its `predict` an
  `AnomalyResult`: `label` (normal or anomalous at the model's calibrated threshold) and `label_confidence`, `score`
  (normalized, 0-1; the image is anomalous when it is over `confidence`, default 0.5 = the calibrated threshold),
  `is_anomalous`, the anomalous regions as `predictions` (polygons, each at its highest score), and, when asked, the map
  (`predict(..., anomaly_map="png" | "float16")` -> `AnomalyMap`, `.to_array()`). The model's calibration comes from its
  `config.json`; a model without one is refused, never guessed.
- `DeploymentClient.infer` / `infer_raw` take `anomaly_map=`, and `pictograph deployments predict` takes
  `--anomaly-map`. `pictograph models predict` prints an anomaly model's label, score and decision, then its regions.
- `ModelPredictResult.anomaly_score` / `is_anomalous` - an anomaly model's answer from hosted test inference
  (`models.predict`); `None` for every other model type.

### Fixed
- An anomaly model's image is resized exactly as the model was trained on, on every machine: the resize is x86
  OpenCV's INTER_LINEAR computed in integer arithmetic, not the local OpenCV build's (an arm64 or 5.x build differs by
  one level in about a sixth of the values, which an anomaly model scores).
- On a Mac, `device="auto"` and `"mps"` run an anomaly model in fp32: Core ML's default form computes in fp16, which
  moved a PatchCore score by 0.14 against a calibrated threshold.

## [1.69.217] - 2026-11-25

### Added
- **Anomaly detection, the sixth task.** `Model.model_type` accepts `"anomaly_detection"`, `PipelineType` the two
  anomaly pipelines `"patchcore"` and `"efficientad"`, Explore's `PublicModelType` and the CLI's
  `explore models --task` the task, and the agent tools' training pipeline argument both pipelines. An anomaly run
  trains on the export's images carrying its `normal_tag` (both models learn normal images only) and labels what it
  finds with its `anomaly_label` (default `"anomaly"`):
  `client.training.create("parts", "parts-v3", pipeline_type="patchcore", name="parts-patchcore",
  config={"normal_tag": "good"})`. Listing a project's or Explore's models no longer fails on an anomaly model (an
  older SDK refuses its `model_type`).
- The inference definitions of PatchCore and EfficientAD, from anomalib 2.7.1 (Apache-2.0, its NOTICE beside them): the
  modules a trained anomaly model is rebuilt from, and the decode its outputs are read with (its label, its score, its
  anomalous regions, its map), which the platform's engines share.

## [1.69.216] - 2026-11-20

### Changed
- The older log methods (`workflows.run_log`, `iter_run_log`, `run_log_summary`, `live_log`, `iter_live_log`,
  `live_log_summary`, sync and async) say they are the old names of `logs` in their help, the way every kept old name
  does, so the docs document `logs` alone. They work exactly as before.

## [1.69.215] - 2026-11-20

### Added
- **`logs(..., cursor=)`** (deployments and workflows, sync and async) and the CLI's `--cursor`: a read resumes
  after a record's cursor, or reads what a live connection's `gap` stood for -
  `client.deployments.logs("loading-dock", cursor=gap_record.gap.backfill, until=gap_record.time)`. A gap's
  `backfill` starts at the earliest record time of what the connection missed (the history runs in record time, a
  live connection in arrival order), so that read holds records the connection did carry too: keep each once by
  **`LogRecord.identity`**, new - one record's identity wherever it was read (a history page, a live connection, a
  webhook), though a live record's `cursor` also says where it arrived.

### Changed
- A record's `source.device` says which device ran it: `cloud`, `ios` (an iPhone) or `browser` - stamped by the
  server from what the stream's session was opened for - and `edge` only for a device it was not told of.
- A stream's `status` records say each change of its state: `running` (its frames coming), `paused` (its engine
  runs and its source sends none), `stalled` (nothing heard for 30 s), `ended` with `reason` (how it ended: its
  runner's words, or `lost` after 10 minutes of nothing). The `session.status` webhook (opt-in, by name, under the
  endpoint's deployments and workflows filters) carries each one.
- `logs(live=True)` raises `PaymentRequiredError` (`insufficient_credits`) when this month's Live log is past the
  plan's allowance and the compute budget - THE credit gate's answer; raise the Budget and open it again. A live
  connection is ended and reopened by the server every two minutes now, exactly where it stood.

## [1.69.214] - 2026-11-20

### Added
- **The Live log, live**: `client.deployments.logs("loading-dock", live=True)` and `client.workflows.logs(...,
  live=True)` (and `async for` on an `AsyncClient`) give a deployment's or workflow's records as they arrive, from every
  session and device, for as long as you loop - the API's live connection (Server-Sent Events), filtered by the
  server exactly as a history read (`kinds`, `classes`, `min_confidence`, `session`, `every`). With `since`, the
  history from then first, then live, each record once. The connection is opened again from its last event's id
  whenever it drops or the server ends it (every few minutes): nothing lost or seen twice, and the caller never sees
  it; a refusal to retry (429, 5xx) is waited out, a refusal of the request (403 `live_connection_limit`, naming the
  plan's live connections and the way up; 404; `frames_not_logged`) is raised. A `gap` record stands in for records a
  connection could not carry (`gap.missed`, `gap.backfill`).
- **`pictograph deployments logs <name> --live`** and `pictograph workflows logs <name> --live` (`-f` / `--follow`)
  print each record as it arrives - a row, or a JSON line with `--json` - until Ctrl-C (or `--limit`).
- `parse_sse(..., positions=True)` (and the transports' `stream_sse(..., positions=True, read_timeout=...)`) yield
  an event of an id alone, which moves a client's `Last-Event-ID`.

### Changed
- `logs(live=True)` no longer raises `NotImplementedError`; `live=True` with `until` is a `ValueError` before any
  request (a live connection has no end).
- **One name reads a log: `logs`.** A run's records are `client.workflows.logs(workflow, session=run_id)`, a
  workflow's endpoint's are `client.workflows.logs(workflow)`. The older `workflows.run_log` / `iter_run_log` /
  `run_log_summary` / `live_log` / `iter_live_log` / `live_log_summary` (sync and async) and the CLI's
  `workflows log` / `workflows live-log` keep working exactly as before, for code written with them, and leave the
  help and the docs.

## [1.69.213] - 2026-11-20

### Added
- **`pictograph webhooks create` and `update` take `--filters`**, as JSON or `@file.json`: what the Live log's
  `deployment.frames` and `capture.saved` send (`deployments`, `workflows` by name, `classes`, `min_confidence`,
  `every`), checked as `webhooks.create(filters=)` checks them, before any request; `'{}'` clears them on `update`.
  `create` prints the endpoint's filters.

### Changed
- `deployments.logs` and `workflows.logs` (sync and async) type `since` and `until` as `str | datetime | timedelta`,
  the forms they take, where they named an internal alias.
- A Live log record keeps a whole number whole: a stats record's latency count (`n`) and an event's count values are
  `int`, as the API sends them (they read as `7.0`).
- `pictograph deployments logs --live` (and `-f`, `--follow`) says to read the history with `--since` and `--until`,
  the CLI's flags, where it named the SDK's arguments.

## [1.69.212] - 2026-11-20

### Added
- **The Live log: a deployment's or a workflow's log, read by name.** `client.deployments.logs(name)` and
  `client.workflows.logs(name)` (and on `AsyncClient`, `async for record in client.deployments.logs(name)`) read
  every session's and every device's records - a cloud predict or stream, a browser's or an iPhone's edge run -
  oldest first, page by page as you loop: you loop over records, never pages. Each is a `LogRecord`, one shape for
  every kind: `frame` (its `annotations` as the SDK's annotation types, a classifier's `tags`), `event` (a workflow's
  trigger firing: its name and its values in words), `capture` (an image a stream captured: `record.capture.download(
  path)` saves it from its signed URL, good for 15 minutes), `stats` and `status` (a stream that ended). Each carries
  its `time`, `deployment` or `workflow`, `session` (a stream's id, or a workflow run's), `source`, `model` and `frame`,
  and a `cursor`: its identity, the same on every page and in every webhook.
- **The filters are the server's:** `since` / `until` (`"now"`, a duration ago such as `"10m"` or `"1h30m"`, an ISO
  8601 time, a `datetime` or a `timedelta` ago; an hour by default), `kinds`, `classes` and `min_confidence` (each
  record carrying only its matching annotations), `session` and `every` Nth frame. Every argument is checked when
  `logs()` is called, before any request. `kinds=["frame"]` on a plan that logs no frames raises `ForbiddenError`.
- `live=True` - a live connection to the log - is reserved: it raises `NotImplementedError` until it is available.
- **The CLI:** `pictograph deployments logs <name>` and `pictograph workflows logs <name>`, with `--since`, `--until`,
  `--kind`, `--class`, `--min-confidence`, `--session`, `--every`, `--limit`, `--json` (one record a line, for `jq`)
  and `--download DIR` (each capture's image). A table by default.
- **Webhook filters for the Live log's webhooks** - `deployment.frames` (a deployment's frames, a delivery for each
  second of a stream) and `capture.saved` (an image a stream captured, saved into its dataset), each carrying
  `LogRecord` records: `webhooks.create(..., filters=)` / `webhooks.update(..., filters=)` take `deployments`,
  `workflows` (by name), `classes`, `min_confidence` and `every`; `WebhookEndpoint.filters` reads them back. These two
  event types go only to an endpoint that names them.

## [1.69.211] - 2026-11-19

### Changed
- **A model's files download in 8 MiB byte ranges.** `models.download` and `models.download_file`, their async twins,
  and everything built on them (`pictograph models download` / `download-file`, the agent tool, `get_model`) fetch a
  file in 8 MiB `Range` requests: the first alone, then three at a time, each on its own connection and written straight
  into the `.part` file at its offset. Pictograph's CDN caches a large model file by its ranges, so a file fetched
  before comes from the CDN. A server that does not serve ranges is read in one request, as before.
- **A dropped range is asked for again** under the client's retry policy (`max_retries` and its backoff). A connection
  lost mid-download used to fail the whole download with a bare `httpx` error; a range that never arrives now raises
  `NetworkError`.
- **What arrives is checked before it lands.** Each range must be exactly the bytes asked for (a `206` whose
  `Content-Range` matches, carrying that many bytes), of a file whose size and `ETag` stay the same from range to range;
  anything else raises `ApiError` and leaves nothing at `output_path`. When `download_file` reads the model's file list
  to resolve `version`, a file of another size than the list gives is refused too.
- `progress` receives the file's size as `total_bytes` from the first range (it was `0` whenever a large file came
  without a `Content-Length`), never goes backwards when a range is asked for again, and is called from the calling
  thread.
- Requests for a model's file send `User-Agent: pictograph-python/<version>` (`pictograph-python-async/<version>` from
  `AsyncClient`), and still never the API key.

## [1.69.210] - 2026-11-18

### Fixed
- **Local inference reports nothing to Microsoft.** ONNX Runtime 1.30 and newer send telemetry by default: importing it
  wrote a device id and an event store under your home directory and queued events for Microsoft. Importing
  `pictograph` now sets `ORT_DISABLE_TELEMETRY=1` for the process, before any SDK module imports the runtime, and every
  SDK path into the runtime calls `onnxruntime.disable_telemetry_events()`. To keep Microsoft's telemetry on, set
  `ORT_DISABLE_TELEMETRY=0` before importing `pictograph`.

## [1.69.209] - 2026-11-15

### Changed
- `deployments.edge_stream`, `EdgeStreamSession` and `pictograph deployments edge-stream` describe where the stream
  runs in the docs' own words (the browser's edge engine).

## [1.69.208] - 2026-11-15

### Fixed
- `Deployment.live_outputs` is typed `LiveOutputCounts | None` from the moment the module loads (its model is now
  defined before `Deployment`): its field read as an unresolved forward reference until a deployment was first parsed.

## [1.69.207] - 2026-11-15

### Added
- **A deployment's stream writes its Passive capture.** `DeploymentClient.open_stream(..., outputs={"passive_capture":
  {"dataset": "Yard", "every_s": 10}})` on a model's deployment saves a frame every `every_s` seconds - with the model's
  predictions on it - into a dataset folder (`directory`, `new_folder_each_run`), as a workflow's stream does;
  `DeploymentStream.outputs` answers what it writes. A deployment has no events: Passive capture is all it writes (the
  API refuses anything else in its words). `Deployment.live_outputs` counts what its streams saved (and why a frame was
  not).
- **`client.deployments.edge_stream(deployment, outputs=...)`** (and its async twin): a stream of an EDGE deployment, to
  run it yourself in the edge engine - its spec, its model's ONNX graph and config, its outputs as resolved, its own
  token, where its events go and its log (an `EdgeStreamSession`). An output a deployment cannot write raises
  `ValueError` before any request.
- CLI: `pictograph deployments stream --outputs` and `pictograph deployments edge-stream [--outputs]`.

### Changed
- `WorkflowEdgeSession`, `WorkflowEdgeModel` and `WorkflowLiveOutputs` are now the workflow forms of the shared
  `EdgeStreamSession`, `EdgeStreamModel` and `LiveOutputCounts` (the same fields).

## [1.69.206] - 2026-11-15

### Added
- **A stream's confidence, moved while it runs.** `DeploymentClient.open_stream(..., confidence=0.3)` opens a stream
  at that confidence (every whole-frame model's; absent: the deployment's own - a workflow's, each Model block's), and
  `DeploymentStream.set_confidence(value)` moves it from the next frame, returning the confidence the stream runs at
  (the endpoint holds it to at least 0.01). `DeploymentStream.confidence` says where it is now. A Crop block's models
  and a class with its own threshold keep theirs; a Filter block's minimum still applies. An endpoint from before
  raises `ConflictError` (`confidence_unavailable`) - open the stream again with `confidence=`.
- A workflow file run's live view moves its run's confidence the same way: `client.workflows.watch_run(run, ...)`
  then `set_confidence(value)`.
- **`client.workflows.run(..., confidence=0.4)`** (and `invoke`, and their async twins): every whole-frame model's
  confidence as the run starts, any input.
- CLI: `pictograph deployments stream --confidence`, `pictograph workflows stream --confidence`,
  `pictograph workflows run --confidence`, and `pictograph workflows watch RUN --confidence` (moves a running run's).
- A confidence that is not over 0 and at most 1 raises `ValueError` before any request.

### Fixed
- **An FP16 ONNX graph no longer crashes the local runner on some ONNX Runtime builds.** On x86, onnxruntime 1.24 -
  1.28 and 1.30 crashed the process while building a session for a dynamic-batch FP16 ViT (its `MatmulTransposeFusion`
  optimizer). `pictograph.inference` now builds every FP16 graph's session without that one optimizer (the same
  numbers: its Transpose and MatMul run as two nodes); every other graph keeps all of them.

## [1.69.205] - 2026-11-15

### Changed
- **Edge deployments and edge workflows run at FP16 unless told otherwise.** `client.deployments.create(model,
  environment="edge")` with no `precision` runs it at `"fp16"`; a model with no FP16 ONNX graph yet has one built
  for it first (a minute or two, never billed), the deployment `provisioning` until then (`engine_build` reports
  the build) - wait with `wait_until_active`. A cloud deployment given no precision still serves `"fp32"`.
  `precision` now defaults to `None` on `create` (sync and async): the server applies each environment's default.
  An edge workflow's Model block that names no precision runs at FP16 too.
- `pictograph deployments create --precision` defaults to the environment's (`fp32` in the cloud, `fp16` on the
  edge), and `--wait` on an edge deployment waits for its FP16 graph's build.
- The `create_deployment` agent tool's `precision` is optional the same way.

### Added
- `EdgeSession.fallback` and `WorkflowEdgeModel.fallback`: the version's FP32 graph, which a GPU without 16-bit
  shaders (WebGPU's `shader-f16`) runs instead of an FP16 one (None when there is nothing to fall back to).

## [1.69.204] - 2026-11-15

### Added
- **Edge workflows.** `client.workflows.create(name, ..., environment="edge")` makes a workflow that
  runs in the browser of whoever opens its Run view, on that device's own GPU (WebGPU: Pictograph's
  engine compiled to WebAssembly). Nothing is deployed, held or billed for compute; its streams are
  its runs. A compute, region or autoscaling setting given for it raises `ValueError` before any
  request, and no endpoint token comes back. `WorkflowEndpoint.environment` says `"cloud"` or
  `"edge"`; an edge workflow's endpoint has no URL, token, region or GPU, and runs no file or dataset
  run (a cloud workflow's).
- **`client.workflows.edge_session(workflow, outputs=None)`** (and its async twin) opens a stream of an
  edge workflow to run yourself (`WorkflowEdgeSession`, `WorkflowEdgeModel`): its compiled spec, each
  model's ONNX graph (a URL good for 60 minutes, and the key to cache its bytes by) and config, its
  outputs as resolved (Event capture, Passive capture, a webhook), its own token (good until
  `expires_at`), where its events go (`events_url`), its log and its watermark. An `annotated_video`
  output raises `ValueError` before any request: an edge stream is never recorded.
- `pictograph workflows create --environment edge` and `pictograph workflows edge-session <workflow>
  [--outputs ...]`; the printed endpoint names its environment.

### Changed
- `client.workflows.connect` refuses an edge workflow in words (it has no endpoint to connect to,
  `EDGE_WORKFLOW_NO_ENDPOINT`), so `pictograph workflows stream` does too.

## [1.69.203] - 2026-11-15

### Added
- **`pictograph deployments edge-session <deployment>`** prints what a browser runs an edge deployment
  with (`client.deployments.edge_session`), so the CLI mirrors the SDK here too.

### Changed
- The edge docstrings, and `connect`'s refusal of an edge deployment, no longer point at a browser
  engine you cannot install: an edge deployment runs from its Run view in the app, and
  `edge_session` reads what that browser runs it with.
- `pictograph deployments create --help` names the edge (`--environment edge`).

## [1.69.202] - 2026-11-15

### Added
- **Edge deployments.** `client.deployments.create(model, environment="edge", precision=...)` deploys
  a model to run in the browser of whoever opens it, on that device's own GPU (WebGPU: Pictograph's
  engine compiled to WebAssembly). It is `active` at once, holds nothing and bills
  nothing for compute; it takes only a precision its model has an ONNX graph at - a region, GPU,
  scaling or request ceiling given for it raises `ValueError` before any request - and returns no
  token (`CreatedDeployment.auth_token` is `None`). `Deployment.environment` says `"cloud"` or
  `"edge"`.
- **`client.deployments.edge_session(deployment)`** (and its async twin): what a browser runs an edge
  deployment with - its ONNX graph (a URL good for 60 minutes, and the key to cache its bytes by),
  the config the engine reads it by, its inference defaults, the look its live view is drawn in and
  its log (`EdgeSession`, `EdgeGraph`, `EdgeLog`).
- `pictograph deployments create --environment edge`; the agent tool `create_deployment` takes
  `environment`.

### Changed
- `DeploymentClient` is never built for an edge deployment: `deployments.connect` raises
  `ValueError` saying it has no endpoint and where it runs instead.

## [1.69.201] - 2026-11-14

### Fixed
- **`pictograph auto-annotate dataset --help`** said `images list --min-confidence-lt 0.5` lists
  "the least certain first". It is a filter: it lists the images whose drafts scored under 0.5,
  newest first.
- **The README's shell walkthrough runs as written**: `train start` names the model
  (`--name road-signs-detector`), so the `models download` after it finds it; the shell drafts the
  whole dataset with both classes, as the Python version does. Its links work on PyPI (they were
  relative). It says which methods have no async twin and which bulk calls take image ids.
- **`benchmarks/load_bench.py`** downloaded by image id, which `images.download` stopped accepting
  in 1.69.188: every request of the storm failed silently and the p95 delta measured nothing. It
  downloads by path now; the benchmarks README covers `inference_bench.py`.
- **The Claude Code plugin's "Where your data goes"**: a workflow given a URL hands the link to
  Pictograph to download (the rest fetch on your machine), uploads go to a signed storage URL, and
  a public dataset is mirrored to Hugging Face unless `--no-hf-mirror`. It also gives the install
  line for Claude Code older than 2.1.275.
- `CONTRIBUTING.md` (the type check needs the inference extra and PyTorch; CI's real matrix; the
  changelog header format a test enforces), `SECURITY.md` (only the CLI reads
  `~/.pictograph/config.toml`) and the examples table (`models.predict` is free) are accurate.

## [1.69.200] - 2026-11-10

### Fixed
- **The CLI starts again with Typer 0.29** (released 2026-11-09, which a new
  `pip install 'pictograph[cli]'` installs): every `pictograph` command, `--help` included,
  crashed at startup with `TyperOption.__init__() missing 1 required keyword-only argument:
  'type_descriptor'`. The `--json` flag every JSON-only command accepts is now built by Typer
  itself (`typer.Option` + `typer.main.get_command`), never with Typer's internal parameter
  class. Tested with Typer 0.27.3, 0.28.0 and 0.29.0.
- **A JSON usage error names its option again under Typer 0.29**: `details.param` (for example
  `'--limit' / '-n'`) was `null` for every bad value, because Typer 0.29's parameters name
  themselves without a context.

## [1.69.199] - 2026-11-09

### Fixed
- **`DeploymentClient.open_stream`** (and a workflow endpoint's `connect(...).open_stream`, and
  `pictograph deployments stream` / `workflows stream`) keeps asking while the deployment's GPU is
  being found: a `503` `deployment_starting`, which the deployment now answers after about 25
  seconds, is asked again for up to four minutes (`STARTING_WAIT_S`), no longer only
  `max_retries` times. 30 seconds into the wait the deployment's fallback elsewhere in the US is
  asked too. `max_retries=0` still asks once. The error's words no longer say "two minutes".

## [1.69.198] - 2026-11-09

### Changed
- **`SubscriptionTier`** lists the five standard plans again. `Organization.subscription_tier`
  still reads any other plan as a plain string (1.69.197's fix).

## [1.69.197] - 2026-11-09

### Fixed
- **`organizations.me()` and `organizations.update()` for an organization on a custom Enterprise
  plan** raised a `ValidationError`: `Organization.subscription_tier` took only `free`, `core`,
  `pro`, `team` and `enterprise`. It now takes any other plan as a plain string, so such a plan,
  or one added later, reads as itself.
- **`Organization`'s limits and legacy credit fields** are documented as what the API now returns:
  `max_users`, `max_images` and `max_storage_bytes` are the plan's limits (the ones the API
  enforces), and `credits_remaining` / `credits_monthly_allowance` are deprecated whole-dollar
  copies of the wallet `credits.balance()` reads.
- **Result-model descriptions**, which the docs render: an annotation's `name` no longer says it
  must match one of the dataset's classes (the API stores any name; use one of them);
  `Notification.type`'s examples are real types (`training_completed`, `export_completed`);
  `CreatedDeployment.auth_token` no longer points to the deployment's settings, where the token is
  not; `CreditBalance.included_remaining_micro_usd` includes prepaid credit, not only the
  allowance; `OrganizationMember.id` names the methods that take it (`update_member_role`,
  `remove_member`). Notes meant for this package's own tests ("cheap to construct in fixtures"),
  internal terms and repeated units are gone; `WorkflowWrittenWebhook`, `WorkflowWrittenAnnotations`,
  `WorkflowWrittenEventCapture` and `WorkflowWrittenPassiveCapture` have docstrings of their own.

### Added
- **`workflows.validate(..., outputs=...)`** (sync and async) and `pictograph workflows validate
  --outputs`: check what a run would write, as `run` takes it, against the input it would run on.
  The API already checked them; the SDK had no way to send them.

## [1.69.196] - 2026-11-09

### Fixed
- **The public repository's CI** type-checks with the `inference` extra installed (PyTorch's CPU
  build), as the main repository's does. It had been red on every release since at least October 30,
  on two errors in the vendored RF-DETR code that appear only without PyTorch.
- **The wire-contract test** runs from a scratch working directory and gives `upload_from_directory`
  the fixture images, so it passes on a fresh checkout and writes nothing into the repository.

## [1.69.195] - 2026-11-09

### Fixed
- **`annotations.save`** (sync and async) says what the API refuses: an annotation in the wrong
  shape, or a value it cannot store (a NaN or infinite number, a NUL character). It said a class
  the dataset doesn't have is refused; the API stores it as given, so add the class first
  (`datasets.update`).
- **`PaymentRequiredError`** links to the section of the Credits page about it; its link was to a
  page that doesn't exist. Its fix names where credits are bought (Settings → Usage) and plans
  changed (Settings → Plan): there is no Settings → Billing. `upgrade_url` is documented as the
  link it now is (the API sends a full link to Settings → Usage, not the bare path
  `/settings?tab=billing`).
- **`ForbiddenError`'s fix** names the role a call needs: `member` for most creates and updates,
  `admin` for most deletes and to manage members, invites, keys and settings (it said every write
  needs admin or owner), or a plan that includes the feature. It links to the role table.
- **`search.by_tag`** documents the `ValueError` it raises before sending when no tag is given,
  not a `ValidationError`. Its example, the CLI's, and the `search_by_tag` agent tool's use tags
  the auto-tagger assigns (`highway`, `parking lot`, `night`, `fog`); `outdoor`, `urban`, `blurry`
  and `low-light` never matched anything.
- **Webhooks**: the docstrings write the app's menu path `Settings → Webhooks`, like every other
  path; the webhook models list all five event types (`workflow_run.events` was missing).
- **CLI**: `organizations invites --status` lists `declined` (the API now filters by it); the
  hint after auto-annotating says to start with the drafts scored under 0.5 (a filter, not an
  order), as the bundled skill now does; `search`'s examples address an image by its path.
- **README** lists the `executorch` and `tensorrt` extras.
- **The public repository** drops two empty `.part` files a test run had left in it; the
  test downloads into a temp directory now.

## [1.69.194] - 2026-11-04

### Changed
- **A pose wears its classes' colors** (`draw_annotations` with `keypoint_templates`): each joint
  its own class's color and each bone its pose class's - the same for every person, as a tile and
  the hosted engine draw it - where it was one palette color per person. `look={"bone": {"color":
  "instance"}}` keeps one color per person.
- **A keypoint is in proportion to the image**: 3 px at a 640 px longer side, 6 at 1280, 9 at 1920
  (`look.point.radius` 9, px at 1080p; it was 4.5, floored to 3 px up to 1280, so a 720p frame's
  dot was half a 640 image's). An image of 640 px or less draws exactly as before.

## [1.69.193] - 2026-11-04

### Added
- **`datasets.update(dataset, hero_images=["train/a.jpg", "b.jpg"])`** (sync and async): pin up
  to 6 of the dataset's images, by path, as the ones shown for it on every card and page
  (Explore, pictograph.io, its Hugging Face banner), in that order; `hero_images=[]` goes back
  to automatic (the best-annotated images). `datasets.get` answers them as
  `Dataset.hero_images` (paths, in order; `[]` = automatic).
- **CLI: `pictograph datasets update DATASET --hero-image train/a.jpg --hero-image b.jpg`**
  (repeatable, in order) and `--hero-automatic`.

## [1.69.192] - 2026-11-04

### Added
- **CLI: `pictograph datasets embed DATASET --shard 1 --shards 3`** - one shard of the missing
  images, as `datasets.backfill_embeddings(shard=, shards=)` (1.69.191) takes; a half-given or
  out-of-range shard is refused before any request.

## [1.69.191] - 2026-11-04

### Added
- **`datasets.backfill_embeddings(dataset, shard=, shards=)`** (sync and async): one shard
  (`shard` of `shards`, at most 3) of the images missing an embedding. The backfill queues the
  first images still missing, so two loops over one dataset queued the same images; a shard
  each gives parallel loops disjoint work, one embedding container each - a large backlog
  embeds up to 3x faster. Without them, the call is unchanged.

## [1.69.190] - 2026-11-04

A dataset split can be set on many images in one call: one request per 100,000 images, where
`images.set_split` is one request per image. An import that keeps its source's train / val split
(COCO's val2017, the Hand Keypoints validation set) needed it.

### Added
- **`batch.update(dataset, images, split="train" | "val" | "test")`** (sync and async) assigns the
  images' split; **`clear_split=True`** unassigns it (not with `split=`). It combines with
  `status=` / `display_name=` / `is_archived=` in one request. The server writes it through the
  same split RPC as the app's split verb.
- **CLI: `pictograph images set-split DATASET --to val`** (`train` / `val` / `test` / `none`), with
  the selection flags of `set-status` (`--images`, `--from-file`, `--directory`, `--status`,
  `--split`, `--all`, `--dry-run`). One image is still `pictograph images split`.

## [1.69.189] - 2026-11-03

A model evaluation runs on the model's TensorRT engine, at the precision and on the GPU you
choose - the engine a deployment of it serves - in a container of its own, over the export as it
was built. It ran inside the API until now, and a large export could take the API down with it.

### Added
- **`model_evaluations.create(..., precision=, gpu=)`** (and `evaluate`, sync and async): the
  precision of the model's TensorRT engine (`"fp32"` / `"fp16"`) and the GPU it runs on (`"t4"` /
  `"l4"`). Each is sent only when you choose it; the server's defaults are fp32 on a T4. A model's
  first evaluation on a GPU at a precision builds that engine first (not billed): the evaluation
  is `pending` meanwhile, and its new `engine_build` says so.
- **`model_evaluations.compute_options()`** -> `EvaluationComputeOptions`: each GPU with its memory
  and an hour of it at the Compute rate an evaluation is billed at, each precision, the default.
  CLI: `pictograph models evaluate-options`.
- **`ModelEvaluation.precision`, `.gpu_type`, `.version_id` and `.engine_build`.** An evaluation
  from before this release reads as fp32 on a T4 (what it ran on, through ONNX Runtime).
- **CLI: `pictograph models evaluate --precision fp16 --gpu l4`**, checked before any request; an
  evaluation's printout names its GPU and precision.

### Changed
- An evaluation is billed by the seconds its container holds its GPU (one scaledown tail), at
  that GPU's rate - only a completed one. It scores the export as it was built: its images,
  annotations and classes when the export was made, never the dataset's rows today.

## [1.69.188] - 2026-11-02

An image is addressed ONE way everywhere: its path in its dataset (REFERENCE_LANGUAGE R2b) -
its filename, preceded by its directory when it is not at the root (`val/x.jpg`; a bare
`x.jpg` is the image at the root). A UUID is not an image address.

### Changed
- **`images.get` reads the image's path**, like `download`, `delete`, `review` and
  `set_split`. It used to answer a bare filename from ANY directory (through `images.list`,
  raising when two directories held it) and could not take a path at all, so
  `get(ds, "x.jpg")` worked where `download(ds, "x.jpg")` failed, and `get(ds, "val/x.jpg")`
  failed where `download` worked. A bare filename of an image that is only in a directory
  is now a `NotFoundError` naming the path to use, as on every per-image call.
- **`annotation_comments.list` / `create` / `reply` and `search.by_similarity` send the
  dataset and the image's path**; the server resolves it. They used to look the filename up
  with `images.list` first (an extra request) and send the image's UUID.
- **`annotations.get` / `save` / `delete` take no `directory=`**: the directory is part of
  the image's path (`annotations.get(ds, "val/x.jpg")`), which they already accepted. The
  CLI's `pictograph annotations get / save / delete --directory` is gone the same way.
- **No image argument takes a UUID.** The per-image calls used to detect one by shape and
  look it up (`images/{id}/metadata`); that lookup is gone, sync and async. Pass the path.
- **One wording for an image argument** across docstrings, the CLI's help and the agent
  tools (`pictograph.resources._resolve.IMAGE_PATH_HELP`). The agent tools `get_annotations`
  and `save_annotations` lose their `directory` argument.

### Added
- **`.path` on every image a call returns** - `Image`, `SimilarImage`, `TaggedImage`,
  `DuplicateMember`, `EvalImagePerformance`: the image's address, to pass straight back
  (`client.images.review(ds, image.path, action="approve")`). A read-only property, not a
  wire field.

### Compatibility
- SDKs up to 1.69.187 keep working: the API still resolves the UUID they send for an
  image, undocumented. Upgrading means passing paths where a UUID was passed.

## [1.69.187] - 2026-10-31

THE annotation look, simplified: no keylines, and no scores unless asked for (B613).

### Changed
- **No keylines.** A box, a mask's rim, a point, a polyline and a pose's bones are drawn once, in their class color,
  straight on the image - no thin ink line under them. `Look().box.keyline` and `Look().outline.keyline` are now
  `None`; give one to bring it back (`look={"box": {"keyline": {"alpha": 0.42}}}` - a box's keyline is also a
  point's, a polyline's and a bone's). The `frost` and `smoke` presets keep theirs.
- **No scores by default.** A label is its class name and a tracked detection's id (`car 7`); a classifier's badge
  is its class name. `show_confidence=True` adds every score (`car 7 91%`, a person's label too), and
  `look={"label": {"parts": {"confidence": True}}}` adds a prediction's (a score below 1). The CLI's `--draw`
  follows: `--look '{"label": {"parts": {"confidence": true}}}'` adds them. Pictograph's live views, annotated
  videos and the app's image test draw the same way.

## [1.69.186] - 2026-10-31

THE annotation look reaches the CLI and a model's result as it is (B613).

### Added
- **`--draw` on `pictograph models predict` and `pictograph deployments predict`**: each prediction drawn on its
  image in THE annotation look and saved - one image to a file (`--draw out.jpg`) or into a folder, several images
  or a dataset into a folder (each picture named after its input; a dataset image keeps its folders; a name met
  twice gets `-2`), a video's sampled frames into one drawn video at the sampling rate (`--draw out.mp4`, or
  `<folder>/<video>.mp4`). Each JSON line names its drawing (`drawn`); one image's goes to stderr, so its JSON or
  table stays clean. **`--look`** changes the look: a preset (`frost`, `smoke`), the fields that change as JSON, or
  `@look.json`. A target that cannot hold what is drawn, or a look that is no look, is refused before anything runs.
- **`draw_annotations` takes a model's result as it is**: `draw_annotations(img, model.predict(img))` for every
  task (a classifier's classes become its badges), and a hosted run's (`client.models.predict`).
- **Semantic regions**: a semantic segmentation result's polygons are drawn as class regions - filled 34% under a
  thin edge, no keyline, labelled by name alone - THE look's region style; `regions=True` draws a list of polygons
  that way, `regions=False` a semantic result's as masks.
- `draw_annotations` draws on an image's bytes or a decoded BGR numpy array (a video frame as `cv2` gives it) as
  well as a path or a Pillow image.

### Fixed
- **A phone photo's predictions are drawn where they were found.** An image given as a path (or bytes) is now
  drawn with its EXIF orientation applied - the pixels `model.predict` reads (OpenCV applies it) and the space
  Pictograph stores annotations in. A photo stored turned (as phones write them) had its boxes drawn sideways. A
  Pillow image is still drawn as it is.

## [1.69.185] - 2026-10-31

THE annotation look (B613): `draw_annotations` draws the way Pictograph's live views, annotated videos and the
app's image test draw - one look for every surface, chosen in a design session ("Color frost").

### Changed
- **`draw_annotations` draws THE annotation look.** A box is a crisp, pixel-snapped 2 px line on a thin ink
  keyline, filled 20% with its class color lifted toward white; a box with an `oriented_box` is drawn rotated; a
  polygon is filled 28% under a crisp rim, its holes left open; a polyline carries its end points; a keypoint is a
  solid point. A label is its class color, opaque, at the top middle of what it labels (a polygon's over its own
  top), its words in Open Sans - now bundled with the SDK under the SIL Open Font License - in ink or white,
  whichever has the higher contrast ratio. A classifier's classes are badges stacked in the top-left corner. Every
  line is anti-aliased. Sizes follow the image's longer side: label text 20 px at 1080p, 15.7 at 720p, never under
  12; a box's line 2 px at 1080p, never under 2.
- **Class colors are THE Pictograph palette.** `DEFAULT_PALETTE` is now its 20 colors, picked by the name hash the
  app and the engine use, so a class is the same color in the SDK, the app and every live view (it was a 15-color
  palette by an md5 hash). `colors=` (a dataset's stored colors) still comes first.
- **A tracked detection's id** (its `attributes.track_id`) is on its label (`person 7 91%`), shown or hidden by the
  new `show_track_ids` independently of the score.
- `show_confidence` defaults to `None`: a score shows on a prediction (a confidence below 1), not on a person's
  label; `True` shows every score, `False` none. `width` and `font_size` default to `None` (THE look's sizes);
  given, they set pixels.
- Needs Pillow 10.1 or newer (a label's text takes a fraction of a pixel).

### Added
- **`look=`** on `draw_annotations`: every attribute of the look - widths (px at 1080p), opacities, colors,
  keylines, fills, the label's tint, opacity, words, form, typeface, size, place, parts and overlap rule, the badges,
  and per-class color, width, fill, label and place - as a `pictograph.viz.Look`, a mapping of only what changes
  (`look={"box": {"fill": 0}}`), or a preset's name (`pictograph.viz.LOOK_PRESETS`: `color` is THE look, `frost`
  and `smoke` the directions it was chosen from).
- `pictograph.viz.class_color(name, colors)`: the color a class is drawn in.

## [1.69.184] - 2026-10-31

### Changed
- **`draw_annotations` labels sit at the top centre of what they label, a quarter larger.** Each
  annotation's label is centred over its box (a polygon's and a polyline's: their points' box; a
  keypoint's: its marker), just above it - inside, under its top edge, when the image's top leaves
  no room - and kept inside the image at its sides. It hung from a box's top-left corner, a
  polygon's first vertex, a polyline's first point. `font_size` now defaults to `17.5` (it was
  `14`; `viz.DEFAULT_LABEL_FONT_SIZE`) and takes a fraction of a pixel. Pictograph's live views and
  annotated videos draw their labels the same way since 2026-10-31.
- **A label reads on its colour.** Every label and classifier badge is written dark on a light
  class colour and white on the rest (the live view's rule), so a yellow class's label stays
  legible. It was white on every colour.

## [1.69.183] - 2026-10-31

A workflow's stream can write its annotated video (B607): a stream that asks for it - `outputs={"annotated_video":
True}` on `client.workflows.connect(...).open_stream(...)` or `DeploymentClient.open_stream(...)`, or `pictograph
workflows stream --write-video` - is recorded as its blocks draw it and saved as it streams, so a stream whose container
is lost keeps what it saved. Once it ends, the video is its run's `annotated_video` artifact, as a file run's is.

### Added
- **`WorkflowRun.recording` and `WorkflowRunSummary.recording`** (`WorkflowRunRecording`): a stream run's annotated
  video once it is made - `state` is `"saved"` (the whole of it), `"partial"` (the video up to where it stopped: its
  container was lost, or a part could not be saved; `detail` says which) or `"none"` (nothing could be made of it;
  `detail` says why) - with its `bytes`, the `parts` it was made of, and `at`. None while it streams and until then.
- CLI: **`pictograph workflows stream --write-video`** (`annotated_video` in `--outputs`), and the stream's end says
  where its video lands.

### Changed
- `WorkflowRunOutputs.annotated_video` is taken by a stream too (its docs, and `open_stream`'s `outputs`).

## [1.69.182] - 2026-10-30

A workflow's file run has a live view (B607): a video's, a dataset's or an export's run shows its frames as it
processes them, drawn in the workflow's look, with the same Stream and Overlay switches as a stream. Its
stream is off unless asked, so a run nobody watches spends nothing on a picture; turn it on mid-run to look.

### Added
- **`stream=` and `overlay=` on `client.workflows.run` and `invoke`** (and the async client's): the live
  view's Stream and Overlay as the run starts, sent only when given (absent: its stream off, its overlay
  on). Given for an image, they raise `ValueError` before any upload: an image is one frame, answered whole.
- **`client.workflows.watch_run(run, token=...)`** (and its async twin): waits for the run's first frames,
  then answers the stream joined to its live view on the workflow's endpoint - `frames()` / `messages()`,
  `whep_url`, `set_stream(on)` and `set_overlay(on)`. It ends with its run (`ended`: `"run_completed"`,
  `"run_failed"` or `"run_cancelled"`); `stop()` only stops watching. Raises `ConflictError`
  `no_live_view` (an image's run, or a stream's) or `run_ended`.
- **`DeploymentClient.join_stream(session)`**: join a stream already running on an endpoint by its id (a
  run's `live_view.session`). `DeploymentStream.joined` says it was joined; its `kind` is `"run"`.
- `WorkflowRun.live_view` and `WorkflowRunSummary.live_view` (`WorkflowRunLiveView`): its Stream and
  Overlay as it started and, once dispatched, its `session`.
- CLI: `pictograph workflows run --stream/--no-stream --overlay/--no-overlay`, and
  **`pictograph workflows watch RUN --token`**, which prints the run's frames as JSON lines and says where
  to watch its pictures (`--stream` turns them on as it joins). Ctrl-C stops watching; the run goes on.

## [1.69.181] - 2026-10-30

A stream's live view can be turned off and on again while it runs (B607). Off, the deployment draws and
encodes no picture - each frame's result, its events and its log go on - so a loop that reads only results
spends nothing on a picture.

### Added
- **`stream=` on `open_stream`** (`DeploymentClient.open_stream`, and so a workflow endpoint's
  `client.workflows.connect(...).open_stream`): `False` opens the stream with its live view off.
- **`DeploymentStream.set_stream(on)`** and **`DeploymentStream.stream`**: the live view's pictures sent
  or not, from the next frame; turned back on, its next picture is a keyframe. A stream whose endpoint has
  no switch (opened before it had one) raises `ConflictError` (`stream_switch_unavailable`) before sending
  anything.
- `OpenedStream.stream` and `StreamPaths.stream`.
- CLI: `pictograph deployments stream --no-stream` and `pictograph workflows stream --no-stream`.

## [1.69.180] - 2026-10-30

A workflow's run chooses what it writes (B607). A workflow's Sink block holds no settings any more:
a run's outputs are its own, given when it starts - a file run's with `client.workflows.run`, a
stream's with `open_stream` on the workflow's endpoint. Every run is logged, whatever it writes.

### Added
- **`outputs=` on `client.workflows.run` and `invoke`** (and the async client's): a
  `WorkflowRunOutputs`, or the same as a mapping. `annotated_video=True` writes the run as a video,
  drawn as its blocks draw it; `annotations` saves its frames or images with their annotations into a
  dataset folder (no dataset: the one it runs on); `event_capture` and `passive_capture` save a
  video's frames at the events picked, or one every so many seconds; `webhook` is sent its events as
  they happen and its end. Absent, the run writes nothing but its log. A mistyped field raises before
  any request.
- **`outputs=` on a workflow endpoint's stream** (`DeploymentClient.open_stream`, and so
  `client.workflows.connect(...).open_stream`): its Event capture, Passive capture and webhook.
  `DeploymentStream.outputs` answers them as they were resolved.
- `WorkflowRun.outputs` and `WorkflowRunSummary.outputs` (`WorkflowRunWrites`): what a run writes,
  as its record says - each folder's dataset by id and name, and the folder it writes into.
  `WorkflowRun.result`: a single image's frame, `{"frames": [{"frame", "t", "annotations"}]}`.
- CLI: `pictograph workflows run --outputs JSON` (or `--outputs @file.json`) and `--write-video`;
  `pictograph workflows stream --outputs`.

### Changed
- `WorkflowLiveEvent` no longer has `captured`: an event is what a run's Event capture and webhook
  pick from, by its `key`, and which ones a run saves are that run's own outputs. The Passive
  capture's key is `"passive"`.
- A run no longer writes `detections.json` or `detections.csv`: its frames are its log
  (`client.workflows.run_log`), and a single image's frame is `WorkflowRun.result`.

## [1.69.179] - 2026-10-30

### Fixed
- **`pictograph.get_model` and `client.models.load` work again.** Since 1.69.176 they looked a model up with
  `client.models.get_by_name`, which 1.69.176 renamed to `client.models.get`, so every call raised
  `AttributeError: 'Models' object has no attribute 'get_by_name'` before any download. They now read the model
  through `client.models.get`. `load_model` (a local file) was not affected. Tests now run the loader through the real
  `client.models`, and every SDK call to a resource method is checked to exist.

## [1.69.178] - 2026-10-30

The SDK's names and arguments read as one language (B603): one word for each thing, the words the
API, the CLI and the app use, and two routes the API had that the SDK lacked.

### Changed
- **One format vocabulary.** `pictograph.get_model`, `pictograph.load_model` and
  `client.models.load` take `format="pte"` and `format="engine"`, the files' own names and the
  words `client.models.download`, the download route and the app use. `"pytorch_engine"` and
  `"tensorrt_engine"`, the old names, are still accepted. `WeightFormat` and `WEIGHT_FORMATS` carry
  the new names; `canonical_format()` turns an old name into its new one.
- **`client.api_keys.revoke(key)`** (was `delete`), the verb the CLI and the app use. The async
  client's matches.
- **`client.datasets.delete`** returns a `DatasetDeleteResult` (`files_deleted`, `files_kept`).
- Search, near-duplicate and evaluation image results name an image's folder and tags as `Image`
  does: `directory_path` and `auto_tags` (`virtual_directory_path` and `image_auto_tags` still read).
- `client.model_evaluations.create`, `list` and `iter` send a model's and a dataset's name as given:
  the API resolves them, so no extra requests.
- **CLI:** `pictograph images delete` archives by default; `--permanent` deletes for good.
- Docstrings and error messages no longer name internal systems, and name an argument the same way
  everywhere ("Workflow name or id."). `WebhookEndpoint` and
  `WebhookDelivery` describe every field; `TrainingRun.training_time_seconds` says it is seconds.

### Added
- **`client.explore.model(ref)`** (and `pictograph explore model REF`) reads one public model, by
  `org/model`: a `PublicModelDetail`.
- **`client.training.augmentation_profiles(pipeline=None)`** (and `pictograph train
  augmentation-profiles [PIPELINE]`): what each pipeline's augmentation profiles do, the list the
  training dialog shows.
- `Model` carries `slug`, `readme`, `license_id`, `license_custom_text` and `star_count`, which the
  API returns.
- `pictograph models list --dataset/--status/--type`.
- `pictograph workflows validate` checks a graph against the input a run would name, as
  `client.workflows.validate(graph, source=...)` does: `--dataset` (with `--directory`), `--export`,
  `--video` or `--image` (an upload's handle or a link).

## [1.69.177] - 2026-10-30

A workflow runs on any input (B606). Its Source block holds no input any more: every run names
its own - a video or an image (a file, bytes or a link), a dataset or one folder of it, or an
export - and the API refuses a run that names none (`source_required`).

### Changed
- **`client.workflows.run(workflow, *, source, sample_fps=None, wait=False)`** runs a workflow on
  `source`: a local file's path, an `http(s)` link Pictograph downloads, bytes, or a
  `WorkflowRunInput` (or the same as a dict: `{"kind": "dataset", "dataset": "...", "directory":
  "/f"}`, `{"kind": "export", "export": "..."}`, `{"kind": "video", "video": handle}`).
  `sample_fps` is a video's frames read a second; absent, the run reads every frame at the video's
  own rate (it used to read 1 a second); given for anything else, it is
  refused before any request. `wait=True` returns the ended run (typed: `WorkflowRun`). It used to
  take no input and run on what the Source block held. `invoke` is its old name and does the same.
  The async client's `run` and `invoke` match.
- **`WorkflowRunInput`** (was `WorkflowInvokeSource`, which stays its old name) names an input by
  its kind's own field - `video`, `image`, `dataset` and its `directory`, `export`, or `url` - and
  takes the export kind. `gcs_uri` and `directory_path`, the old names, still read; a name and its
  old name together are refused.
- **`pictograph workflows run`** takes what it runs on: `--file` (a path, a link or `-`),
  `--dataset` with `--directory`, `--export`, `--video` / `--image` (a stored file's handle or a
  link), and `--sample-fps`. It refuses a run that names none. `workflows invoke` is its old name,
  kept out of the help.
- `upload_source` returns the file's handle as a run's input names it (`video` / `image`).

### Added
- `client.workflows.validate(graph, source=...)` checks a graph against the input a run would
  name: a single image under a Track or Measure block, an annotations output with no dataset on an
  input that has none.
- A run's `source` says what it ran on: `name` (a file's own, a dataset's, an export's) and `input`
  (the input as a run names it) - give it back to `run` to run it again.

### Fixed
- **`annotations.delete_class`** sends `class_name` and **`images.assign_splits`** sends `mode`: the names the API
  declares since 1.69.176's server change (B603). The old names (`name`, `split_mode`) are still read by the API as
  silent aliases, so 1.69.176 keeps working.

## [1.69.176] - 2026-10-30

The address first, everything else keyword-only, and one name for each thing across the
SDK, the CLI, the agent tools and the REST API (B603). Requests now carry the API's new
names; every older SDK keeps working, because the API still accepts the old ones.

### Changed
- **The address is positional, the rest keyword-only.** A method's first arguments name
  what it acts on (`client.exports.get("road-signs", "v1")`); every option after them is
  keyword-only. Keywords for the address still work (`dataset="road-signs"`).
- **Renamed arguments.** Upgrading from a pinned version:

  | Was | Now |
  |---|---|
  | `datasets.update(new_name=)`, `models.update(new_name=)` | `name=` |
  | `models.update(license_id=)` | `license=` |
  | `auto_annotate.quote(image_filenames=)` | `images=` |
  | `batch.move(target_directory=)`, `batch.copy(target_directory=)` | `directory=` |
  | `batch.copy_to_dataset(target_dataset_name=, target_directory_path=)` | `into=`, `directory=` |
  | `directories.list(parent_path=)` | `parent=` |
  | `video.extract_frames(directory_name=, parent_directory_path=)` | `directory=` (the full path) |
  | `annotations.bulk_save(saves)` | `annotations.bulk_save(dataset, saves)`: images keyed by filename (an id still works) |
  | `annotations.rename_class(old_name=)`, `merge_class(source_name=, target_name=)` | `class_name=`, `new_name=` / `into=` |
  | `exports.get_by_id`, `exports.download_by_id` | `exports.get`, `exports.download` (an id works as the export) |
  | `models.get_by_name` | `models.get` |
  | `VideoUploadInfo.gcs_path` | `VideoUploadInfo.video` |

- **The agent tools say what the SDK says:** `export` (was `export_name`), `image` (was
  `image_filename`), `pipeline_type` and `gpu_type` (were `pipeline` and `gpu`),
  `source_path` for the upload tool's local folder (was `directory`, which elsewhere means
  a dataset directory), and `dataset` for `get_dataset` / `delete_dataset` (was `name`).
- **`images.iter` pages by cursor** and returns a `CursorPager` (same use: iterate it,
  `.all()`, `.first()`). A page costs the same at any depth: 0.6 ms at 164k images, against
  305 ms for an offset page there.
- **`datasets.as_pytorch` numbers classes in the dataset's class order**, as a model
  Pictograph trains numbers them. It sorted them alphabetically, which gave a class another
  label index than the trained model's. Pass `class_to_idx=` for any other order.
- **A request still running on the server is waited out.** When a retry finds its first copy
  still running (`409 idempotency_key_in_use`), the SDK waits its `Retry-After` and asks
  again until the first answer comes back, for up to 10 minutes
  (`RetryPolicy(in_use_wait_budget=)`), apart from `max_retries`. A dataset delete that
  outlasted the 30 s timeout used to end in `NotFoundError` though it had succeeded.

### Added
- `datasets.update` sets `visibility` (`"public"` / `"private"`), `license`,
  `license_custom_text` and `hf_publish_enabled`; `models.update` sets `license` and
  `hf_publish_enabled`. CLI: `--name`, `--visibility`, `--license`, `--license-text`,
  `--hf-mirror / --no-hf-mirror`.
- `Dataset` carries `slug` and `license_id`, and one dataset also its `readme`,
  `license_custom_text`, `source` (`name`, `url`, `author`) and `hf_repo`.
- `auto_annotate.dataset` on the async client.
- CLI: `datasets list --archived`, `datasets create --readme`, `datasets download --status`.

### Fixed
- The runnable `examples/` call the current API; a test now binds every call in them.
- The Claude Agent SDK adapter's docstring shows the tools registered as an MCP server.

## [1.69.175] - 2026-10-30

### Changed
- **`images.assign_splits` uses the dataset's own split percentages** (B604). `train`, `val` and `test` now default to
  `None`, and a weight you leave out is not sent: the server takes the dataset's saved split percentage for it (chosen
  in the app's split menu), else 70/20/10. The old `70/20/10` defaults were sent on every call and overrode a dataset's
  own split. A call that names every weight is unchanged. The docstring no longer calls the write atomic (it is written
  500 images at a time; the same call again finishes a failed one) and names the `dataset` argument it takes.
- **`pictograph images rebalance`** takes the dataset by name or UUID (the route always resolved both; its help said
  "Dataset UUID"), leaves omitted weights to the dataset, and gains `--mode random|embedding` (the cluster-balanced
  split was SDK-only).
- **The `rebalance_dataset_splits` agent tool** takes `mode` and leaves omitted weights to the dataset.

## [1.69.174] - 2026-10-30

### Changed
- **One name for "how many at once": `max_workers`** (B603). `images.bulk_upload` and the three importers
  (`annotations.import_coco` / `import_pascal_voc` / `import_yolo`) took `max_concurrency` on the async client while
  their neighbours (`upload_from_directory`, `datasets.download`) and the sync `bulk_upload` said `max_workers`; it is
  `max_workers` on both clients now.
- **The sync importers save concurrently.** `annotations.import_coco` / `import_pascal_voc` / `import_yolo` save up
  to `max_workers` chunks at once (default 8), like their async twins; they used to save one chunk at a time. The
  report is built in chunk order, as before. `max_workers=1` saves them in turn.
- `images.upload_from_directory` drops `parallel`: `max_workers=1` uploads in turn.
- `upload_from_directory`'s docstring says "directory" again where a rename had left "a virtual source_path".

## [1.69.173] - 2026-10-30

### Changed
- **One argument per thing, named for the thing - never `*_id`** (`REFERENCE_LANGUAGE.md` R1; B603 slice 3).
  `datasets.get` / `update` / `delete` / `archive` / ... take ONE `dataset` (its name or its UUID: the API resolves
  either), and the parallel `dataset_id=` keyword is gone; likewise `models.*` take one `model` (no `model_id=`), and
  `training.get` / `cancel` / `wait_for_completion` one `run` (no `run_id=`). `create(name=...)` still takes the new
  name. Elsewhere: `job_id` -> `job` (auto-annotate batches, jobs, video extractions, connector and public imports),
  `run_id` -> `run` (workflow runs), `evaluation_id` -> `evaluation`, `comment_id` -> `comment`, `annotation_id` ->
  `annotation`, `parent_comment_id` -> `parent`, `key_id` -> `key`, `notification_id` -> `notification`,
  `member_id` -> `member`, `invite_id` -> `invite`, `task_id` -> `task`, `delivery_id` -> `delivery`, `version_id` ->
  `version`, `version_of_model_id` -> `version_of`, `track_id` -> `track`; and the plurals `image_ids` -> `images`,
  `model_ids` -> `models`, `export_ids` -> `exports`, `run_ids` -> `runs`, `annotation_ids` -> `annotations`. The
  agent tools follow. Response fields stay as they are.

## [1.69.172] - 2026-10-29

### Changed
- **A directory inside a dataset is `directory`** (`REFERENCE_LANGUAGE.md` R7): the 16 methods that took
  `directory_path` (`images.upload` / `bulk_upload` / `list` / `iter` / `augment` / `tile`, `annotations.get` /
  `save` / `delete`, `directories.create` / `delete` / `rename` / `stats`, `auto_annotate.dataset`,
  `datasets.near_duplicates`, `search.by_similarity`) take `directory`, and `batch.copy` / `move` /
  `copy_to_dataset` take `target_directory`; the agent tools too. The CLI's flags were already `--directory`.
- **A local path ends in `_path`** (R5): `images.upload_from_directory(dataset, source_path)` (was `directory`, which
  now always means a dataset directory), `datasets.download(..., output_path=)` (was `output_dir`),
  `models.load(..., cache_path=)` (was `cache_dir`), `video.upload(file_path)` and `workflows.upload_source(file_path)`
  (were `local_path`).

### Fixed
- No docstring mentions how prices are made: `DeploymentQuote` and the deployment quote said "marked-up micro-USD".

## [1.69.171] - 2026-10-29

### Changed
- **The dataset argument is `dataset`, everywhere** (`REFERENCE_LANGUAGE.md` R1: one argument per
  primitive, named for the primitive, never `*_name` / `*_id`). The 64 methods that took
  `dataset_name` - on `images`, `annotations`, `annotation_comments`, `auto_annotate`, `batch`,
  `directories`, `exports`, `models`, `model_evaluations`, `search`, `training`, `video` (sync and
  async) - take `dataset`; so do the agent tools (`Toolkit` / `tools.json`) and the CLI's arguments.
  A call that passes it positionally is unchanged; `dataset_name=` is refused as an unknown keyword.
  Response fields that hold a dataset's name (`Export.dataset_name`, `UploadReport.dataset_name`, ...)
  are data and stay as they are.

## [1.69.170] - 2026-10-29

### Fixed
- **An upload never overwrites an image the folder already holds.** `images.bulk_upload` skips a
  file whose name the folder already holds (live or archived) or that the call repeats: the API
  gives it no upload URL, so nothing is written over the existing image, and it is reported in
  `failed` with the API's reason. Before, the file was uploaded to the existing image's storage
  path (replacing its pixels under its annotations) and only then refused at register. A server
  answering a different number of upload URLs than files now raises instead of failing in a zip.
- **A COCO object in pieces stays one object.** `formats.from_coco` (and so
  `annotations.import_coco`) reads a polygon `segmentation` with several rings as ONE polygon
  annotation with every ring (filled even-odd), as the platform stores it and as its own COCO
  export and `to_coco` write it. It made one annotation per ring, so an occluded car came back as
  two cars and `to_coco` -> `from_coco` did not round-trip.
- **A COCO RLE mask is traced, never boxed.** An RLE `segmentation` (COCO's crowd regions, and the
  platform's export of a polygon with holes) becomes one polygon with its holes, traced at the
  platform's mask tolerance. Without NumPy + OpenCV, or for a malformed mask, it is listed in
  `CocoImport.unconverted` / `AnnotationImportReport.unconverted` (and the report is not a
  success) instead of being dropped or replaced by its box.
- **A polygon in pieces is boxed and measured whole.** The box derived for a polygon encloses every
  ring (the platform's rule; it used the first ring only), which `to_coco`, `to_yolo` and the
  detection metrics read; `to_coco`'s `area` is the even-odd area (pieces add, holes subtract).

### Added
- `formats.trace_mask(mask)` -> `MaskTrace(rings, dropped)`: a ground-truth instance mask to the
  rings of one polygon at the platform's tolerance, nothing cleared at the border and nothing
  dropped for its size; `formats.decode_rle(segmentation)` reads a COCO RLE mask (compressed or
  not). Both need NumPy + OpenCV (`pictograph[inference]`).

## [1.69.169] - 2026-10-29

### Added
- **Imports that write each image once.** `images.bulk_upload(..., annotations=[...])` takes each
  file's annotations (one list per file, in `file_paths` order) and the API writes them in the same
  insert that registers the image - a register and then `annotations.bulk_save` wrote every image
  twice. If a server registers the images without them (one that predates the field), the call
  raises instead of reporting success.
- **Embeddings at your own pace.** `images.bulk_upload(..., embed=False)` registers images without
  starting the SigLIP embedding / auto-tag pass; `datasets.backfill_embeddings(dataset, limit=500)`
  queues it for up to 500 images that have none and reports `queued` / `missing` / `remaining`
  (`EmbeddingBackfill`). A large import embeds in steps the database absorbs. Sync and async alike.

## [1.69.168] - 2026-10-29

### Fixed
- **An upload survives a storage hiccup.** The PUT of an image's bytes to its signed storage URL
  (every `images.upload`, `images.bulk_upload`, `images.upload_from_directory`, video and workflow
  source upload) made one attempt: a single transient answer from object storage (a 503 "slow
  down", a 429, a 5xx, a dropped connection) failed the whole batch. It now retries under the same
  policy as every API call (exponential backoff with jitter, `max_retries`), re-sending the whole
  file each time; a refusal such as 403 is never retried. Sync and async alike.

## [1.69.167] - 2026-10-29

### Fixed
- **A polygon in pieces is one annotation.** `PolygonGeometry` said an object with disconnected
  regions must be sent as separate annotations. The platform stores it the other way: one
  annotation whose `paths` holds every ring, filled even-odd, so a ring inside another is a hole and
  a ring outside the others is another piece of the same object (a car cut in two by a pole). That is
  how COCO's multi-part objects and A2D2's instances are stored, and how training and every export
  read them. The docstring, the `paths` field description and the bundled skill now say so. No
  behaviour changed.

## [1.69.166] - 2026-10-29

### Changed
- **A classifier's badges: every class over its threshold, read at a glance.**
  `draw_annotations(image, classification=result)` draws each of its classes at or over the new
  `min_confidence` (default `0.5`, the platform's default threshold) as a badge, best first, stacked
  in the image's top-left corner - not just the top class whatever its score: a classifier always
  reports its best class, and a weak model's 2% guess is no label. `min_confidence=0` draws every
  class it reports. The badge is sized from the image, its words about 2% of the longer side tall
  (font 2.75%, at least 15 px), as the platform's live views and the app draw it - it was 1.5x
  `font_size`, a speck on a large image. `viz.CORNER_LABEL_SCALE` is gone; `CORNER_LABEL_FONT_SHARE`,
  `CORNER_LABEL_MIN_FONT` and `DEFAULT_MIN_CONFIDENCE` name the new rule.

## [1.69.165] - 2026-10-28

### Added
- **A classifier's output draws.** `draw_annotations(image, classification=result)` draws a
  classifier's top class as a badge in the image's top-left corner, inset 1.5% of its shorter side
  (at least 8 px) and 1.5x a label's size, the way a deployment's live view and a workflow's
  annotated video draw it. It takes a `ClassificationResult`, one `ClassScore` or a
  `{"name", "confidence"}` mapping, or several (one per classifier: they stack, each class once), and
  follows `show_labels` / `show_confidence` like every label. `annotations` is now optional, so a
  classifier's result draws alone. A classifier had no way to be drawn before: its result has no
  geometry, so it is not an annotation.

## [1.69.164] - 2026-10-28

### Added
- **Whether a deployment or a workflow's endpoint has a log now.** `Deployment.logged` and
  `WorkflowEndpoint.logged`: its current deployment's log exists (each deploy logs anew, and a pause
  ends it). With none - a workflow's draft never deployed, a paused deployment - `live_log` /
  `live_log_summary` raise `NotFoundError` (`no_log`), so check `logged` first. `None` from a server
  that does not say.

## [1.69.163] - 2026-10-28

### Added
- **A workflow's streams are its runs.** Each stream session on a workflow's endpoint (the app's Test
  tab, `client.workflows.connect(...).open_stream`, an RTSP camera) is now one of its runs: it is in
  `list_runs` / `iter_runs` beside its video, image, dataset and export runs, processing while it
  streams and completed (or failed, with why) once it ends, with its frames read from its log. Every
  run says what it ran over: `WorkflowRunSource` on `WorkflowRun.source` and
  `WorkflowRunSummary.source` (`kind`: `"video"`, `"image"`, `"dataset"`, `"export"` or `"stream"`;
  a stream's `via`: `"whip"`, `"rtsp"` or `"whep"`), with a stream's session in `stream_session`.
  `list_runs(..., kind="stream")` / `kind="file"` (and `iter_runs`, sync and async) keep one or the
  other; `pictograph workflows runs --kind stream` too, and its table has a `source` column.
  `client.workflows.cancel_run` on a stream's run stops the stream. Older answers read as `None`.

## [1.69.162] - 2026-10-27

### Added
- **Where a deployment serves when its region has no GPU free.** A request or a stream that finds no
  GPU free in a deployment's region for 30 seconds is now offered the rest of the US too, and served
  wherever a GPU is found first (its requests still enter in its region; billed at its rate). The SDK
  reads it: `Deployment.region_fallback` and `WorkflowEndpoint.region_fallback` (it does this - every
  deployment once it has been deployed since), `DeploymentRuntime.fallback` (of `containers`, those
  serving from elsewhere), `DeploymentStream.fallback` (this stream started elsewhere in the US), and
  `StreamState.fallback`. `pictograph deployments list` shows it: `active · live (1, elsewhere in the
  US)`. Nothing to change in your code: older answers read as `False` / `0`.

## [1.69.161] - 2026-10-27

### Changed
- **An RTSP camera on a stream comes over TCP unless it names another transport.** The platform's
  default for `DeploymentClient.open_stream(source, transport=...)` (and a workflow's
  `client.workflows.connect(...).open_stream`) is now `"tcp"`: a stream runs in a cloud container
  behind NAT, where a camera's UDP seldom arrives, so `"auto"` (UDP first) cost nearly every camera a
  wait before it fell back to TCP. `"auto"` and `"udp"` are still yours to ask for (a network where
  the camera's UDP reaches the deployment). The change is the deployment's; this release's docstrings
  and the `--transport` help of `pictograph deployments stream` / `pictograph workflows stream` say it.

## [1.69.160] - 2026-10-27

### Added
- **An RTSP camera's `reconnect` on a stream.** `DeploymentClient.open_stream(source, reconnect=...)`
  (and a workflow's `client.workflows.connect(...).open_stream`): `"always"` (the default: a camera
  that drops or ends its stream is connected again) or `"never"` - a recording: its end ends the
  stream, with its last frame decoded, and `DeploymentStream.ended` is `"source_ended"`. With
  `transport="tcp"` and `buffer_mode="none"` it streams a recording that logs its file run's frames
  and events. Like the other two, it is an RTSP camera's only (`ValueError` before any request, the
  gateway's `invalid_source_option` otherwise).
- The CLI's `pictograph deployments stream` and `pictograph workflows stream` take `--reconnect`.

### Changed
- The README's Agents section and `pictograph agents install-skill --help` lead with the Claude Code
  plugin (`/plugin install pictograph --marketplace pictograph-io/pictograph-sdk`), which installs the
  skill and takes the API key in one step; `install-skill` stays the way without the plugin.

## [1.69.159] - 2026-10-27

### Added
- **An RTSP camera's `transport` and `buffer_mode` on a stream.**
  `DeploymentClient.open_stream(source, transport=..., buffer_mode=...)` (and so a workflow's
  `client.workflows.connect(...).open_stream`): `transport` is how the camera's video comes -
  `"auto"` (UDP, then TCP when UDP brings nothing), `"tcp"` (over the RTSP connection: a camera's
  UDP seldom reaches a cloud container, and a TCP-only tunnel carries nothing else) or `"udp"`;
  `buffer_mode` `"none"` keeps the sender's own timestamps, so a recording streamed is timed as its
  file is (`"auto"` smooths the camera's clock onto the receiver's). Both are `None` by default,
  which sends neither (the engine's `auto`). Given for a source that is not an RTSP camera, or with
  a value that is not one of theirs, they raise `ValueError` before any request; the gateway
  refuses the same with `invalid_source_option` (400).
- The CLI's `pictograph deployments stream` and `pictograph workflows stream` take them as
  `--transport` and `--buffer-mode`.

## [1.69.158] - 2026-10-27

### Changed
- The Claude Code plugin's README says where its data goes, for the plugin directory's data-handling
  review: only to Pictograph - its API (`api.pictograph.io`: uploads, annotations, training, export,
  deployment and inference requests, with the user's key) and the user's deployment and workflow
  endpoints (`workflows.pictograph.io`); a V7 or Roboflow key given for an import goes to
  Pictograph's API, which reads that provider. Image URLs are fetched on the user's machine;
  webhooks are sent by Pictograph's servers; the plugin and CLI send no analytics or telemetry.
- The plugin README and this README no longer say a key already in the environment wins over the
  plugin's: since 1.69.156 the key entered for the plugin is the one its commands use.

## [1.69.157] - 2026-10-27

### Changed
- **The bundled skill's text no longer reads as handing on the user's environment.** The plugin
  directory's second review (of 1.69.156) still held "Uses a credential from the user's machine",
  now on the skill's own wording: in a file that spells a remote URL, it reads a shell
  `export PICTOGRAPH_API_KEY=...` line (and a Python variable named `export`) as handing on "the
  installer's environment", and a `$PICTOGRAPH_CACHE_DIR` reference beside the word "pass" as a
  credential. SKILL.md now says where the key comes from in prose (the plugin sets it; otherwise the
  user does) instead of an `export` command; the example variable is `created`; the cache directory
  is named without `$`; "pass" reads "give", "add", "set" or "name". No behaviour changed.
- `tests/unit/test_claude_plugin.py` holds every skill file that spells a URL to none of those
  shapes, with positive controls on the lines the directory flagged.

The directory's remaining hold, "Scripts the validator couldn't follow" (the SessionStart hook),
is by design: the hook writes `CLAUDE_ENV_FILE`, which Claude Code runs before each command, and the
directory sends any such script to a human reviewer.

## [1.69.156] - 2026-10-27

### Changed
- **The Claude Code plugin clears the plugin directory's two remaining policy holds.** The
  directory's review of 1.69.155 named exactly what it held:
  - "Uses a credential from the user's machine": the skill's V7 example handed `$V7_KEY` (an
    environment variable) to a command in a file that also spells a remote URL, and the deployment
    example sent a `pk_deploy_` token to `<your-deployment-endpoint>`. The V7 example now takes the
    key as a value, or on stdin; the deployment examples name Pictograph's own gateway host
    (`https://workflows.pictograph.io/us-east/<deployment-slug>/predict`), which is the only host
    a deployment token goes to.
  - "Scripts the validator couldn't follow" (hooks/session-start.sh): the SessionStart hook runs in
    exec form - its command is the script's literal path under `CLAUDE_PLUGIN_ROOT`, `args: []`,
    no shell - and is a plain `/bin/sh` script. It no longer reads the user's own
    `PICTOGRAPH_API_KEY` to defer to it: the key entered for the plugin is the one its commands
    use.
- `scripts/import_connector.py` (the bundled skill's V7 / Roboflow importer) no longer reads
  `PICTOGRAPH_SOURCE_KEY`: `--api-key` is required, and `--api-key -` reads the key from stdin,
  which keeps it out of `ps` and shell history. The `pictograph connectors` CLI is unchanged.
- `tests/unit/test_claude_plugin.py` fails on a credential-named environment variable handed to a
  command anywhere in the skill, or read with `os.environ`, and on a deployment example that does
  not name Pictograph's host (each gate proven to catch what the directory flagged).

## [1.69.155] - 2026-10-27

### Changed
- **The Claude Code plugin is its own directory, `claude-plugin/`, and passes Anthropic's plugin
  directory checks with no findings** (`claude plugin validate --profile directory`). The
  marketplace entry pointed at `src/pictograph`, so the directory read the whole package as plugin
  content and held it on two policies. Now:
  - The API key is a sensitive plugin option (`userConfig.api_key`): Claude Code asks for it when
    the plugin is enabled and keeps it in the system credential store. A SessionStart hook
    (`hooks/session-start.sh`) sets it as `PICTOGRAPH_API_KEY` for the session's commands; it
    prints nothing, writes nothing when the user already has `PICTOGRAPH_API_KEY` set, and refuses
    a value a shell could read as code.
  - The skill pre-approves only `Bash(pictograph *)` and `Read` (it pre-approved all of Bash,
    `Edit` and `Write`). Anything else still asks.
  - `plugin.json` carries the listing fields (icon, documentation, support, privacy and terms
    URLs) and the SDK's version.
  - The skill's stdin example reads a local file (`cat photo.jpg | ...`) instead of piping `curl`.
- The plugin carries a copy of `src/pictograph/skills/pictograph-cv`, the one skill;
  `tests/unit/test_claude_plugin.py` fails when the copy drifts, when the manifest's version is
  not the SDK's, and on any change to the hook's behaviour above.
- SKILL.md drops the paragraph restating when to use it: its frontmatter `description` decides
  that, and the body is read only after.

## [1.69.154] - 2026-10-27

### Added
- **The skill installs as a Claude Code plugin from this repository.** A
  `.claude-plugin/marketplace.json` at the repository root lists one plugin, `pictograph`, whose
  root is `src/pictograph` (its `skills/pictograph-cv`): `/plugin install pictograph --marketplace
  pictograph-io/pictograph-sdk`. It loads the same SKILL.md that `pictograph agents install-skill`
  copies, so there is one skill, not two. `claude plugin validate` passes; installed in an isolated
  Claude Code config it loads one skill and nothing else.

### Changed
- The package description, keywords and README describe Pictograph as it is now: real-time vision
  tools for agents and developers. The README gains a deploy-then-stream section (an RTSP camera
  through a deployment, one result per frame); its calls are bound to the SDK by
  `tests/unit/test_readme_calls.py`. `pictograph --help` and the package docstring say the same
  (they said "agent-native CV annotation platform"). No behavior changed.

### Fixed
- `tests/unit/skills/test_pictograph_cv.py::test_doc_sdk_calls_bind` bound a placeholder `self`
  to every `client.<resource>.<method>(...)` call, so a documented call to a staticmethod
  (`client.deployments.connect(deployment=..., ...)`) failed with "multiple values for argument
  'deployment'". It now binds `self` only for a bound method; it still fails a bad keyword on
  `connect`.

## [1.69.153] - 2026-10-27

### Changed
- **A workflow's endpoint is made with it, and its file and dataset runs run there** (B579 slice 5).
  `client.workflows.create(..., compute=, region=, min_containers=, max_containers=, scaledown_window=)`
  makes the workflow and its endpoint together - in `region` (`"auto"`, the default: the one nearest
  you), on the GPU `compute` names, with that autoscaling - and its answer carries the endpoint's token
  once (`endpoint_token`: store it to stream from code; it is revealable again in the app). Every run
  and invoke runs on that endpoint and is billed as its uptime while it runs (a failed or cancelled run
  too); a SAM3 block's seconds are charged with the run at its end. `deploy` stays for a workflow made
  before endpoints were made with workflows, and for a failed or draft endpoint. CLI: `pictograph
  workflows create --region --gpu --min-containers --max-containers --scaledown-window`.
- **`run` and `invoke` no longer take `gpu=`**: a run runs on its workflow's endpoint, on the
  workflow's GPU (`update(..., compute={"gpu": "l4"})` moves the endpoint; a run started meanwhile waits
  for it). The server refuses a run naming another GPU (`run_compute_retired`), saying how to change the
  workflow's. CLI: `workflows run` drops `--gpu`.
- **`compute_options(region=)`**: the GPUs priced in a region (each with `cost_per_hour_micro_usd`
  beside its per-minute price - the endpoint's container), the options' `region`, every `regions` entry
  and `transfer_per_gib_micro_usd`. CLI: `workflows compute-options --region`.
- **Models**: `WorkflowEndpoint.run_limit` (its runs at once: one a container, up to its maximum) and
  `streams` (False: it runs its files only, `error_message` saying why - a SAM3 block); `WorkflowRun`
  gains `dispatch_note` (why a queued run waits) and `endpoint_id`; `WorkflowRunCreated` and
  `WorkflowRun` drop `deposit_micro_usd` (there is no pre-run estimate: the endpoint's uptime is billed).
  `wait_until_live` accepts an endpoint that serves runs only.

## [1.69.152] - 2026-10-27

### Fixed
- **The docs no longer say keypoint models never carry a `.pth`.** The bundled skill's inference
  reference and the PyTorch runtime's docstrings said `rfdetr_keypoint` publishes `safetensors` only;
  that is true of versions trained before 2026-07-31 - later ones carry a `.pth` too, and it predicts
  exactly as their safetensors does (checked on a dev-org keypoint model: the same 6 points, coordinates
  and confidences identical). Asking for a container a version lacks is still refused, naming the ones
  it has.

## [1.69.151] - 2026-10-27

### Fixed
- **`formats.to_coco` names the joint of every keypoint category.** A point no template covers is
  written under its own name as a one-joint object - a landmark class with no template, a name on no
  template, a duplicate joint that spilled out of its instance - and its annotation carries an
  `[x, y, v]` triplet, but its category declared no `keypoints`, so a COCO-keypoints reader held a
  triplet it could not name. Such a category now declares `keypoints: ["<name>"]` and `skeleton: []`,
  exactly as the server's COCO export does. Templates read back by `from_coco` are unchanged (a
  one-joint category is not a template). Found by a new check that diffs this writer's output against
  the export's on the same records.

## [1.69.150] - 2026-10-27

### Fixed
- **A YOLOX `.pth` whose checkpoint stored numpy numbers loads again.** Older YOLOX checkpoints saved
  `best_ap` / `curr_ap` as numpy float64, so their pickle names numpy's scalar, `numpy.dtype` and the
  dtype's class - and the safe checkpoint loader refused them: the Use-Model PyTorch snippet for such a
  model raised `UnsafeCheckpointError`. numpy NUMBER types (they build a number from a dtype and its bytes,
  and run nothing) are now on the safe loader's allowlist, under the name numpy 1 and numpy 2 each pickle
  them as. Object arrays and every other global stay refused; `allow_unsafe_pickle` is still never needed
  for our own checkpoints. Found by running the app's snippets end to end.

## [1.69.149] - 2026-10-27

### Added
- **A stall is a signal.** `DeploymentStream.frames(idle_timeout=...)` (and `messages(idle_timeout=...)`)
  raises `StreamStalledError` once the reader has gone that many seconds without a frame - a camera
  that stalled, a sender gone, a connection down - instead of waiting on. The stream keeps running:
  read again to wait another `idle_timeout` for its video. The time spent on a frame never counts.
  `StreamStalledError.quiet_s` is how long the source has been quiet (the deployment's own measure,
  from the heartbeat it now sends each second while no frame comes, when it sent one), and `alive`
  whether the deployment kept talking after the last frame (the stream is up and its camera quiet) or
  nothing came at all (its connection may be down). `pictograph deployments stream` and
  `pictograph workflows stream` take `--idle-timeout SECONDS` (exit code 9, `stream_stalled`, the
  stream stopped with it).
- **When a frame was captured.** `StreamFrame.capture_time` (a UTC `datetime`) and `capture_ns`: the
  frame's capture by its sender's clock - a camera's, or the machine that sent the video over WebRTC -
  from its RTCP sender reports; `None` until the sender's first report. `capture_latency_ms` is capture
  to the result reaching you, on your clock (`received_ns`): exact when this machine sent the video.

## [1.69.148] - 2026-10-27

### Fixed
- **A keypoint with a NaN or infinite coordinate no longer reaches a COCO file.** The model
  accepts one (an API answer can carry `"nan"`), and the keypoint grouping kept it: its instance's
  box became NaN and `formats.to_coco` wrote a literal `NaN` / `Infinity` that a strict reader
  (pycocotools, `json` with `allow_nan=False`) refuses. The point is now dropped - its template slot
  serializes `0, 0, 0` and the box comes from the instance's other points - exactly as the server's
  export and the training preparation drop it; `tile.tile_image` places it on no tile. Finite data
  is unchanged.

## [1.69.147] - 2026-10-27

### Added
- **A workflow's log, filtered by its Condition branch.** `workflows.run_log`, `iter_run_log`,
  `live_log` and `iter_live_log` (and their async twins) take `branch=True` / `branch=False`: only the
  frames and events a Condition block routed down that branch. Each record says its own
  (`RunLogRecord.condition`; `None` on a workflow without a Condition), and a log's summary counts
  each branch per stream (`RunLogStreamSummary.condition`, a `RunLogBranchCounts` of `passed` /
  `failed`). `iter_live_log` now takes every filter `live_log` does. CLI: `pictograph workflows log
  --branch true|false` and `pictograph workflows live-log --branch true|false`; the log's tables show
  each record's branch when the run has a Condition.

## [1.69.146] - 2026-10-26

### Added
- **An event's values in words.** Each events record of a run's or a workflow's live log carries
  `RunLogRecord.values_text`: its trigger's rule values as the server words them - "1 crossed",
  "Lot: 1 entered", "Lot: 3 inside · car: 4 in view" - its lines and zones by name, an event's own
  line or zone left to the event's name; `None` for a record without values. `rule_values` keeps the
  engine's keys. `pictograph workflows log --stream events` prints the words.

## [1.69.145] - 2026-10-26

### Added
- **A workflow's live outputs.** While a workflow streams, its webhook and annotations outputs act on
  its events - the same events its log records (a line crossed, a zone entered or left, a dwell
  reached, a class appearing, its Condition true): a webhook output posts them in
  `workflow_stream.events` deliveries (and `workflow_stream.ended` when a stream ends); an annotations
  output saves their frames into its dataset, and passive frames at a steady pace - at most one frame a
  second in all, an event's first. `WorkflowEndpoint.live.events` (`WorkflowLiveEvent`: trigger, key,
  kind, name, captured) lists the events its outputs act on, `WorkflowEndpoint.live_outputs`
  (`WorkflowLiveOutputs`) counts what they did - events, deliveries, frames saved and not saved (the
  last reason), frames skipped - and `RunLogPage.event_names` (`RunLogEventName`) names each event
  record's `trigger` as the app does. `pictograph workflows` prints an endpoint's live events and
  counts, and `pictograph workflows log --stream events` names each event.

## [1.69.144] - 2026-10-26

### Changed
- **A workflow's endpoint URL is where its streams open** (`.../{region}/{slug}/sessions`): a workflow
  endpoint takes streams, never a single image, so its `endpoint_url` no longer names a `/predict` it
  would refuse. `DeploymentClient` (and `Workflows.connect`, `pictograph workflows stream --endpoint`)
  takes an endpoint URL ending in `/predict` (a deployment's) or `/sessions` (a workflow's): its
  streams open on the endpoint's sessions, `infer` posts to its `/predict`. Any other URL is refused
  naming both forms.

## [1.69.143] - 2026-10-26

### Changed
- **A workflow is served live by deploying it, never by creating it.** `client.workflows.create`
  (and its async twin, and `pictograph workflows create`) no longer takes `region`,
  `min_containers`, `max_containers` or `scaledown_window`, and its answer carries no
  `endpoint_token`: a new workflow's `endpoint` is None until `client.workflows.deploy(name,
  region=..., ...)` (`pictograph workflows deploy NAME --wait`) serves it - its token on that
  answer, once - as a model is served by deploying it (its models' engines are built for
  it). (An earlier note here said each endpoint held one of a Modal workspace's few web functions:
  it does not.) `pictograph workflows create` says how to deploy what it made.

## [1.69.142] - 2026-10-26

### Added
- **A workflow is served live.** A workflow's `endpoint` (`WorkflowEndpoint`) streams a camera or a
  video through every block of it - its models, its Filter, its tracker, its lines and zones - in a
  region (`us-east`, `us-west`), with a deployment's states (`draft` until it can stream,
  `provisioning`, `active` - live, starting, waiting for a GPU or asleep - `paused`, `failed`), its
  autoscaling and its own `pk_deploy_` token. `client.workflows.create(..., region=, min_containers=,
  max_containers=, scaledown_window=)` serves a new one (its token on the answer once,
  `endpoint_token`); `deploy` serves one made before endpoints or retries a failed deploy; `pause`,
  `resume`, `update_endpoint` (its autoscaling, live at once), `wait_until_live`, and
  `Workflows.connect(workflow, token)` - THE `DeploymentClient`, whose `open_stream` streams it.
  `live_log`, `iter_live_log` and `live_log_summary` read what its streams logged. Async twins on
  `AsyncClient`. `endpoint.live` names its models, its lines and zones (`measures`: `L1`, `P1`, ...,
  each in its overlay colour) and its classes (their colours and annotation types).
- `StreamFrame.measures`: each line's and zone's counts on a frame of a workflow's stream, by id.
- A stream's open is tried again on `endpoint_updating` (a workflow's save is still deploying).
- CLI: `pictograph workflows create --region/--min-containers/--max-containers/--scaledown-window`,
  `workflows deploy`, `pause`, `resume`, `scale`, `stream` (each frame one JSON line, its `measures`
  in it) and `live-log`; `workflows list` shows each endpoint's state, region and engine build.

### Changed
- `Deployment.status` may be `draft` (a workflow's endpoint that has not deployed).
- The CLI's endpoint options and state words (`active · live (2)`, `waiting for a GPU 1m42s`) are one
  module for `deployments` and `workflows`; a deployment's token is revealed in its Analytics in the
  app (it said its settings).

## [1.69.141] - 2026-10-26

### Added
- **Write a workflow graph without guessing.** `client.workflows.nodes()` returns every block a
  graph can hold - its ports, a new block's config as the app makes it, every setting (the values
  it may hold, what a run does without it, nested for a list's items) and the rules the validator
  holds it to; `.card("measure")` is one block's. `client.workflows.templates()` returns the use
  cases the app's "New workflow" starts from, each with its graph. `client.workflows.validate(graph)`
  answers whether a run would start, saving and starting nothing: every issue the validator, the
  engine and a run's start would raise (the source, models and annotations sinks are looked up in
  your organization), each on its block. Async twins on `AsyncClient`.
- CLI: `pictograph workflows nodes [block]`, `pictograph workflows templates [key] [-o graph.json]`,
  `pictograph workflows validate [workflow | --graph file | --graph -]` (exit 6, every issue on
  stderr and in the JSON error's `details`, when the graph would not run) and
  `pictograph workflows create <name> --template <key>`.

### Changed
- `client.workflows.create(name, graph=None, template_key=...)`: the graph is optional - a
  `template_key` without one starts from that template's graph (the server builds it; an unknown
  key is refused), and the returned workflow lists what a run of it would still need.
- `create` / `update` take `--graph -` (stdin), and a graph file that is not a JSON object is
  invalid input (exit 6) before any request; they print the workflow's `validation`.

### Fixed
- `Workflow` dropped the `validation` list (and the README) the API returns on `get`, `create` and
  `update`, so `workflows.get()` and `pictograph workflows get` never showed it although both said
  they did. Both fields are read now.
- `pictograph workflows create --template` listed three templates; there are nine.

## [1.69.140] - 2026-10-26

### Added
- **Streams: live video through a deployment, with each frame's result as it is processed.**
  `DeploymentClient.open_stream(source=...)` opens a stream on an active deployment. The source
  is a camera the deployment connects to (`rtsp://`, `rtsps://`, or a WebRTC camera's `https://`
  WHEP URL), or `"whip"` to send the video yourself to `stream.whip_url`. `stream.frames()`
  yields a `StreamFrame` per frame: its `result` is the same typed result `infer()` returns, with
  `index`, `pts`, `latency_ms`, `width`, `height` and the raw `message`. `stream.messages()`
  yields every message, including a `stats` message each second. `stream.whep_url` plays the
  video with the results drawn on it; `set_overlay(on=...)` turns the drawing on or off;
  `state()` reads the stream's state; `stop()`, or leaving the `with` block, stops it, and
  `stream.ended` says why a stream ended. A dropped results connection reconnects on its own.
  New exports: `DeploymentStream`, `StreamFrame`, `StreamKind`, `StreamLatency`, `StreamState`.
- **`pictograph deployments stream DEPLOYMENT SOURCE --token pk_deploy_...`** prints each frame's
  result as one JSON line until Ctrl-C, `--frames` or `--seconds` (`--all` adds the stats
  messages, `--no-overlay` starts without the drawing, `--endpoint` needs only the token). The
  stream stops when the command ends.
- `websockets>=13.0` is a new dependency, for the results WebSocket. It is imported only when a
  stream is read.

### Fixed
- The wire-contract gate now gives `auto_annotate.similar` and `quote_similar` their examples
  (`reference_class`), so their requests are checked against the route again; they were
  reported as sending nothing.

## [1.69.139] - 2026-10-26

### Added
- **`pictograph api-keys list / get / create / update / revoke`** - mint a narrowly-scoped key for
  an agent from the shell. A key is named by its id, its prefix (`pk_live_...`) or its name.
  `create` prints the secret once; `create --save-profile <name>` keeps the new key in a CLI
  profile without printing it (`--role`, `--rate-limit`, `--expires`). `update` renames a key,
  caps it (`--rate-limit` / `--clear-rate-limit`) and turns it off and on (`--inactive` /
  `--active`); `revoke` asks first (`--yes` skips). An unknown key exits 4, an ambiguous one 6,
  before any change.
- **CLI profiles: one API key per organization.** `pictograph login --profile <name>` saves a key
  as its own table in `~/.pictograph/config.toml` beside `[default]`; the root
  `pictograph --profile <name> <command>` flag or `PICTOGRAPH_PROFILE` runs as it, and
  `pictograph profiles list` shows every profile (keys masked) and which is active. Order:
  `--api-key` > `--profile` > `PICTOGRAPH_API_KEY` > `PICTOGRAPH_PROFILE` > `[default]`. A
  profile named by the flag or the environment must exist (exit 2, `unknown_profile`, with the
  profiles that do). Under `--profile` the base URL is that profile's own or production, never
  `PICTOGRAPH_BASE_URL`, so a profile's key is only sent where it was saved for.

### Changed
- `pictograph login` keeps the config file's other profiles when it writes one (it rewrote the
  whole file), and values are written escaped: a key or URL holding a quote or backslash reads
  back as it was written, and one holding a control character is refused.

### Fixed
- The bundled skill said `Client()` reads `~/.pictograph/config.toml`. It does not: the SDK reads
  `api_key=` or `PICTOGRAPH_API_KEY`; the config file is the CLI's.

## [1.69.138] - 2026-10-26

### Changed
- **A training run that names no variant or size trains what the web app trains** (server-side,
  every SDK version): RF-DETR detection and segmentation `medium` (an omitted `model_size` gave
  nano / small - while `gpu_type="auto"` sized the GPU for a medium), semantic segmentation at
  512 px (was 640), and classification at the backbone's pretrained size - EfficientNet B1-B4 at
  240 / 260 / 300 / 380 instead of a flat 224. `training.quote` shows the same plan.

### Fixed
- `training.create`'s docstring named `model_type` and no size key: the variant is `model_size`,
  the input size `image_width` / `image_height`, and it now says what a key left out trains.

## [1.69.137] - 2026-10-26

### Fixed
- **A refusal made before any request no longer says the API refused it.** `client.jobs.cancel` on a
  job that has ended, cannot be cancelled through the API, or names a cancel route outside the
  developer API raised a `ValidationError` whose `fix` read "The API refused the request as
  invalid" - no request had been sent. Each now carries its own `fix` (the job has ended: see
  `client.jobs.list()`; let it finish or cancel it in the app).
- **`DeploymentClient` constructed with the wrong `task=` raises `ValidationError`**, not
  `ServerError`: the caller's argument is wrong, not the server, and the CLI now exits 6 ("invalid
  input") instead of 9 ("retry later"). Its `fix` names the task the endpoint serves. An unknown
  `model_type` (upgrade the SDK; `infer_raw()` meanwhile) and a missing one (pass `task=` or call
  `infer_raw()`) keep `ServerError` with a `fix` that says what to do, not "contact support".

## [1.69.136] - 2026-10-26

### Added
- **Copy images into another dataset.** `client.batch.copy_to_dataset(dataset_name, image_ids,
  target_dataset_name, target_directory_path="/")` is the app's grid Copy/Paste: the copies share
  the stored files (nothing is uploaded or duplicated, and they do not count toward the image
  quota a second time) and carry their annotations, tags, training split and review stage. A name
  already in the target folder is renamed `-{n}`, and the classes the copied labels use that the
  target dataset lacks are added to it as the source defines them (colour, attributes, a keypoint
  skeleton whose joints it has). Returns a `CopyToDatasetResult` (`processed`, `failed` naming
  each id that made no copy, `renamed`, `target_dataset`, `classes_added`). Async twin on
  `AsyncClient`. CLI: `pictograph images copy <dataset> --to-dataset <name> [--to /folder]` with
  the usual selection (`--images`, `--from-file`, `--directory`, `--status`, `--split`, `--all`,
  `--dry-run`); a selection over 10,000 images runs as several calls and the report adds up
  `classes_added`. `--duplicates skip|overwrite` is refused with `--to-dataset`.
- `pictograph images copy` no longer needs `--to` with `--to-dataset` (the target dataset's root).

## [1.69.135] - 2026-10-26

### Added
- **"Annotate similar" from the SDK and the CLI.** Draw one or more polygons around an example
  object on one image; `client.auto_annotate.similar(dataset_name, image, reference_class=...)`
  (or `annotation_ids=[...]`) labels every object like it in the other images of that image's
  folder, or of the whole dataset (`scope="dataset"`), as `target_class` (the examples' class by
  default; `output_type="bbox"` / `"obb"` writes boxes). It is the app's job - one job of up to
  2,000 images, charged its measured GPU time once, when it completes (a failed or cancelled job
  is free) - and returns a `BatchJob` (`wait=False` for the kick-off; `get_batch` /
  `wait_for_batch` / `client.jobs` follow it). `quote_similar` runs the same checks and returns a
  `SimilarQuote` (the images it would label, the estimate, your balance) without running
  anything. Async twins on `AsyncClient`. CLI: `pictograph auto-annotate similar <dataset>
  <image> --class <name> | --annotation <id> [--scope dataset] [--target] [--output-type]
  [--confidence] [--quote] [--no-wait] [--json]`.
- The SAM3 tool card (`pictograph tools describe sam3`) has a `similar` mode.

## [1.69.134]

_Not published on its own; first released in 1.69.135._

### Added
- **A deployment's stream limit and its streams.** `Deployment.stream_limit` is how many streams it
  runs at once - its `max_containers` times the stream sessions each container holds (a webcam, an
  RTSP or WebRTC camera, the app's Test tab; sessions are opened on its gateway, beside `/predict`).
  `0` for a deployment provisioned before streams, until it is paused and resumed.
  `DeploymentRuntime.streams` counts the containers serving its streams - never in `containers` or
  `state`, which stay its predicts'.

## [1.69.133] - 2026-10-25

### Changed
- **A deployment has no request ceiling unless you set one.** The gateway used to refuse
  past 300 requests a minute by default - a single 20 fps stream (1,200 a minute) was
  refused 3 frames in 4. Now `client.deployments.create(..., rate_limit_rpm=...)` sets a
  ceiling when you want one, `update(..., rate_limit_rpm=...)` changes it (`0` removes it),
  and `Deployment.rate_limit_rpm` reads it back (None: none). The async client, the CLI
  (`--rate-limit` on `deployments create` and `update`) and the `create_deployment` agent tool
  take it too. A ceiling no longer lives in `inference_config` (the API refuses it there).
- **A deployment's data transfer is billed per GiB**, beside its uptime: each image sent
  through its endpoint and its answer. `quote().transfer_per_gib_micro_usd` and
  `compute_options().transfer_per_gib_micro_usd` give the price (the same on every GPU and in
  every region); `Deployment.transfer_bytes` and `Deployment.transfer_cost_micro_usd` read
  what it has sent so far and its part of `accrued_cost_micro_usd`.
- `DeploymentClient`'s `rate_limited` error says the ceiling is the deployment's own setting
  and how to raise or remove it.

## [1.69.132] - 2026-10-25

### Added
- **A deployment runs in a region you choose.** `client.deployments.create(..., region=...)`
  runs it in `"us-east"` (Virginia) or `"us-west"` (Oregon), or `"auto"` - the default, the
  region nearest where the call is made. Choose the region nearest the cameras and clients
  that will call it; it is set at create and never changes. `quote(region=...)` and
  `compute_options(region=...)` price a region's GPUs at its own rate, and
  `compute_options().regions` lists the regions (`DeploymentRegion`: `id`, `label`,
  `location`, `ping_url`). `Deployment.region` reads it back, and a deployment's
  `endpoint_url` names its region: only that region's gateway serves it. The async client,
  the CLI (`--region` on `deployments create`, `quote` and `compute-options`, which lists
  the regions; the region beside each deployment) and the agent tools take it too.
- `DeploymentClient` names a `wrong_region` answer (a URL naming another region than the
  deployment's) with what to do: call its `endpoint_url` exactly as it is.

## [1.69.131] - 2026-10-23

### Added
- **Rename a deployment and write its README.** `client.deployments.update(deployment,
  name=..., readme=...)` (and the async twin; the CLI's `deployments update --name ...
  --readme ...`) changes them beside its autoscaling, only what is given: a rename keeps its
  endpoint and its token, and `readme=""` clears it. A name another live deployment of the
  organization holds is a `ConflictError`. `Deployment.readme` reads it back. The CLI says a
  paused deployment "takes this scaling when it is resumed" only when a scaling flag was given.

## [1.69.130] - 2026-10-23

### Fixed
- **How long a deployment takes to come up, said as measured.** Every docstring, the CLI's
  help, the bundled skill, the `pictograph init` template, the example and the agent tool's
  description said a deployment turns `active` "in seconds" once its model's TensorRT engine
  is built. It takes about a minute: its server is deployed and started (measured 40 - 90 s),
  and a model's first deployment on a GPU at a precision, which builds the engine first, a few
  minutes. Only the words changed.

## [1.69.129] - 2026-10-23

### Added
- **Change a deployment's autoscaling after it was created.**
  `client.deployments.update(deployment, min_containers=..., max_containers=...,
  scaledown_window=...)` (async twin on `AsyncClient.deployments`) takes the deployment by name
  or id, sends only what you pass and returns the `Deployment` with its new scaling. It raises
  `ValueError`, before any request, when nothing is given. An `active` deployment takes the
  change at once, with no redeploy and no restart; a `provisioning` one when it is up, a
  `paused` one when it is resumed. `min_containers` above `0` keeps that many containers
  running and billed whether or not requests come; `0` lets the deployment scale to zero after
  `scaledown_window` idle seconds (nothing is billed while it sleeps; the next request wakes
  it). Raising `min_containers` needs spendable compute credit (`PaymentRequiredError`); a
  failed or terminated deployment's scaling cannot change (`ConflictError`); a live deployment
  that refuses the change answers `502` with nothing changed, and the SDK retries it. The GPU
  and precision are not changeable this way: deploy again.
- **CLI:** `pictograph deployments update <deployment> [--min-containers N] [--max-containers N]
  [--scaledown-window SECONDS]` (`--min`, `--max`, `--scaledown` too) prints the deployment
  with its new scaling, says on stderr when a paused or provisioning deployment will take it,
  and is refused before any request (exit `6`) when no option is given. `deployments create`
  takes `--scaledown-window` beside `--scaledown`, so the two commands take the same flags.

### Fixed
- `pictograph deployments resume <one deployment>` prints the deployment as `create`, `wait` and
  `get` do (name, status, GPU, precision, endpoint, and `runtime` once it is active), as 1.69.128
  said it would; it printed only its id and status.

## [1.69.128] - 2026-10-23

### Added
- **What an active deployment is doing right now.** `Deployment.runtime` (new
  `DeploymentRuntime`) is `None` unless the deployment is `active`; then `runtime.state` is
  `"live"` (a container up and serving: `containers` of them), `"starting"` (a container being
  created, its engine loading: `creating`), `"waiting"` (a request waiting and no GPU found for it
  yet, since `waiting_since`; or a warm minimum with no container yet), `"asleep"` (scaled to
  zero: the next request wakes it) or `"unknown"` (the compute platform did not answer in time),
  read at `checked_at`. `state` is a `str`, so a state added later still parses. Reading it never
  wakes the deployment. It rides on every deployment the API answers - `list`, `iter`, `get`,
  `create`, `pause`, `resume`, sync and async; `wait_until_active` is unchanged.
- **CLI:** `pictograph deployments list` shows the live state beside the status
  (`active · live (2)`, `active · starting (1)`, `active · waiting for a GPU 1m42s`,
  `active · asleep`; the wait is measured on the server's clock), and `get`, `wait`,
  `create --wait` and `resume --wait` print it as `runtime`.
- The `list_deployments` / `get_deployment` agent tools say an active deployment's
  `runtime.state` is in what they return.

## [1.69.127] - 2026-10-23

Deployments run on PRT, Pictograph's realtime engine: a TensorRT engine of the model, on a GPU
only (T4, L4 or A100), at a precision. Breaking changes ship in place (no external consumers yet).

### Added
- **`client.deployments.wait_until_active(deployment, timeout=900.0, poll_interval=3.0)`**
  (async twin on `AsyncClient.deployments`). A deployment answers `provisioning` at create and
  resume and turns `active` when its server is up: seconds when the model's engine is already
  built for its GPU and precision, a minute or more for a model's first deployment there, which
  builds it first. Takes a name, an id, or the `Deployment` `create` / `resume` returned; resolves
  a name once, then polls by id. A failed deployment raises `ApiError` with `code="job_failed"`
  (its `error_message` in the message), a paused or terminated one `code="job_cancelled"` (the
  deployment is the error's `response`), and a timeout raises `PollTimeoutError`.
- **`precision`** on `deployments.create` (`"fp32"`, the default, or `"fp16"`), typed as the new
  `DeploymentPrecision`.
- `Deployment` gains `precision`, `version_id`, `engine_build` (the TensorRT engine build a
  provisioning deployment waits on: the same `EngineBuild` record a workflow run carries, now in
  `pictograph.models.engine_build`), `error_message`, `cost_per_hour_micro_usd`,
  `max_cost_per_hour_micro_usd`, `accrued_cost_micro_usd`, `metrics` (new `DeploymentMetrics`:
  the gateway's request counts and latency), `updated_at` and `paused_at`.
- `DeploymentQuote` gains `container_cost_per_hour_micro_usd`, `warm_cost_per_hour_micro_usd`,
  `warm_cost_per_day_micro_usd` and `max_cost_per_hour_micro_usd`; `DeploymentComputeOption`
  gains `cpu_cores`, `memory_gib` and `cost_per_hour_micro_usd`.
- **The precisions a deployment takes, in the server's words**: `deployments.compute_options()`
  returns the new `DeploymentComputeOptions` - `options` (the GPU tiers, as before) and
  `precisions` (new `DeploymentComputePrecision`: `precision`, `label`, `description`; `fp32`, the
  default, first) - the same list a workflow's Model block offers. `pictograph deployments
  compute-options` prints a precisions table beside the GPU tiers (`--json` prints both).
- **`DeploymentClient` reads what the gateway reports**: `backend` is `"tensorrt"` when it names
  PRT (`X-Pictograph-Engine: prt`; a gateway that names no engine reads `"onnxruntime"`, as
  before), `device` is `X-Pictograph-Device`, and `inference_ms` is the engine's own `infer` time
  from `Server-Timing` (it was always `None`). The result shape is unchanged.
- **`DeploymentClient` errors carry the gateway's slug as `code`** (`deployment_not_active`,
  `deployment_starting`, `overloaded`, `rate_limited`, `inference_timeout`,
  `deployment_unreachable`, `gateway_unavailable`, `unauthorized`, ...) with a `fix` for each, and a sentence when the
  body has none. A `503` with `Retry-After` (a deployment starting or at capacity) is retried
  after it, through the new `RetryPolicy(retry_after_statuses=...)` (default `{429}`, so the main
  client is unchanged).
- **CLI:** `pictograph deployments create --precision fp32|fp16 --wait [--timeout]` (a create
  whose wait fails or runs out still prints the one-time token), `pictograph deployments wait
  <deployment> [--timeout] [--poll-interval]`, `deployments resume --wait`, and `deployments
  quote --max-containers` / `--max` (`create` takes `--min-containers` / `--max-containers` too).
  `deployments list` shows each deployment's precision and engine build, `compute-options` each
  GPU's container and hourly rate. The `pictograph init` AGENTS.md template creates its
  deployment with `--wait` and says why.

### Changed
- `deployments.compute_options()` returns `DeploymentComputeOptions` instead of a list of
  `DeploymentComputeOption`: read `.options` for the GPU tiers (and `.precisions` beside them).
  The CLI's `compute-options --json` prints `{"options": [...], "precisions": [...]}`.
- `DeploymentClient` and `deployments.connect()` default to a 150 s `timeout` (was 60 s): the
  gateway holds the first request to a scaled-to-zero deployment for up to 120 s while its
  container starts, and a shorter timeout abandoned requests it was about to answer.
- `deployments.quote(gpu_type="t4", min_containers=0, max_containers=1)` and
  `deployments.create(..., gpu_type="t4", ...)`: `gpu_type` no longer takes `None` (there is no
  CPU tier to mean), and `quote` takes `max_containers`.
- The agent tool `create_deployment` takes `precision` and no `compute_type`; the deployment
  tools' descriptions say a deployment provisions before it is active.

### Removed
- **The CPU tier.** `compute_type` is gone from `deployments.create` and `deployments.quote`, and
  `--compute` / `--compute-type` from the CLI: TensorRT needs a GPU. `Deployment.compute_type`
  still parses `"cpu"` for a deployment made before the GPU-only engine (it cannot be resumed).
- `Deployment.cost_per_hour` and `Deployment.accrued_cost_credits`, which never matched the API
  (they always read their defaults): use `cost_per_hour_micro_usd` / `accrued_cost_micro_usd`.

## [1.69.126] - 2026-10-23

### Added
- **One view of every job.** `client.jobs` lists the work your organization is running -
  training runs, batch auto-annotation, workflow runs, model evaluations, exports, and the
  background jobs behind imports, video extraction and bulk image operations - newest first,
  in one status vocabulary (`queued`, `running`, `completed`, `failed`, `cancelled`):
  `jobs.list(status="active" | "finished" | "all" | <status>, type=)`, `jobs.get(id)`,
  `jobs.wait(id)` (raises `ApiError` with `code="job_failed"` / `"job_cancelled"`, or
  `PollTimeoutError`) and `jobs.cancel(id)`, which cancels through the route for that kind of
  job (named by the job's `cancel_path`; a job without one raises `ValidationError` before
  any request). Async twins on `AsyncClient.jobs`. New model `Job`.
- **CLI:** `pictograph jobs list [--status] [--type] [-n]`, `jobs get`, `jobs wait`
  (`--timeout`, `--poll-interval`; exit 10 when still running) and `jobs cancel`. The
  `pictograph init` AGENTS.md template and the bundled skill name them.

## [1.69.125] - 2026-10-22

### Removed
- **`WorkflowRun.engine` and `WorkflowRunSummary.engine`.** Every workflow run runs on PRT,
  Pictograph's realtime engine (the ONNX workflow runner was retired), so a run no longer names
  its engine, and `pictograph workflows runs` drops its engine column. A server that still sends
  the field parses as before (it is ignored).

### Changed
- `WorkflowRun.has_log`'s note: every run writes a log, unless its log could not be opened
  (the run's `warnings` say so).

## [1.69.124] - 2026-10-22

### Added
- **Start from a public dataset.** `client.explore` reads the public catalog - the datasets
  and models any organization published to Explore, as the app lists them:
  `explore.datasets(search=, class_name=, sort=)` / `iter_datasets`, `explore.dataset(ref)`
  (the card, license, every class) and `explore.models(search=, model_type=, sort=)` /
  `iter_models`. A public dataset or model lives in another organization, so it is named
  `"org/name"` - the organization's slug and its own slug or name; every row's `ref` is that.
  Models `PublicDataset`, `PublicModel`, `PublicOrganization`. Async twin `AsyncExplore`.
- **`client.datasets.import_public(ref, name=None, wait=True)`** imports a public dataset into
  your organization as a private copy - the app's "Import Dataset": the source's classes,
  license and attribution come along, its images are referenced rather than copied (a large
  dataset is ready in minutes), and the copy stays yours if the source is unpublished. A name
  you already use gets `(imported)`; read `dataset_name`. A copy past the plan's image limit is
  refused (`PaymentRequiredError`, `image_limit_exceeded`) before anything is made. Returns a
  `PublicDatasetImport`; `get_public_import(import_id)` and `wait_for_public_import(import_id)`
  follow one started with `wait=False` (a failed or cancelled import raises `ApiError` with
  `code` `job_failed` / `job_cancelled`; a timeout raises `PollTimeoutError` and the import
  keeps running).
- CLI: **`pictograph explore datasets | dataset | models`** (`--search`, `--class`, `--task`,
  `--sort`, `-n`; the table's REF column is what the next command takes, never wrapped), and
  **`pictograph datasets import-public <org/dataset> [--name] [--no-wait]`** /
  **`datasets import-status <import-id> [--wait]`**. `pictograph models fork` also takes one
  `org/model` argument (the REF `explore models` prints) besides `ORG MODEL`.

## [1.69.123] - 2026-10-22

### Added
- **`pictograph train quote` / `client.training.quote(...)`**: check and price a training run
  without starting it. It takes `train start`'s arguments (no name), runs every check a start
  runs - so it fails the same way, with the same exit code - and returns the GPU the run
  would use, what `--gpu auto` picks, whether the config's predicted peak memory fits each
  tier and each tier's live price per minute, how much of each class the export can train
  on (a class with nothing to train on is named), the estimate the app's training dialog
  shows (`estimate.total_micro_usd`; a run is billed once, on success, for the GPU time it
  used), the balance, `can_start` and what blocks a start (`blocking`: the balance, the key's
  role, a key whose creator was removed). Writes nothing, charges nothing, any role may ask;
  a quote that cannot start still exits 0 and says why on stderr. Async twin
  `AsyncTraining.quote`; models `TrainingQuote` and friends; agent tool
  `quote_training_run`.
- **`--json` is accepted by every command.** A command that only ever prints JSON takes it
  and changes nothing (it used to refuse it: "No such option: --json", exit 6 - an agent
  that passes `--json` everywhere hit that on `images list` and `annotations get`); one that
  prints a sentence or a table now has a real `--json`: `datasets delete / freeze /
  restore`, `images delete`, `notifications unread-count / read / read-all / delete`,
  `train logs`, `augment ops`, `agents list-tools` (every tool, full description and cost in
  micro-USD), `agents export-tools --output`, `init`, `login`.
- `train start --gpu auto` is documented (`--help` names it), and `train start` / `train
  quote` take `--config` as a JSON object or the path to a JSON file (a downloaded
  `config.json` works); a malformed value is a usage error (exit 6) naming `--config`.
- The agent tool `auto_annotate_dataset` takes `directory_path` (one folder) and `model` (a
  trained model instead of SAM3), as `pictograph auto-annotate dataset` does; `classes` is
  optional with a model. `train_pipeline` takes `gpu="auto"`.

### Fixed
- The agent tool `train_pipeline` told agents it "creates a timestamped export"; training
  runs off an export the caller names, and the tool has not made one since July 2026. Its
  description now says to create (and review) the export first and to quote the run.
- `AsyncTraining.create`'s docstring said it deducts the estimated cost up front; training is
  charged once, on success.

## [1.69.122] - 2026-10-21

### Added
- **`pictograph annotations import-coco / import-yolo / import-voc`**: import a COCO file, a
  folder of YOLO `.txt` labels or a folder of Pascal VOC `.xml` files onto a dataset that
  already holds the images (folders are searched recursively; two label files with one name
  are refused). YOLO's class list comes from `--classes` (a `data.yaml`, `classes.txt` or
  `obj.names` file, or `car,truck,bus`), else from the first of those files in the label
  folder or the two above it (where Ultralytics and Roboflow exports put `data.yaml`; read
  without PyYAML too). A label that numbers a class past the end of the list is refused
  before anything is sent - it used to be dropped without a word. A VOC file lands on the
  image its `<filename>` names. The report (`images_saved`, `annotations_saved`,
  `unmatched_files`, `failures` with a reason each) prints on stdout; a failed file exits 1,
  nothing matching exits 4. `datasets import-coco` stays as the same command.
- **`pictograph models versions / set-version / files / download-file`**: list a model's
  versions with each one's headline metric and which is served, roll back or forward to one
  (`set-version MODEL 2`, a label, `v2` or an id; `--clear` follows the newest ready version
  again), list the files of the served version or any (`--version`, `--all-versions`; ONNX,
  PyTorch, fp16, TensorRT, ExecuTorch, config.json), and download one by name.
- **`pictograph annotation-comments list / add / reply / edit / resolve / delete`**: the notes
  on an image's annotations from the CLI (`list --unresolved` shows the open threads).

### Fixed
- **An annotation import never guesses which image a file is for.** A label file matches the
  image with its exact name, else the one image with its stem - `a.txt` (YOLO) and `a.xml`
  (VOC) now match `a.jpg`; before, only an exact name did, so a YOLO folder matched nothing.
  When two images share the name (`a.jpg` in two folders, or `a.jpg` and `a.png`), the file
  is reported in `failures` and neither image is touched; before, the import REPLACED the
  annotations of whichever image happened to be listed last. A second file for an image
  already matched is reported the same way.
- An import's rejected save names the file it came from, not the image's id.
- An import's missing classes are added to the dataset's classes (sent with `classes_base`),
  so a class someone added meanwhile is kept instead of being replaced.

## [1.69.121] - 2026-10-21

### Added
- **Bulk image changes from the CLI:** `pictograph images move` (`--to /folder`; a name already
  there gets `-1`), `images copy` (`--to`, `--duplicates rename|skip|overwrite`,
  `--with-annotations`), `images set-status --to new|annotate|review|complete`, `images archive`
  (asks first; `--yes`) and `images restore`. Each acts on exactly one selection: `--images`
  (UUIDs), `--from-file ids.txt` (or `-` for stdin), filters (`--directory`, exactly that folder;
  `--status`; `--split`) or `--all` - nothing is selected by default, so a typo never means every
  image. `--dry-run` prints the count and the first ids. A selection over 10,000 images runs as
  several calls, added up into one report (`selected`, `processed`, `failed` with a reason per
  image, `affected_directories`); some images failing exits 1. `restore`'s filters select among
  the archived images.

### Changed
- A "not found" on the CLI names the command that lists what exists
  (`pictograph datasets list`, ...) instead of the SDK's Python advice (`.iter()`).

## [1.69.120] - 2026-10-21

### Added
- **`pictograph classes list / add / update / remove`** - a dataset's classes from the CLI:
  list them (name, type, colour, attributes, joints; `--json`), add one with `--type box |
  polygon | polyline | keypoint | tag` (`bbox` accepted for `box`), `--color`, `--attributes
  file.json`, `--skeleton file.json` (a keypoint class's joint template), change a class's
  colour, attributes (`--clear-attributes`) or skeleton, and remove one (the same as
  `annotations delete-class`; `--type bbox` now reaches the stored `box` class). A class is its
  name AND its type; `--type` picks one when a name has several. Every change reads the list,
  edits it and sends what it read as `classes_base`, so a class someone added in the app
  meanwhile is kept.
- **`pictograph datasets update --readme FILE`** (or `-` for stdin): replace the dataset card.
- `client.datasets.update(..., classes_base=...)`: the class list you read. With it the edit is
  merged onto the stored list instead of replacing it (sync and async).
- **`DatasetClass.skeleton`** (`SkeletonTemplate`: `nodes` of `SkeletonJoint(name, x, y)`, 0-indexed
  `edges`), exported from `pictograph`.

### Fixed
- A keypoint class's joint template was dropped on read (`DatasetClass` had no `skeleton`), so
  `datasets.update(classes=ds.classes ...)` - a full replace - erased it. The template now
  round-trips, and the developer API accepts it on a write (it refused the key before).

## [1.69.119] - 2026-10-21

### Added
- **`pictograph auto-annotate dataset <dataset>`** drafts labels for a whole dataset, or one
  folder of it (`--directory /val`, exactly that folder): SAM3 finds the `--classes` you name
  (`"car:bbox,person:polygon"`), or `--model` runs a trained model (classes optional). Images
  that already have annotations are skipped unless `--overwrite`, which adds the new drafts
  beside them. `--limit`, `--confidence`, `--sahi` / `--sahi-slice-size`, `--no-wait`,
  `--timeout`, `--json` (the whole report). It prints what it drafted, skipped and held back,
  the annotations added and the job's id, says to review the drafts before training (least
  certain first: `images list --min-confidence-lt 0.5`), and exits with the batch's own error
  code when the job cannot run (7 out of credit, 1 a job that ended failed, 10 a wait that ran
  out), still printing the report. Before it, drafting a dataset meant `auto-annotate batch
  --images` with every filename on the command line.
- `client.auto_annotate.dataset(...)` takes `directory_path`, `model`, `sahi`,
  `sahi_slice_size` and `wait` (``False`` submits and returns with `job_id` set).
  `AnnotateReport.job_status` is the job's status when the call returned;
  `AnnotationFailure.error_type` / `.code` keep the class and code of the error that stopped
  the batch.

### Fixed
- `client.auto_annotate.dataset` read the dataset with one request capped at 10,000 images, so
  a bigger dataset was drafted in part - and one whose first 10,000 images were annotated was
  reported as having nothing to draft. It now pages through every image.
- The report names the batch job even when the wait runs out or the job ends failed (it
  submits, then waits), so the job can still be followed or looked at.

## [1.69.118] - 2026-10-21

### Added
- **CLI failures an agent can branch on.** Every failure exits with one code per kind: `1`
  failed (a job that ended failed or cancelled, inputs of a batch that failed, a declined
  confirmation), `2` no API key or the key refused, `3` forbidden (role or plan), `4` not found,
  `5` conflict (exists, a dataset in cold storage, a job not finished), `6` invalid input (a bad
  flag or value, a missing or malformed file, a request the API refused), `7` not enough compute
  credit, `8` rate limited, `9` server error or network, `10` a `--wait` that ran out while the
  job keeps running, `130` interrupted. Until now every SDK error exited 1 and a usage error 2.
- **A JSON error.** With `--json`, or `PICTOGRAPH_OUTPUT=json` in the environment, a failure is
  one line of JSON, the last line on stderr: `{"error": {"code", "message", "exit_code", "type",
  "status", "retry_after", "details", "fix", "docs_url", "request_id"}}`, every key present.
  `code` is the API's own error code when it sent one (`dataset_cold`, `insufficient_credits`)
  and otherwise the kind's (`not_found`, `usage_error`, `missing_command`, `invalid_input`,
  `file_not_found`, `job_failed`, `wait_timeout`, ...); `details` carries the 402's credit
  fields, an invalid request's or file's field errors, a failed job's `id` and `status`, the
  parameter a usage error is about, the commands a group takes when none was given.
- **`PICTOGRAPH_OUTPUT=json`** also turns `--json` on for every command that has it.
- A failed line of a batch (`models predict`, `deployments predict`, `sam3 predict` over several
  inputs) carries `error_code`; a batch stopped by an error that would fail every input exits
  with that error's code (2, 3, 7 or 8) instead of 1.
- `ApiError.code` is `"job_failed"` or `"job_cancelled"` when a `wait_for_*` helper's job ended
  without succeeding (`pictograph.exceptions.job_end_code`); the job is still `e.response`.
- `ValidationError` carries a `fix`, like every other API error.

### Changed
- A usage error (a missing argument, an unknown option, a value out of range) exits `6`, not
  click's `2`: `2` now means only "no key, or the key was refused".
- A malformed annotation or JSON file, or a file that does not exist, is a one-line error
  (exit `6`) instead of a traceback. An unexpected exception (a bug) keeps its traceback.

## [1.69.117] - 2026-10-19

### Added
- **Model evaluation from the CLI.** `pictograph models evaluate <model> --dataset
  <dataset> --export <export>` scores a model against one of a dataset's exports on Pictograph
  (`--iou`, `--confidence`; checked against the API's bounds before any request) and prints the
  new evaluation's id; `--wait` blocks until it finishes and prints its metrics: precision,
  recall, F1 and mAP per class for a detector or an instance-segmentation model, accuracy for a
  classifier, pixel mIoU and Dice for semantic segmentation. `pictograph models evaluations
  [<model>] [--dataset <name>] [--limit N]` lists the organization's evaluations, newest first.
  `pictograph models evaluation <id>` shows one; `--wait` waits for it, `--report
  evaluation.json` writes its full JSON report (the app's Download JSON), `--cancel` stops it.
  Every command takes `--json`. A wait that runs out says the evaluation keeps running and
  names the command that waits again; a report on an evaluation that has not completed says
  why instead of the API's 409; an `.html` or `.pdf` report path is refused (the developer API
  serves the JSON report; the HTML report is built in the app).

## [1.69.116] - 2026-10-18

### Added
- **`WorkflowRun.engine_build`** (and on `WorkflowRunSummary`): the TensorRT engines a run builds.
  The first run of a model on a GPU at a precision builds its engine before any frame (a minute or
  two) and caches it; later runs on that GPU start in seconds, and the build is not billed. While it
  builds, a `processing` run's `engine_build.state` is `"building"`: each model (`EngineBuildModel`:
  `model_id`, `name`, `precision`, `state`, `started_at`, and `estimate_s` - how long builds like
  it took on that GPU, when it has built others). A run that built engines keeps the record
  (`"built"`, each model's `build_s`); a run whose engines were cached has `None`.

## [1.69.115] - 2026-10-18

### Changed
- **A Model block holds its own precision; a workflow's compute is its GPU.** A Model block's
  config takes `"precision": "fp32"` (the default, the model as trained) or `"fp16"` (half
  precision: faster, accuracy-equivalent). `WorkflowCompute` is `{gpu}`; `run()` and `invoke()` take `gpu=` only - the
  `precision=` keyword is gone, as is the CLI's `--precision` (set it in the graph, or in the app's
  Model block). The server refuses a `precision` in a compute and says where it lives.
  `WorkflowRun.compute` / `WorkflowRunSummary.compute` are a `WorkflowRunCompute`: the GPU the run
  ran on and the precision its model ran at.

## [1.69.114] - 2026-10-18

### Added
- **A compute option names its GPU's memory.** `WorkflowComputeGpu.vram_gb` and
  `DeploymentComputeOption.vram_gb` (`None` on CPU): 16 on a T4, 24 on an L4 - what decides
  whether a model fits. `pictograph workflows compute-options` and `pictograph deployments
  compute-options` show it in a `vram` column.

### Changed
- **A workflow runs on a T4 (the default) or an L4.** The A10G is no longer a workflow GPU: the L4
  supersedes it for inference (the same 24 GB, newer silicon, a lower rate), as it already had for
  deployments. `--gpu a10g` / `compute={"gpu": "a10g"}` are refused by the server with the GPUs
  that remain.

## [1.69.113] - 2026-10-18

### Added
- **A workflow's compute: its GPU and its model's precision.** `client.workflows.compute_options()`
  lists the GPUs a workflow runs on (`t4`, the default; `l4`; `a10g` - the GPUs with a video
  encoder) with the price of a minute on each, and the precisions (`fp32`, the default; `fp16`,
  Pictograph's realtime engine's fast mode - accuracy-equivalent, not output-identical; a run on
  the ONNX runner stays at fp32 and says so in its warnings). `create(..., compute=...)` /
  `update(..., compute=...)` set a workflow's own; `run(workflow, gpu=..., precision=...)` and
  `invoke(..., gpu=..., precision=...)` set one run's. A run is billed per measured second at its
  GPU. New models `WorkflowCompute`, `WorkflowComputeOptions`, `WorkflowComputeGpu`,
  `WorkflowComputePrecision`; `Workflow.compute`, `WorkflowRun.compute` and
  `WorkflowRunSummary.compute` say what a workflow and a run run with. Async twins.
- CLI: `pictograph workflows compute-options [--json]`; `--gpu` / `--precision` on `create`,
  `update`, `run` and `invoke`.

## [1.69.112] - 2026-10-18

### Added
- **A workflow run's log.** A run on PRT writes a log as it runs - each trigger that fired,
  each capture and its upload, the engine's stats, and on paid plans every frame as Pictograph
  JSON - and the SDK reads it back: `client.workflows.run_log(run_id, stream="events" | "frames"
  | "stats", ...)` one page at a time (`next_cursor` until the last), filtered by class, track,
  confidence, source, event type or trigger; `iter_run_log(...)` pages for you (`max_total`
  stops early); `run_log_summary(run_id)` counts each stream from the log itself and says
  whether the plan logs frames (`log_frames`). Async twins on `AsyncClient`. New models
  `RunLogPage`, `RunLogRecord`, `RunLogSummary`, `RunLogStreamSummary`.
- `WorkflowRun.has_log` / `WorkflowRunSummary.has_log`: whether the run wrote one.
- `pictograph workflows log RUN [--stream frames|events|stats] [--limit N] [--newest-first]
  [--full] [--class C] [--track T] [--min-confidence X] [--source S] [--type T] [--trigger T]
  [--summary] [--json]`.

## [1.69.111] - 2026-10-17

### Added
- **A workflow run names the engine that ran it.** `WorkflowRun.engine` and
  `WorkflowRunSummary.engine` (and the `engine` column of `pictograph workflows runs`):
  `"onnx"` (the ONNX runner) or `"prt"` (PRT, Pictograph's realtime engine, on the GPU end
  to end). A string, never a Literal, so an engine this SDK has not heard of still parses;
  a server that does not say ran it on ONNX.

## [1.69.110] - 2026-10-17

### Fixed
- **A keypoint instance's COCO box is one a detector can learn.** `formats.to_coco` writes
  an instance's box with no side shorter than 5% of the image's shorter side (when
  `image_sizes` gives the size), centred on its points and clipped to the image. The
  enclosure of a lone landmark is a 1 px square, and a box-matched trainer (RF-DETR's
  IoU-aware class target, the YOLO task-aligned assigner) cannot be taught a box it can
  never overlap: a landmark model trained on 1 px boxes topped out at about 1% confidence,
  and COCO's OKS, which scales by the box `area`, needed sub-pixel accuracy. The new
  `pictograph._keypoint.trainable_bbox` is the backend's `trainable_box`, LOCKSTEP (B543).
  `instance_bbox` still returns the honest enclosure.
- **`AsyncClient.images.download` addresses the image by its path**, like the sync client:
  a bare filename is the dataset's root, `folder/name.jpg` a folder's image, and no lookup
  is made (a UUID is looked up once and checked to be in the dataset). It used to resolve
  the name with `images.list` and stream the by-id route (B524).

## [1.69.109] - 2026-10-17

### Added
- **CPU deployments from the CLI.** `pictograph deployments create` takes
  `--compute-type cpu|gpu` (alias `--compute`; default `gpu`) - CPU is the cheapest tier,
  for a light model - and `--gpu` (default `t4`) applies only to a GPU deployment.
  `deployments quote` takes the same pair. A CPU deployment with `--gpu`, an unknown
  compute type, or a GPU tier deployments do not offer is refused before any request.

### Fixed
- `client.deployments.quote()` (sync and async) defaults `gpu_type` to `"t4"`, as
  `create` does: a bare `quote()` asked for a GPU deployment without naming one, which
  the API refused. A CPU quote no longer sends a GPU type.
- The retired A10G is no longer offered for deployments: `DeploymentGpuType` (the tiers
  you choose from) is `"t4" | "l4" | "a100"`, the CLI help lists those, and so does the
  agent tool's `create_deployment` schema. What a deployment REPORTS (`Deployment.gpu_type`,
  `DeploymentComputeOption.gpu_type`) is read as a plain string, so a deployment made on a
  retired tier, or a tier added later, still reads. A10G remains a TRAINING GPU.

## [1.69.108] - 2026-10-17

### Added
- **Run a workflow on a link or on bytes: `client.workflows.invoke` and
  `pictograph workflows invoke`.** `invoke(source="https://...")` hands the link to
  Pictograph, which downloads it into your organization's storage and runs over the
  copy - nothing passes through your machine (a video up to 1 GB, an image up to 25 MB,
  within ten minutes). The kind comes from the link's extension; for a link without one
  pass `{"kind": "video", "url": ...}` (`WorkflowInvokeSource.url`, new). That one
  request waits up to `URL_INVOKE_TIMEOUT_SECONDS` (720 s) for the download.
  `invoke(source=<bytes>)` reads whether the bytes are a video or an image from their
  signature (MP4, MOV, M4V, AVI, MKV, WebM, JPEG, PNG, WebP, BMP, GIF) and uploads them
  like a file; HEIC / AVIF and anything else raise `ValueError` before any request. The
  async client takes the same.
- CLI: `--file` takes a file on disk, a link, or `-` (a video or image piped in);
  `--video` / `--image` take a storage URI (`gs://...`) or a link. A local path given to
  `--video` / `--image` is refused with a pointer to `--file` (it used to fail on the
  server).
- The transport's `upload_external` takes bytes as well as a path.

### Changed
- `client.sam3.predict` waits up to 300 s (was 120 s): a first call after a quiet spell
  starts a GPU, measured at 84 s cold.

## [1.69.107] - 2026-10-17

### Added
- **SAM3 on any image: `client.sam3.predict` / `AsyncClient.sam3.predict` and
  `pictograph sam3 predict`.** Until now SAM3 ran only on an image already in a
  dataset. `predict(image, text= | box= | points=)` sends the image itself - a path,
  an `http(s)` URL (fetched on your machine, then uploaded) or bytes - with ONE prompt
  and returns a `Sam3Prediction`: the annotations, the upright image's `width` /
  `height` (EXIF orientation applied - the space every coordinate is in), the
  `image_sha256` the session fee is charged against, the `confidence_threshold` that
  applied and `degraded` (a crowded image whose matches did not all fit in GPU
  memory). Nothing is saved. `negative_points` / `negative_boxes` carve regions out;
  `output="bbox"` returns boxes; `confidence` defaults by prompt (0.3 text, 0.5 box,
  0.75 points), as on the dataset prompts. A wrong prompt (none, several, a box that is
  not four numbers) raises `ValueError` before any request.
- The CLI reads the same inputs as `models predict`: paths, globs, URLs, `-` (stdin),
  `--video` (the frames a workflow samples) and `--dataset` (read-only), one JSON line
  per image for several, and it stops a batch at an error that would fail every
  remaining image (an exhausted balance, a viewer key).
- Billing: the SAM3 session fee, once per IMAGE (by its bytes) when a prompt on it
  completes - more prompts on the same image are free, and a failed prompt is free.
  `pictograph tools describe sam3` shows the price; the card's new `image` mode carries
  this call's CLI, Python and HTTP lines.

## [1.69.106] - 2026-10-16

### Removed
- **Multi-GPU training.** `client.training.create()` (sync and async) no longer takes
  `gpu_count`: every run trains on one GPU. Replicated-model (DDP) training bought about
  1.2x wall-clock for about +79% cost on the measured curve; sharded multi-GPU training is
  on the roadmap instead. The developer API refuses the field (its body is
  `extra="forbid"`), so an older SDK's `training.create()` must be upgraded.

### Added
- **`TrainingRun.warnings`** (`list[TrainingRunWarning] | None`): what the run's prep left
  out of the model and why. A model's classes are exactly the classes its TRAIN split
  supervises, so a requested class with no annotations of the kind its pipeline trains on
  (or annotated only in a validation / test split you assigned) is left out, and the
  run says so - `code="classes_not_trained"`, a `message`, and each class with its
  `reason`. The model's `class_mapping` lists only the classes it trained on. A run in
  which no selected class could be trained is refused at `create()` with a
  `ValidationError` (`no_trainable_classes`).

### Changed
- **The vendored RF-DETR architecture is re-vendored from rfdetr 1.11.2** (was
  1.8.3), in lockstep with the training image's new pin. Every model trained on
  either release rebuilds unchanged: for all eleven variants our pipelines train
  (detection Nano to Large, segmentation Nano to 2XLarge, Keypoint Preview), the
  same state dict through the new tree gives eval and export forwards
  bit-identical (`torch.equal`) to upstream 1.11.2 AND to 1.8.3, with the state-dict
  keys and shapes unchanged. The tree still needs neither `rfdetr`, `transformers`,
  `supervision` nor `pyDeprecate`; it now also keeps `requests` and `tqdm` out
  (upstream's checkpoint-rewriting `strip_checkpoint`, a training utility, is not
  vendored, see `NOTICE`).
- `inference._rfdetr.builder` follows 1.11.2's rules: a checkpoint's recorded
  `device` (the TRAINING host) is never restored, so a GPU-trained checkpoint loads
  on a CPU machine; a detection XLarge / 2XLarge checkpoint is refused by its
  weights-file name as well as by `model_name` (it used to substring-match "large"
  and rebuild as Large with a mismatched head); `RFDETRLargeDeprecated` resolves by
  name; and `RFDETRModel.predict` resizes with `antialias=False`, rfdetr's own
  convention since 1.10. (The SDK's `predict()` for RF-DETR runs the shared
  cv2 preprocess and was already on that convention.)
- The `[torch]` / `[inference]` extras now require `torch>=2.2` and
  `torchvision>=0.17`, the vendored release's own floors: its backbone uses
  `torch.compiler.disable` at import, which older torch does not have.

## [1.69.104] - 2026-10-16

### Fixed
- **`model.predict(image, confidence=X)` returns what X asks for, whatever the model was
  loaded with.** `load_model(..., confidence=0.5)` builds the model at 0.5 and `predict`'s
  `confidence` overrides it per call, but an RF-DETR (detection, segmentation, keypoints)
  still gated at the load confidence inside the model before the override applied - a
  `predict(confidence=0.2)` lost every detection between 0.2 and 0.5 - and a semantic
  segmentation model ignored the override altogether. The requested confidence now reaches
  every model on every call, on every local runtime (ONNX Runtime, TensorRT, ExecuTorch),
  matching Pictograph's servers (deployments and workflows had the same defect, fixed in
  the same change).

## [1.69.103] - 2026-10-16

### Fixed
- **`--limit` on a list command is how many rows you get, however many that is.**
  `pictograph models list -n 150` sent one request for 150 models and the API, which
  serves at most 100 a page, answered 422. `models list`, `deployments list`,
  `train list`, `datasets list` and `exports list` now page through the API until they
  have `--limit` rows (`images list` already did). The page-oriented commands that take
  `--offset` (`tasks list`, `credits history`, `webhooks deliveries`) and
  `notifications list` refuse a page larger than the API serves before sending anything
  (`--limit` 1-100, or 1-200 for deliveries), instead of passing a 422 back.
- **`--help` no longer drops a bracketed word.** The help is rendered with Rich, which
  read `[inference]` as a style tag: `models predict --help` told you to
  `pip install 'pictograph'`, and `metrics evaluate --help` described its files as
  `{image: }`. Every such word is escaped, and a test renders every command's help and
  fails if one goes missing.

## [1.69.102] - 2026-10-16

### Added
- **`pictograph models predict` and `pictograph deployments predict` run on a video's
  frames and on a dataset's images.** `--video clip.mp4 --sample-fps 2` (a path, an
  `http(s)` URL or `-` for stdin; repeat for several videos) decodes the video on your
  machine and runs the frames a workflow over the same file samples - every
  `round(fps / sample_fps)`-th frame, 1 per second by default - printing one JSON line
  per frame with its `frame` index and `t` in seconds. It needs OpenCV
  (`pip install 'pictograph[inference]'`), and says so when it is missing.
  `--dataset my-dataset [--directory /val]` reads one of your datasets' images and prints
  one line per image with its address (`val/x.jpg`) and `image_id`; it writes nothing.
  `--limit N` stops after N images or frames. A local model gets each decoded frame
  itself; a hosted model and a deployment get it as a JPEG.
- Everything is still checked before the first prediction: a video OpenCV cannot open,
  a dataset in cold storage (restore it first) or a folder with no images stops the
  command before the model is loaded.
- **A batch stops at an error that would fail every remaining input the same way** - a
  rejected key, a missing role, no credit, or hosted capacity spent for the day (a 429)
  - with a note on stderr saying what was not run, instead of printing the same error
  for every image. Any other failure is still just that image's line.

## [1.69.101] - 2026-10-15

### Fixed
- **A pose model whose joints are their own classes predicts again in local inference.**
  Training sizes the RF-DETR keypoint head over every class in the dataset (for the
  Keypoint Detection Demo: 6 joint classes, so 6 blocks of 6 joints) while the exported
  keypoint schema names only the object class the poses belong to (1 class, 6 joints).
  The decoder read 1 block from a 36-slot tensor, the slot arithmetic failed, every pose
  came back empty, and each detection was then dropped - `predict` returned no points at
  all, with no error. The decoder now recognises a head padded to the full class list and
  reads the trained (leading) blocks. Measured on a real 12-epoch model: 0 points on 4
  demo images before, a full 6-joint pose on each after.

## [1.69.100] - 2026-10-10

### Fixed
- **`predict` reads a file whose name contains `[`, `*` or `?` as that file.** 1.69.99
  read any such argument as a glob, so `frame[01].jpg` - a real file - was treated as a
  pattern: it either matched nothing ("No file matches") or, worse, matched a different
  file (`frame0.jpg`) and ran that image instead. A path that exists is now always that
  file; only an argument that is not an existing file is expanded as a pattern.

## [1.69.99] - 2026-10-10

### Added
- **`pictograph models predict` and `pictograph deployments predict` take any image, and
  several at once.** An image is a file path, a glob (`'frames/*.jpg'`, expanded by the
  CLI so a quoted pattern works in every shell), an `http(s)` URL, or `-` for image bytes
  on stdin (`curl ... | pictograph models predict "Shelf Detector" - --remote`). Give
  more than one, or pass `--jsonl`, and the command prints one JSON object per image, one
  per line, as each finishes: `{"input", "result"}` or `{"input", "error", "error_type"}`.
  One bad image does not stop the rest; the exit code is 1 when any failed. Everything is
  checked first: a pattern that matches nothing or a path that does not exist stops the
  command before the model is loaded or looked up.
- `pictograph models predict --top-k` for classification models (1-10).

### Fixed
- **`client.models.predict(name, image="https://...")` works.** The hosted call read
  every string as a file path, so a URL raised `FileNotFoundError` - while the CLI's own
  help said "path or URL". A URL is now fetched on your machine and uploaded, the same
  as local inference and `DeploymentClient` already did; `AsyncClient.models.predict`
  fetches it without blocking the event loop. A URL that does not answer 200 with a
  body raises `ValueError` naming the status.
- A batch through `pictograph models predict --remote` looks the model up once, not
  once per image, and an unknown model name stops it before the first upload.

## [1.69.98] - 2026-10-10

### Added
- **`client.tools` and `pictograph tools`: ask the platform how to call a vision tool.**
  SAM3, every ready model, every active deployment and every workflow is a tool.
  `client.tools.list()` / `pictograph tools list` names them, and
  `client.tools.describe("model/<name>")` / `pictograph tools describe <tool>` returns
  that tool's card: what it is, which inputs each way of running it accepts (file, URL,
  bytes, video, dataset), its parameters with the bounds the API enforces, the shape of
  one prediction, the exact CLI / Python / HTTP call, and what each costs. The card is
  generated by the platform from what it stores, so it cannot go stale. `--json` prints
  it for an agent; without it the CLI prints Markdown. `AsyncClient.tools` is the async
  twin. New models: `ToolSummary`, `ToolCard` (`pictograph.models.tool`).
- The `pictograph-cv` skill and the `pictograph init` AGENTS.md teach one habit:
  list, describe, then run.

### Fixed
- **Hosted model inference is free, and the SDK now says so.** `client.models.predict`
  and `pictograph models predict --remote` claimed to spend compute credits. They have
  not since hosted test inference moved to shared CPU capacity: it is free on every plan,
  one image per call.
- `pictograph auto-annotate batch --images` help said 1-500 images; the limit is 5,000.

## [1.69.97] - 2026-10-09

### Fixed
- **An export filter of "all" exports every image, not none.** The pictograph-cv skill's
  `scripts/export.py` and the `create_export` agent tool offered `all` and `in_progress` as
  `--status-filter` / `status_filter` values and sent them as written. Neither is an image
  stage, so each built an EMPTY export with no error. `all` now sends no filter, `in_progress`
  is gone, the real stages (`new`, `annotate`, `review`, `complete`) are offered, and both
  defaults are unchanged.
- **`pictograph init` writes an AGENTS.md whose commands run as written.** `train start` takes
  the export as its second argument, there is no `python -m` path through the hyphenated skill
  package, and it names only files the skill ships. Its loop: auto-annotations are drafts a
  person reviews, then export the dataset and train on the export.
- **The skill** installs `pictograph[cli]` (the CLI is that extra) and says auto-annotations are
  drafts a person reviews before you export; an agent never approves its own drafts unless the
  user says so.

## [1.69.96] - 2026-10-09

### Changed
- Docstrings and messages only, no behavior change: `bulk_resume` no longer says "(paid
  tier)" (deployments run on every plan, Free included); `Deployments.create`,
  `CreatedDeployment.auth_token`, the `deployments create` CLI note and the API key's
  `api_key` field no longer say the secret is "shown once" (the API returns it only at
  create, and a member can reveal it again in the app); `PaymentRequiredError` is the 402 for
  compute credit only, a plan-gated feature is a 403 `ForbiddenError`.

## [1.69.95] - 2026-10-09

### Fixed
- **`auto_annotate.dataset` addresses each image by its id.** A filename is unique per
  FOLDER, not per dataset. The batch mode sent the names of the images to annotate, and
  the server matched every image with that name - so with the default `overwrite=False`,
  an unannotated `b/x.jpg` also sent an already-annotated `a/x.jpg` to be annotated (and
  charged) again. The text mode prompted SAM3 by name, which could run on a same-named
  image in another folder, then saved those masks onto this image. Both now send the id.
- **`auto_annotate.point` / `box` / `text` / `batch` / `quote` take an image's id or its
  path inside the dataset (`"val/x.jpg"`) as well as its filename** (server-side, no
  signature change). An id or a path names exactly one image. A bare filename on a single
  prompt resolves dataset-root first, deterministically (it was an arbitrary first match);
  in a batch it still names every image of that name. Docstrings and the agent tool
  schemas say so.

## [1.69.94] - 2026-10-08

### Fixed
- **An image UUID can no longer act on an image in another dataset.** Every per-image
  call that takes a dataset and an image (`images.delete` / `review` / `set_split` /
  `download` / `download_bundle` / `get`, `annotations.get` / `save` / `delete`, the
  annotation comments, `search.by_similarity`, sync and async) accepts the image's UUID
  as well as its filename. The UUID was looked up across the whole ORGANIZATION and then
  re-addressed under the dataset the call named - so a UUID from dataset A passed with
  dataset B reached B's image at the same directory and filename (a copy or a fork keeps
  both), and `images.delete(..., permanent=True)` or `annotations.save` acted on THAT image.
  The image is now checked to belong to the named dataset and the call raises
  `NotFoundError` otherwise. A dataset given by id costs no extra request; by name, one.
- **The image-argument descriptions say what the routes accept.** The per-image routes
  address an image by PATH: a bare filename means the dataset root, so an image in a
  folder needs `directory/filename` (or `directory_path=` on the annotations calls). The
  CLI help, the agent tool schemas and the annotations docstrings had promised a bare
  filename works anywhere.

## [1.69.93] - 2026-10-04

### Fixed
- **`credits.estimate`'s documented example slugs are real.** The docstring, the CLI help
  and the `estimate_credit_cost` agent tool named `image_generate_imagen_fast`, an Imagen
  slug the server has answered `400 Unknown operation` since Imagen 4 was retired
  (2026-09-08). They now name Gemini 3.1 Flash - the app's default image model -
  `image_generate_gemini_3_1_flash` / `image_edit_gemini_3_1_flash`. The live estimate
  test, which still estimated the Imagen slug, covers both. `CreditLedgerEntry.operation`'s
  description gives real ledger operations (`image_generate`, `image_edit_gemini_flash`).

## [1.69.92] - 2026-10-03

### Fixed
- **`images.get(dataset, <image id>)` works.** Given an id, the synchronous client fetched
  `/images/{id}`, which serves the image's BYTES (the exports `image_url` route), and parsed
  them as JSON - every call raised `UnicodeDecodeError` on the file's first byte. It now reads
  `/images/{id}/metadata`, the route the async client already used. Getting an image by
  filename was never affected.

## [1.69.91] - 2026-10-02

### Fixed
- **An organization invite can be `declined`.** The invitee can now decline an invite (the
  web app's invite modal declines it on the server; until now its Decline only hid the modal
  and the invite stayed pending). `InviteStatus` gains `"declined"`, so listing an
  organization's invites never fails to parse a declined one.

## [1.69.90] - 2026-10-02

### Fixed
- **`auto_annotate.batch()`, `get_batch()`, `wait_for_batch()` and `cancel_batch()` work
  again.** From 2026-08-01 the API answered these with the job's id under `job`, while the
  SDK required `job_id`, so `batch()` raised a `ServerError` on every call - after the job had
  been created, charged and started. The API sends `job_id` again (beside `job`), and the SDK
  now accepts either key, so it works against any server build.
- **`video.extract_frames()` / `get_extraction()` / `wait_for_extraction()`** - the same
  fault (`job` instead of `job_id`), the same fix.
- **`connectors.import_()` / `get_import()` / `cancel_import()`** - the import's id came back
  as `job` instead of `import_id`, so `import_()` raised a `KeyError` once the import had
  begun. Both keys are accepted now.
- **Polling a cancelled V7 import no longer fails to parse.** The import worker records a
  dataset cut short by a cancel as `"cancelled"`, which `DatasetImportStatus` did not allow.

## [1.69.89] - 2026-09-30

### Added
- **`models.fork(organization, model, *, name=None)`** (sync and async) and
  **`pictograph models fork ORG MODEL --name NAME`** name the copy in your organization.
  Omitted, the copy takes the source's name; a name already in use is suffixed
  (`"Name (2)"`), so read the returned model's `name`.

### Changed
- **A forked model is a complete local copy.** The fork now arrives as version 1 of its own
  lineage with the source's weights (by reference, no byte copy), classes, metrics, training
  config, precision, license and demo, so it works everywhere your own models do - batch
  auto-annotation, workflows, deployments, evaluation, and `models.download()` /
  local inference, which returned a dead link for every fork.
- The source can be named by its **slug or display name** (the docstring always said so; the
  API now accepts both). A private, not-ready or absent source is one `NotFoundError` - the
  docstring used to promise a `ValidationError` for a not-ready one.

### Fixed
- **`auto_annotate.batch(..., model=...)` runs the model you name.** The API resolved the
  model id you sent and then ran SAM3 on the job instead (charged as a trained-model job);
  it now validates the model the way the app does and runs it.

## [1.69.88] - 2026-09-29

### Added
- **`api_keys.update(..., clear_rate_limit=True)`** (sync and async) removes a key's
  per-key cap, so the key follows its plan's limit again. `rate_limit=None` means "leave
  it unchanged", like every other field of `update`, so there was no way to take a cap
  off once set. Passing both `rate_limit` and `clear_rate_limit` raises `ValueError`.

### Changed
- **An API key's `rate_limit` is its plan's limit, or a LOWER per-key cap.** The API now
  reports the limit a key actually gets (Free 2,000 / Core 5,000 / Pro 20,000 / Team
  50,000 / Enterprise 100,000 requests per hour), and `rate_limit` on `create` /
  `update` can only hold a key below its plan, never raise it. The `create` docstring
  listed wrong per-tier numbers (Free 1k, Team 100k); it now links to
  https://pictograph.io/docs/rate-limits instead of restating them.

## [1.69.87] - 2026-09-27

### Fixed
- **Local inference (`pictograph.inference`) read `class_filter=[]` as "keep nothing"**, so a
  call with an empty class list returned no predictions, for every model type. An empty
  filter now means every class, exactly like `None`, matching the server: the vendored
  inference dispatcher is re-synced from the canonical wrappers, which carry the same fix
  for the workflow runner and batch inference (`class_filter_set`). The `DeploymentClient`
  `class_filter` docstring now says `None` or `[]` returns every class the deployment is
  configured to return.

## [1.69.86] - 2026-09-26

### Fixed
- **The Anthropic example in the `pictograph.agents.claude` docstring used `model="claude-opus-4"`,
  a model id the API does not resolve**, so the example failed as written. It now uses
  `claude-opus-5-5` (Claude Opus 5.5). Documentation only; no behavior change.

## [1.69.85] - 2026-09-26

### Fixed
- **`PaymentRequiredError.credits_remaining` was `None` instead of `0` when an
  organization was drained to exactly `0` micro-USD** - the single most common 402.
  The credit-field extractor coalesced across the (envelope-details, top-level,
  nested-detail) sources with an `or`-chain, so a legitimate, meaningful `0` was
  treated as falsy and discarded (`0 or None or None → None`). Caller code that
  formats the balance (`f"${e.credits_remaining/1e6:.2f}"`) raised `TypeError` on
  the exact case it most needed to handle. Now coalesces on "first not-None".
- **`iter(..., page_size=N)` with `N` above the backend's page cap silently dropped
  every row past the first page.** When the backend caps `page_size` (it hard-caps
  at 1000) it returns a SHORT page but sets `pagination.has_more=True`; the pager's
  "short page = last page" heuristic fired first and stopped, so
  `client.images.iter(dataset, page_size=5000).all()` on a >1000-row collection
  returned only 1000 items with no error. The heuristic now yields to an explicit
  `has_more=True` (both the sync `OffsetPager` and the async twin); a legacy
  envelope with no `pagination` object keeps the round-trip-saving heuristic.

## [1.69.84] - 2026-09-23

### Added
- `client.workflows.invoke(...)` now accepts a **local file path** as its `source`
  (WF-D local-file mode): a local video/image is streamed straight to storage via a
  signed PUT URL (no API hop) and the workflow runs over it - `invoke("wf",
  source="clip.mp4")`. New `client.workflows.upload_source(local_path)` (sync + async)
  exposes the upload step directly (upload once, invoke many); new `WorkflowUploadInfo`
  model; `pictograph workflows invoke --file clip.mp4`.

## [1.69.83] - 2026-09-23

### Added
- `client.workflows.invoke(workflow, source=..., wait=...)` (and the async twin
  `aclient.workflows.invoke`) plus `pictograph workflows invoke` - run a SAVED
  workflow on-demand over a source given AT CALL TIME, without editing the
  workflow's stored source node (the workflow-DAG equivalent of a model
  deployment's `/predict` endpoint). Slice-1 source modes via the new
  `WorkflowInvokeSource` model (`extra="forbid"`): a `dataset` (name/uuid, optional
  `directory_path`) in your org, or a `video`/`image` `gcs_uri` you own (validated
  server-side to your org's prefix). Charge-on-success like `run` (a failed or
  cancelled run is free); `wait=True` polls client-side to the terminal run.

## [1.69.70] - 2026-08-23

### Added
- **Annotation comments become a threaded, reactable channel.** `AnnotationComment`
  gains `parent_comment_id` (two-level reply threading), a grouped `reactions` list
  (new `AnnotationCommentReaction`, carrying `reaction`/`count`/`reacted`), soft-delete
  (`is_deleted` keeps a comment's place in the thread with an empty `body`),
  `is_edited`, and resolve attribution (`resolved_by` / `resolved_by_name` /
  `resolved_at`). The `annotation_comments` resource and its async twin add
  `reply()`, `react()`, `unreact()`, and `create(parent_comment_id=...)`.
  `AnnotationCommentReaction` is exported from the top-level package.

## [1.69.69] - 2026-08-20

### Added
- **`annotator` organization role.** `OrganizationRole` and `InviteRole` add
  `annotator`, a member-minus role that can annotate, soft-archive, and download
  within the datasets and directories an owner/admin grants it, but cannot
  create/delete datasets, manage API keys, upload, or permanently delete.
  `organizations.invite(role="annotator")` is now accepted. `annotator` and
  `viewer` are scoped to specific datasets/directories set in the web app.

## [1.69.68] - 2026-08-16

### Fixed
- **The vendored YOLOX inference wrapper no longer crashes on extreme-aspect-ratio
  images.** Each letterbox target axis is clamped to at least 1px, so a very wide or
  tall image (a panorama or a receipt strip) whose short side would round to zero no
  longer aborts `cv2.resize` with `(-215) !ssize.empty()`. Re-synced from the
  canonical Modal wrapper (B403). No behavior change for normally-proportioned images.

## [1.69.67] - 2026-08-06

### Changed
- **The rest of the prototype residue is out of the inference wrappers.** The
  same shape found in the classifier last release was in three more files:
  `RFDETRConfig` and `RFDETRSegConfig` (the latter defaulting its class map to a
  customer's vehicle/windshield classes, both pointing `model_path` at a local
  file that never existed here), and a dead `Detection`, `Metrics` and
  `SemanticSegmentationModel` in the YOLOX wrapper - the last shadowing the real
  semantic-segmentation class in a different module. With them went
  `process_detections`, `process_instance_segmentations` and
  `InstanceSegmentation`, and the module docstrings that told you to
  `from data_objects import ...`, a module that only exists in prototype
  workspaces. Nothing referenced any of it. No behaviour change.
- A new gate keeps it out: every public symbol in a wrapper must be exported,
  referenced in the SDK, or used by another wrapper, and no wrapper may hard-code
  a local model path or import from the prototype module. References are resolved
  through the AST rather than by text search, because `Detection` and `Metrics`
  both look used when you grep - those words appear in ordinary prose, which is
  how they survived an earlier cleanup.

## [1.69.66] - 2026-08-06

### Changed
- **The classification wrapper is construction and preprocessing only.** It
  carried a `PytorchClassifierConfig` whose defaults were one developer's local
  model path and a nine-class candy dataset, plus a `from_config`, a
  `Classification` result model, `predict`, `predict_batch` and `postprocess` -
  none of which anything called. Both real callers drive the ONNX session
  directly so they can batch across images and apply their own top-k, threshold
  and class-filter policy, which means that dead code was a second decode path
  waiting to diverge from the one actually in use. Removed; the class went from
  253 lines to 107. `Classification` is no longer exported from the private
  `_wrappers` package. No behaviour change - nothing referenced any of it.
- The classifier's execution-provider default is a tuple rather than a shared
  mutable list, and now includes CUDA. The config object it used to live on
  omitted CUDA, so anything constructed from it would silently have run on CPU.

### Fixed
- README examples now match the documented flow exactly, and are bound by a test
  that resolves every call against the real client.

## [1.69.65] - 2026-08-05

### Fixed
- **The bundled Claude skill ships its four wrapper scripts again.** The published
  1.69.64 wheel and sdist contained `SKILL.md` and the reference pages but an empty
  `scripts/` directory, so `pictograph agents install-skill` installed a skill whose
  own instructions pointed at `scripts/train.py`, `scripts/export.py`,
  `scripts/upload_and_annotate.py` and `scripts/import_connector.py` - none of which
  were there. Reinstall on this version to repair an existing install.
- **`from pictograph import AsyncClient` is typed again.** The lazy-import shim that
  keeps `import pictograph` fast had no type-checker counterpart, so every lazily
  exported name resolved to `object`: under mypy, `AsyncClient()` failed with
  "object not callable" and its attributes were untyped. Affected the documented
  async entry point in a package that ships `py.typed`. Runtime behaviour, including
  the laziness, is unchanged.
- `deployments.create(...)` example now reads the bearer token from `auth_token`.
  There is no `token` attribute; the example crashed on the line that prints a token
  the API only ever returns once.

### Security
- **`datasets.download()` cannot be steered outside `output_dir`.** The per-image
  filename in the server's listing was joined into the local path unmodified, so an
  absolute value discarded `output_dir` entirely and `../` escaped it. Both the sync
  and async paths now reduce it to a single component. Ordinary filenames, including
  ones with spaces or parentheses, are byte-identical to before.
- **`pictograph agents install-skill` validates `--skill`.** The value was joined to
  `~/.claude/skills` and the result passed to a recursive delete, so `--skill ..`
  removed the user's entire `~/.claude` directory. Only a plain name is accepted.
- The local weights cache reduces the server-supplied model id and version to safe
  path components, matching the guard the PyTorch loader already applied.

### Changed
- **Live tests need `PICTOGRAPH_TEST_KEY` and are deselected by default.** They were
  collected by a bare `pytest` and unlocked by `PICTOGRAPH_API_KEY` - the variable
  every user exports for ordinary use - so running the suite in a clone could spend
  real credits against production. They now require a dedicated test-organization key
  and an explicit `-m live`.
- Removed the `cache` and `telemetry` extras. Nothing in the package imported
  `aiosqlite` or `opentelemetry`, so `pip install "pictograph[all]"` was pulling three
  packages that did nothing. `[all]` is now `agents,cli,inference`.

## [1.69.64] - 2026-08-05

### Fixed
- **`pictograph directories list` / `tree` / `create` name their first argument
  `DATASET`, and its help says "Dataset name."** All three previously advertised
  a dataset UUID, which was simply wrong - the commands have always taken a
  name, and their sibling commands (`stats`, `delete`, `rename`) already said so.
  Positional, so how you invoke them is unchanged; only `--help` was wrong.

## [1.69.63] - 2026-08-05

### Added
- **`images.download_bundle(dataset, image, path)`** - fetch one image's data
  bundle as a single zip: the original bytes, its depth map when one exists, its
  annotations as Pictograph JSON, and a `manifest.json` naming exactly what is
  and is not inside. It is byte for byte the archive the annotation editor's
  "Image data" button hands over. A missing depth map is not an error - the zip
  still arrives and the manifest records the omission and why. Writes atomically
  like `download()`, so a failed transfer leaves no partial zip and retrying is
  safe. CLI: `pictograph images download-bundle`; async twin included.

## [1.69.62] - 2026-08-05

### Changed
- **Response models expose `dataset_id` (and a Task's dataset name as
  `dataset`), not `project_id`/`project`.** The developer-facing primitive is a
  *dataset*; `project` was an internal name that had leaked into the surface.
  Renamed on `Task`, `Export`, `ModelEvaluation`, `TaggedImage`, `Directory` and
  `DatasetImportProgress`. **Zero-break on the wire:** each field accepts either
  key, so this build parses today's API unchanged, and `model_dump()` emits the
  canonical `dataset_id`. Code still reading `.project_id` now fails loudly
  instead of silently diverging. Request-side query params are unchanged.

## [1.69.61] - 2026-08-05

### Changed
- **`project` is gone from user-facing text across the developer surface.**
  Docstrings, CLI `--help`, Pydantic field descriptions, the agent tool-arg
  schemas and the bundled Claude skill all say *dataset* now. Prose only; no
  field, wire or behaviour change.

## [1.69.60] - 2026-08-05

### Changed
- **Internal codenames removed from two public model docstrings.**
  `ModelVersionsPayload` and `WorkflowRunCreated` carried internal tracker
  references in text that surfaces under `help()` and in the online API
  reference. Meaning unchanged; no API, field or behaviour change.

## [1.69.59] - 2026-08-05

### Added
- **`client.tasks`** - read your organization's annotation tasks. `list()` and
  `iter()` page them newest first; `contributions(task_id)` returns the
  per-annotator breakdown (active time, images worked, images completed,
  annotations added) alongside the task's totals. CLI: `pictograph tasks list`
  and `pictograph tasks contributions`; async twin included.

## [1.69.58] - 2026-08-04

### Changed
- **A cold-storage restore is charged on success, not up front.**
  `datasets.restore()` used to bill the restore fee the moment the transition
  was accepted, so a restore that failed part-way or was abandoned still cost
  you. The fee now settles only after every object is warm; a failed or
  cancelled restore costs nothing. `DatasetStorageTransition.charged_micro_usd`
  is accordingly now `quoted_micro_usd` - the amount that *will* be charged on
  success. Your balance is still checked before the restore starts, so an
  underfunded restore is refused rather than left half-done, and the charge is
  still idempotent per frozen generation.

## [1.69.57] - 2026-08-03

### Added
- **Custom auth headers on a webhook endpoint.** `webhooks.create()` and
  `.update()` take `auth_headers={"Authorization": "Bearer …"}` - headers sent
  on every delivery, so your endpoint can sit behind your own gateway. They
  complement the delivery signature rather than replacing it: the header gates
  who can *reach* the endpoint, the signature proves who *sent* the payload.
  Values are stored encrypted and are never returned by `list()` / `get()` -
  only their names, as `auth_header_names`. Pictograph's own headers are layered
  on top at send time, so a custom header can never clobber the signature.
  CLI: `--auth-header 'Name: Value'`, repeatable.

## [1.69.56] - 2026-08-03

### Changed
- **The five synchronous-only resource methods now say so in their docstrings.**
  `datasets.as_pytorch`, `models.load`, `images.augment`, `images.tile` and
  `auto_annotate.dataset` exist on `Client` but not on `AsyncClient`, so an
  async caller used to meet the asymmetry as a surprise `AttributeError`. Four
  are CPU- or GPU-bound (a torch `Dataset`, a local weight load, sequential
  deterministic Pillow work) where `asyncio` would add nothing. No behaviour
  change.

## [1.69.54] - 2026-08-02

### Security
- **The API key is pinned to the configured API host and can never be sent to a
  server-supplied one.** The authenticated client attaches `X-API-Key` as a
  default header, so every request it makes carries your credentials - including
  requests to absolute URLs that came *from* the API, such as the
  `annotation_url` in a dataset `download()` listing. A malicious or compromised
  API could have pointed one at another host and had the key delivered there.
  The transport now reduces any absolute URL to its path and query and
  re-resolves it against `base_url`, so a server-supplied scheme or host is
  ignored; a foreign host is logged at WARNING. Enforced once in the transport,
  not per call site. Normal operation is unchanged. Signed-URL image and model
  transfers were already safe - they use separate unauthenticated clients.

## [1.69.52] - 2026-08-02

### Changed
- **No emoji in the shipped source, enforced by a test rather than a one-time
  sweep.** The published package is read by anyone, so its source is now checked
  on every `pytest` run. Typography stays allowed (the ASCII arrow, middle dot,
  `->`, `!=`). Two user-visible consequences: the CLI renders boolean cells as
  `yes`/`no` instead of dingbats, and a skill-reference heading dropped a warning
  emoji. Internal references were also removed from the vendored YOLOX `NOTICE`;
  its Apache-2.0 provenance and re-diffable-mirror statement are unchanged.

## [1.69.51] - 2026-08-02

### Added
- **Runnable `examples/`.** Seven self-contained scripts - quickstart, every
  annotation geometry type, directory upload, search, predict, train + deploy
  (GPU work gated behind an env flag), and an async twin. Each generates its own
  demo images, so it runs with only `PICTOGRAPH_API_KEY` set, and each is
  idempotent - re-running reuses the dataset it made. A gate parses every example
  and binds each `client.<resource>.<method>` call and each
  `from pictograph import …` name against a real client, so a rename breaks the
  build here rather than in your first script.

## [1.69.43] - 2026-08-01

### Changed
- **`folders` is now `directories`, everywhere.** The resource, its async twin,
  the models, the CLI command group and every argument. `client.folders` is
  gone; `client.directories` replaces it. The server renamed at the same time,
  so 1.69.42 and earlier call an endpoint that no longer exists.
- **Models are addressed by `name=`.** `get_model(name_or_id=…)`,
  `models.predict(model=…)` and `models.load(model=…)` all take `name=` now,
  matching the seven `models.*` methods that already did. `name_or_id` was the
  worst of the three: it advertised that an id would work, which is exactly what
  the name-addressed API removes.

### Fixed
- **A checkpoint can no longer execute code when it is loaded.** `torch.load`
  fell back to `weights_only=False` whenever the safe unpickler refused, logging
  it at `debug` (off by default). That runs whatever the file's author embedded,
  and models can be FORKED between organizations, so a `.pth` is not always
  yours. The inert types our own checkpoints carry are allowlisted so the safe
  path succeeds, and anything beyond it raises `UnsafeCheckpointError` instead of
  executing.
- **Package metadata pointed at a GitHub organization that does not exist**
  (`pictograph-labs`), so Repository, Changelog and Issues were dead links on
  every published version. Corrected to `pictograph-io`.
- **The directories resource called routes that no longer exist** - the
  id-addressed list and tree paths, retired when the API moved to names.
- **Cache paths built from server-supplied values are sanitised.** A model id or
  filename from the API was interpolated straight into a filename, letting a
  malicious or compromised server steer a write outside the cache directory.
- **Source-provider credentials are no longer required on `argv`.** The CLI's
  `connectors --key` and the bundled skill's `import_connector.py` now prefer
  `PICTOGRAPH_SOURCE_KEY`; argv persists in shell history and is readable by any
  local user via `ps`.

### Removed
- **Customer cloud-storage (`client.storage`).** Untested and never exercised by
  a customer, and it held the highest-consequence secret in the product: a live
  credential to somebody else's cloud account.
- 3,668 lines of dead code from the vendored inference wrappers; `yolox_wrapper`
  alone was 76% unreferenced.

## [1.69.16] - 2026-07-31

### Fixed
- **`build_result`'s `source` no longer calls every model a "Classifier".** The
  one local call site hard-coded `Classifier {name}` for all five tasks, which
  was invisible while the only message that read it was the classifier's own
  refusal. 1.69.15 added a second reader and it started telling detector users
  their detector was a classifier.

## [1.69.15] - 2026-07-31

Three local-inference defects, all found by EXECUTING the Use Model panel's real
emitted snippets against the live API rather than asserting on the emitted
string. None was reachable from a payload fixture, and the first was shipped and
user-visible.

### Fixed
- **A native-container YOLOX raised on Apple silicon under the default
  `device="auto"`.** `Tensor.type()` manufactures the legacy string
  `'torch.mps.FloatTensor'` on MPS and `Tensor.type(…)` then refuses to parse it
  - legacy tensor types exist only for CPU and CUDA - so `decode_outputs` died
  with `ValueError: invalid type: 'torch.mps.FloatTensor'` on the last statement
  of an otherwise-complete forward pass. Every `format="pytorch"` /
  `format="safetensors"` YOLOX snippet a Mac user copied failed on paste; the
  same weights ran on `device="cpu"`. The six legacy-type-string casts in the
  vendored YOLOX tree now carry a dtype and an explicit device, which is the form
  upstream's own sibling call already uses. Numerically identical on CPU and CUDA
  (upstream weights strict-load into this tree and the forward pass is
  `torch.equal`), and it newly permits a device the model could not run on at
  all. Recorded in `_yolox/NOTICE` under Apache-2.0 § 4b.
- **Two models loaded in one session collided in the weights cache.** The
  rebuilt RF-DETR container was named `{weights.stem}.rfdetr.pth`, and every
  Pictograph model publishes its native weights as `model.safetensors` - so
  offline, every model in an organization resolved to one `model.rfdetr.pth`.
  The second model loaded found it already present and rebuilt itself from the
  FIRST model's architecture, class list and resolution. The container is now
  keyed on the model: the source file's `(path, size, mtime_ns)` plus the
  variant, class list and resolution that shape the payload.
- **A degenerate prediction no longer takes down `.predict()`.** A zero-extent
  box in a model's low-confidence tail raised
  `ValidationError: bounding_box.h Input should be greater than 0` and the caller
  got nothing - not the ~85 well-formed predictions beside it. `build_result` now
  drops predictions with no spatial extent (a zero or negative box or oriented
  box, a polygon ring under three points). Deliberately narrow: a prediction
  malformed in any other way still raises, because that is a producer bug rather
  than a weak detection.

## [1.69.14] - 2026-07-31

### Changed
- **`pictograph.pipelines` is dissolved. Every orchestrator moved onto the
  resource that owns its noun.** A module of wrappers around other calls is not a
  primitive: `upload_dataset_from_folder(client, …)` did nothing but call
  `client.datasets` and `client.images`, so it now IS an images method. The
  mapping, in full (shown with each method's CURRENT name):

  | Was | Is |
  |---|---|
  | `pipelines.upload_dataset_from_folder(client, ds, folder)` | `client.images.upload_from_directory(ds, folder)` |
  | `pipelines.augment_dataset(client, src, ops=[...])` | `client.images.augment(src, [...])` |
  | `pipelines.tile_dataset(client, src, rows=2)` | `client.images.tile(src, rows=2)` |
  | `pipelines.auto_annotate_dataset(client, ds, classes=[...])` | `client.auto_annotate.dataset(ds, [...])` |
  | `pipelines.import_coco_annotations(client, ds, coco)` | `client.annotations.import_coco(ds, coco)` |
  | `pipelines.import_pascal_voc_annotations(client, ds, xml)` | `client.annotations.import_pascal_voc(ds, xml)` |
  | `pipelines.import_yolo_annotations(client, ds, labels, names)` | `client.annotations.import_yolo(ds, labels, names)` |

  Behaviour is identical - this is a relocation, not a redesign. The `client`
  first argument is gone (it is `self`), and `ops` / `classes` are now positional
  on `images.augment` and `auto_annotate.dataset`, matching how every other
  resource method takes its subject.

  `pipelines.train_pipeline` moved too, but the method it moved to
  (`training.from_dataset`) has since been removed: a training run is started
  from a completed export, so use
  `client.training.create(dataset, export, pipeline_type=…, name=…)`.

- **`pictograph.aio.pipelines` moved the same way**: `AsyncImages
  .upload_from_directory` and `AsyncAnnotations.import_coco` /
  `.import_pascal_voc` / `.import_yolo`. The poll-bound and Pillow-bound flows
  stay sync-only, as before - concurrency would not shorten them.

- **Report and failure types travelled with their methods**, and are now
  top-level exports so they have a stable home: `UploadReport` / `UploadFailure`
  / `AugmentReport` / `AugmentFailure` / `TileReport` / `TileFailure` (in
  `pictograph.resources.images`), `AnnotateReport` / `AnnotationFailure` /
  `AnnotateMode` (`…auto_annotate`), `AnnotationImportReport` /
  `AnnotationImportFailure` (`…annotations`). `from pictograph import
  UploadReport` now works.

### Removed
- **`pictograph.workflows` is gone.** It existed only as the deprecated 1.7.0
  alias of `pipelines`; with `pipelines` gone it had nothing to alias.
  **"Workflow" now means exactly one thing in this SDK: `client.workflows`, the
  node-graph DAG resource.**

### Notes
- Agent tool NAMES are unchanged (37 tools, same set). They are a flat
  agent-facing vocabulary, not a Python call path, and renaming them would
  invalidate every agent prompt for no gain. Only the handlers were re-pointed.
- The bundled skill's `references/pipelines.md` is now
  `references/bulk-operations.md`.

## [1.69.13] - 2026-07-31

### Changed
- **Three overlapping hardware arguments collapsed into ONE `device=`, present
  and identical on BOTH loaders.** `get_model` used to take `device` +
  `accelerate` + `providers`; `load_model` took two of the three and **not**
  `device`, so a local `.pth` could not be pinned to a GPU at all. They are now
  twins:

  ```python
  get_model(name_or_id, *, task, format, precision, target, api_key, client,
            confidence, device="auto", cache_dir)
  load_model(weights, config, *, task, format, confidence, device="auto", cache_dir)
  ```

  `device=` names the **hardware** - `"auto"` (default), `"cpu"`, `"cuda"` /
  `"cuda:1"`, `"mps"` - and `format=` names the **weights**. The execution
  provider is derived from the pair and is never named by the caller: `mps`
  reaches torch's MPS backend for a `.pth` and CoreML for an `.onnx`, `cuda`
  reaches TensorRT for an `.engine` and CUDA for an `.onnx`.
  `DEVICES_BY_RUNTIME` in `pictograph.inference.runtime` is that mapping as one
  readable table, and a pair that does not exist (a `.engine` on the CPU) raises
  naming what the format CAN run on, before any download or runtime import.

- **A named device is honoured or RAISES, naming what is available.** Never a
  silent fall back to CPU, which is the difference between "cuda was ignored" and
  "you have no CUDA". Three gates enforce it: the format/device pair must exist,
  the runtime must actually have the hardware, and the built ONNX session must
  have KEPT the provider it registered. `device="auto"` is the sole exception and
  always was - it never promised particular hardware, so it degrades down the
  measured ladder and warns.

- `model.device` continues to report what **actually ran**, measured not
  requested, and may be more specific than the request: `device="mps"` on an
  `.onnx` reports `"coreml"`.

### Added
- **`load_model` now loads all five formats**, including the two native
  containers. It previously refused `pytorch` and `safetensors` on the grounds
  that rebuilding a checkpoint needs the model record - it does not, it needs the
  task, architecture and training config, and a pipeline writes all three into
  the `config.json` that ships beside the weights. The offline rebuild shares
  every line with the online one, so a `.pth` cannot behave differently depending
  on which loader it came through.
- **`device="cuda:N"` is honoured everywhere**, not just by torch. ONNX Runtime
  gets `device_id`; the TensorRT session deserializes the plan, creates its
  context, allocates its stream and every buffer inside one `torch.cuda.device(N)`
  scope rather than trusting the ambient current device. Without this a multi-GPU
  box silently ran everything on GPU 0.

### Fixed
- A checkpoint nested under `model_state_dict` (or `state_dict`) is now unwrapped
  like one nested under `model`. The classification pipeline writes the published
  `checkpoint_best_*.pth` bare and its resumable checkpoint nested, and the
  filename does not distinguish them - so handing `load_model` the wrong one
  failed the strict load with a wall of "Missing key(s)" naming every layer in
  the backbone, which says nothing about the container.

### Removed
- **`accelerate=` is gone**, and no behaviour went with it. `"off"` is now
  `device="cpu"` (same CPU-only pin, same instant load), and `"max"`'s entire
  measured effect - paying CoreML's slow session build for a slow-to-build
  architecture, 31.7 s cold for RF-DETR - is what naming `device="mps"` does.
  `device="auto"` still skips that build, because a 31 s pause nobody asked for
  reads as a hang. Steady-state throughput is unchanged in every configuration.
- **`providers=` is gone from both public loaders.** Everything it was needed for
  is now expressible as a device, including per-GPU selection. It survives as a
  private argument used by `benchmarks/inference_bench.py` to pin one exact
  provider configuration per row, which is how the measured tables in
  `runtime.py` are produced. `model.providers` is untouched: it reports what ran.
- `Accelerate` and `ProviderSpec` are no longer exported. `Device` and `DEVICES`
  are, from both `pictograph` and `pictograph.inference`.

## [1.69.11] - 2026-07-31

### Removed
- **`full_pipeline` is gone - entirely, not deprecated.** The one call that
  chained upload, auto-annotate and train has been deleted, along with
  `PipelineReport`, its agent-registry tool and its bundled-skill wrapper. The
  agent registry goes **38 -> 37 tools**.

  It was the wrong shape: it fed unreviewed auto-annotations straight into a
  training run with no config attached, so a caller could neither see nor correct
  any stage. **The primitives stay** - upload, auto-annotate and train are called
  explicitly, in order, with each report inspected before the next step. Do not
  re-add a function (or an agent tool) that composes them for you.

- **Active-learning uncertainty ranking is gone - entirely.** Removed
  `rank_dataset_by_uncertainty` and its async twin, the `ActiveLearningReport` /
  `UncertaintyFailure` types, the `pictograph.metrics` uncertainty scorer
  (`rank_by_uncertainty`, `UncertaintyScore`, `score_image`, `image_uncertainty`,
  `UncertaintyMethod`), and the `pictograph metrics rank` CLI subcommand. It was
  never an agent tool, so the registry is unaffected by this half.

  **`evaluate_detections` is a separate feature and stays**, as does
  `pictograph metrics evaluate` (offline P/R/F1/mAP, useful in CI). Unrelated:
  the active-learning *filter* on the images and datasets API
  (`min_confidence_lt`, `model_confidence`) is an API capability and is untouched.

### Changed
- `pictograph.workflows` remains a deprecated alias of `pictograph.pipelines`; it
  simply no longer re-exports the removed names.

## [1.69.10] - 2026-07-31

### Changed
- **`pip install "pictograph[inference]"` is now the WHOLE install for every
  weights format it covers.** `format="onnx"`, `"pytorch"` and `"safetensors"`
  all run, for all six model families, with no second `pip` command - the extra
  gained `torch`, `torchvision`, `safetensors` and a pinned
  `segmentation-models-pytorch==0.5.0` alongside the ONNX stack.

  It replaces a real defect, not a rough edge: the app's "Install Pictograph"
  block printed our install line and then, beneath it,
  `pip install torch segmentation-models-pytorch` - or, for a YOLOX model, a
  `pip install git+…/YOLOX.git --no-deps` plus five transitive packages. Those
  are our own undeclared dependencies, handed to the reader as homework. The rule
  now, enforced by a test: anything a published model needs in order to load is
  **declared by an extra or vendored into the wheel**, and the only install
  command this SDK prints - in a docstring, an `ImportError`, the docs or the app
  - names `pictograph`.

- **`segmentation-models-pytorch` is PINNED, not floored**, to the same `0.5.0`
  the training image pins. It DEFINES AN ARCHITECTURE: a `.pth` is a map from
  layer NAME to tensor, strict-loaded into `smp.Segformer(…)` / `smp.Unet(…)`
  rebuilt from that code. A floor would let pip install a release that renames or
  re-nests one submodule, and the load then fails - or succeeds against a
  silently different block. Bump only in lockstep with the training image.

- `[executorch]` and `[tensorrt]` stay separate extras, and their hints now read
  `pictograph[inference,executorch]` / `pictograph[inference,tensorrt]`. Neither
  can be folded in: ExecuTorch pins one exact `torch` minor (`>=2.12,<2.13`),
  which would impose that torch on every ONNX-only user, and `tensorrt` on PyPI
  is a CUDA-only meta package with no macOS or CPU distribution at all - folding
  it in would make `pip install "pictograph[inference]"` fail outright on any
  machine without a CUDA stack.

- The `[torch]` extra is unchanged and stays, for `Datasets.as_pytorch()` - a
  training-loop user should not have to install an ONNX runtime, OpenCV and
  scikit-image to feed a DataLoader. `[inference]` is a strict superset of it.

### Added
- **The YOLOX architecture is vendored** into `pictograph.inference._yolox`
  (Apache-2.0, `LICENSE` + `NOTICE` shipped in the wheel), from commit
  `6ddff4824372906469a7fae2dc3206c7aa4bbaee` - the one the training service pins,
  i.e. the architecture our published weights encode. Same treatment RF-DETR got
  in 1.69.8, and for a harder reason: `yolox` could not have been declared as a
  dependency even if we wanted to. Measured, in a clean venv:

  * PyPI's only release is **0.3.0 (2022-04-22), sdist only**, and its `setup.py`
    compiles a C++ extension behind
    `assert TORCH_AVAILABLE, "torch is required for pre-compiling ops"`. pip
    generates a dependency's metadata *before* it installs torch, so
    `pip install yolox` aborts with exactly that AssertionError.
  * 0.3.0 is a **different architecture** from the pinned commit - they differ
    inside `yolo_head.py`, including `decode_outputs`.
  * Its `install_requires` would add `onnx-simplifier==0.4.10`, `pycocotools`,
    `tensorboard`, `thop`, `ninja` and - worst - `opencv_python`, a SECOND
    provider of the top-level `cv2` package beside our `opencv-python-headless`.
  * A `git+https://…@<sha>` direct reference is rejected by PyPI at upload
    (PEP 440), so a published wheel cannot carry one.

  1,251 of the upstream package's 7,691 Python lines are vendored (16.3%) plus a
  127-line `_upstream_utils.py` gathering the four `yolox.utils` helpers
  `yolo_head.py` imports; `loguru` is replaced by the stdlib logger so it is not
  a runtime dependency for two unreachable log calls. Verified against the real
  upstream source: identical `state_dict()` keys and shapes for all six sizes,
  upstream weights strict-load into the vendored module, and outputs are exactly
  equal (`max|Δ| = 0.0`). See `tests/unit/test_yolox_vendored.py`.

## [1.69.8] - 2026-07-31

### Removed
- **`rfdetr` is no longer needed to run RF-DETR weights - the architecture is
  vendored.** Loading a `format="pytorch"` / `"safetensors"` RF-DETR model used
  to require `pip install rfdetr`, which also pulls **`transformers>=5.1,<6`**
  and **`supervision`** into the environment - a hard, narrow version range on
  one of the most conflict-prone packages in the ecosystem, imposed on a user who
  only wanted to run weights we had already given them. All three are gone;
  `pictograph` alone now rebuilds and runs the model.

  The dependency existed to do exactly one thing: reconstruct the `nn.Module` so
  a state dict can load into it. That subset of RF-DETR **1.8.3** - backbone,
  transformer, heads, weight loader, postprocessor - now lives in
  `pictograph.inference._rfdetr`, under Apache-2.0 with attribution in its
  `NOTICE`. Training, export, LoRA and the platform integrations are not
  vendored; a checkpoint reload never reaches them. The `transformers` base
  classes the DINOv2 backbone inherited from are reimplemented in `_compat.py`.

  **1.8.3 is deliberate and pinned**: it is the version the training image
  installs, so the shipped weights and the architecture that rebuilds them come
  from the same release. A test fails if the two ever drift.

  Verified against real trained RF-DETR detection, segmentation and keypoint
  models rebuilt from their published artifacts: the vendored architecture
  reproduces stock `rfdetr` 1.8.3 **to float noise** (identical detection counts
  and classes, ≤0.004 px geometry, 0.000 confidence, byte-identical masks), and
  its delta against each model's ONNX twin is unchanged from what the `rfdetr`
  package itself produced.

### Fixed
- `pip install "pictograph[torch]"` did not actually install everything a native
  PyTorch model needs: **`torchvision`** was a hard requirement of the
  classification path but went undeclared. It is now part of the extra.

## [1.69.7] - 2026-07-31

### Changed
- **The model-loading API is unified on ONE argument: `format=`.** `get_model`
  and `load_model` now both take the same `format`, typed as a `Literal` so a
  wrong value is a type error rather than a runtime surprise. It names the
  **weights file**, and the runtime that executes it is derived from that instead
  of being asked for separately:

  | `format=` | file | runtime |
  |---|---|---|
  | `pytorch` | `.pth` | `pytorch` |
  | `safetensors` | `.safetensors` | `pytorch` |
  | `pytorch_engine` | `.pte` | `executorch` |
  | `onnx` (default) | `.onnx` | `onnxruntime` |
  | `tensorrt_engine` | `.engine` | `tensorrt` |

  Two selectors are two sources of truth that can disagree; one cannot. A
  `.engine` is executed by TensorRT and by nothing else, so `runtime=` was always
  a restatement of the artifact choice. `Runtime` remains the vocabulary of what
  RAN (`model.backend`), which is a report, not a request.

  `load_model` keeps dispatching on the weights SUFFIX; `format=` is now the
  explicit override for a renamed file, replacing `runtime=` in that role.

- **`get_model(format=…)` distinguishes the two native containers**, which
  `load_pytorch` conflated behind a preference. `format="safetensors"` fetches
  the parity-gated artifact (published only after a publish-blocking comparison
  against that version's ONNX - the one to reach for, and the only native form
  the keypoint family publishes); `format="pytorch"` fetches the raw training
  checkpoint. **Neither is ever substituted for the other**: a model that does not
  publish the requested container is refused with a `ConflictError` naming the
  formats it DOES publish, read off its own files manifest.

- `client.models.load(…)` gained the same `format=` (plus `precision`, `target`
  and `device`), so the client-bound loader is a true twin of `get_model` rather
  than an ONNX-only subset. Both now run through one shared implementation.

- `pictograph models download --format` accepts all five of the download route's
  formats (`onnx`, `pytorch`, `safetensors`, `pte`, `engine`). It previously
  refused `safetensors`/`pte`/`engine` client-side on models that publish them.

### Removed
- **`load_pytorch` - top-level and `client.models.load_pytorch`.** Replaced by
  `get_model(name, format="pytorch")` / `format="safetensors"` and the
  client-bound `client.models.load(name, format=…)`. A breaking change, shipped
  in place: the SDK is early and has no external consumers.
- **`runtime=` on `get_model` and `load_model`.** Superseded by `format=`; pass
  the format and the runtime follows.

### Notes
- `Models.download(format=…)` is unchanged and still speaks the DOWNLOAD ROUTE's
  vocabulary (`pte` / `engine`), because it is a raw byte fetch that mirrors
  `GET /models/{id}/download?format=` one-for-one. The correspondence between the
  two vocabularies is documented on the method and translated in exactly one
  place (`inference.runtime.wire_format`).
- The wheel's own docs (README + the bundled `pictograph-cv` skill) are now
  hard-gated against the loader signature and the `format=` vocabulary.

## [1.69.6] - 2026-07-31

### Changed
- **Internal infrastructure names removed from user-facing documentation.**
  Docstrings, Pydantic `Field(description=…)` (which becomes the JSON Schema
  agent tool-callers read), tool descriptions, CLI `--help` text and two
  exception messages named vendors and platforms a caller cannot act on. They now
  describe the observable behaviour instead ("a signed storage URL", "object
  storage", "the training service").

  Behaviour a caller must reason about was **kept and, in places, sharpened**:
  - `Exports.download` / `Models.download` / `Datasets.download` still state that
    the transfer is a **second request to a different host** carrying **no SDK
    credentials** (the authorization is the signature in the URL) - the fact that
    matters when a download fails while API calls succeed.
  - `Images.upload` still states that bytes go **straight to object storage,
    never relayed through the Pictograph API**, which is why the 10 MB
    request-body limit does not apply.
  - `Datasets.freeze` / `restore` still document the cold-storage trade-off
    (discounted quota, paused byte-heavy operations, 90-day minimum-duration
    charge on early restore) without naming the storage tier's product name.
  - Wire field names the API actually sends are unchanged - renaming them would
    break the contract and make the docs wrong.

  A build-failing guard keeps this true: it scans every docstring, `description=`
  and `help=` string in the package on each run.

### Fixed
- The `cancel_training` agent tool description claimed it "refunds remaining GPU
  minutes". Training is **charge-on-success**: a run cancelled before completion
  is never charged, so there is nothing to refund. The description now matches
  `Training.cancel`.

## [1.69.5] - 2026-07-31

### Changed
- **Bundled `pictograph-cv` Claude Skill rewritten against the shipped SDK.** The
  skill had drifted well behind the package it documents. Corrected, not merely
  reworded:
  - **Local inference was entirely missing.** `get_model` / `load_model` /
    `load_pytorch`, the five task-typed model and result classes, the four
    runtimes and their artifacts, and the suffix dispatch on `.onnx` / `.pte` /
    `.engine` now have their own reference - including that a TensorRT plan is
    bound to one GPU architecture and is not portable.
  - **`DeploymentClient.infer()` returns the five typed result classes**, not a
    dict. Nothing now suggests `result["predictions"]`.
  - **Compute credit is USD-denominated.** The old integer-"credits" cost table
    was fabricated; estimation now reads `total_micro_usd` / `remaining_micro_usd`,
    and `PaymentRequiredError` is documented with its real attributes
    (`credit_cost` / `credits_remaining` / `unit` / `upgrade_url`) rather than the
    non-existent `required` / `remaining`.
  - **Removed the "training needs at least 5 images" rule**, which does not exist.
  - Added the previously undocumented bulk helpers (tiling, augmentation,
    COCO/YOLO/Pascal-VOC annotation import), model-assisted batch labelling
    (`model_id=`), SAHI, `quote()`, model versions and precision, and the `obb`
    (`oriented_box`) geometry.
  - The five wrapper scripts now report a failure as JSON on stderr instead of a
    traceback, cover all twelve export formats, price the images they would
    actually annotate, and use the real terminal-status values.

### Added
- Skill tests resolve the documentation against the installed SDK: every wrapper
  is executed, every documented SDK call is bound against its real signature, and
  every `pictograph <group> <command>` is checked against the CLI registry.

## [1.69.1] - 2026-07-30

### Fixed
- **`load_pytorch` now prefers the GATED native artifact (safetensors) over the
  `.pth` checkpoint.** Safetensors is published only after a publish-blocking
  parity gate has compared it against that version's ONNX graph; the `.pth` has
  never been gated. Until this release `rfdetr_detection` glob-picked its `.pth`
  out of the training output directory (the best/EMA epoch) while exporting its
  ONNX from the live post-train model, so the two published artifacts of one
  model version encoded **different models** - and `load_pytorch(m)` returned
  materially different predictions than `get_model(m)`, breaking the documented
  interchangeability promise.

  Measured on real published pairs (three real dataset images each, detection
  rule, non-vacuous survivor counts):

  | model | `.pth` vs its own ONNX | safetensors vs the same ONNX |
  |---|---|---|
  | RF-DETR Nano | 5.4e-03 / **0.630** (3 / 13 survivors) | 3.3e-04 / 2.4e-04 - PASS |
  | RF-DETR Medium | **0.630 / 0.822 / 0.945** (24 / 37 / 25 survivors) | no safetensors published |
  | RF-DETR Large | **3.682 / 2.991 / 0.633** (2 / 1 / 15 survivors) | 6.6e-04 / 8.5e-04 - PASS |

  The training pipeline is fixed separately so new runs publish a `.pth` written
  from the export target itself, but every model trained before that fix still has
  the wrong `.pth` in storage - this preference repairs all of them with no change
  to a single stored artifact. A version that publishes no safetensors (its gate
  failed) still falls back to the `.pth`, and a `.pth` already in the local cache
  is still honoured, so upgrading forces no re-download.

## [1.69.0]

_Not published on its own; first released in 1.69.1._

### Added
- **Two new inference runtimes - ExecuTorch (`.pte`) and TensorRT (`.engine`)**,
  bringing local inference to **four**: `pytorch | executorch | onnxruntime |
  tensorrt`. All four return the SAME five task model classes and the SAME five
  result classes; there is no `ExecuTorchDetectionModel`.
- **`load_model` dispatches on the weights suffix** (`.onnx` / `.pte` /
  `.engine` / `.plan`), so the offline call stays
  `load_model(weights, config, task=…)` for every runtime and the artifact
  remains self-describing.
- **`get_model(runtime=…, precision=…, target=…)`** selects which artifact to
  fetch. `runtime="tensorrt"` defaults `target` to **this machine's** GPU
  architecture, since any other engine is a file that provably cannot load here.
- **`pictograph.Runtime`** and **`pictograph.RUNTIMES`** - the runtime type and
  the ordered vocabulary, both exported top-level for callers that render or
  validate it.
- New optional extras `[executorch]` and `[tensorrt]`. The `executorch` extra
  declares `torch>=2.9` because ExecuTorch's prebuilt runtime is compiled against
  a specific torch ABI, and a mismatch otherwise surfaces as a missing C++ symbol
  at `dlopen` time rather than as a resolver conflict.
- The files manifest (`ModelFileEntry`) gained five additive artifact fields -
  `runtime`, `precision`, `target_key`, `toolchain_version`, `stale`,
  `artifact_id`. Older API versions that omit them still parse.

### Changed
- **`InferenceResult.backend` now names the RUNTIME**: `"onnx"` ->
  `"onnxruntime"` and `"torch"` -> `"pytorch"`, joined by `"executorch"` and
  `"tensorrt"`. The value is the one vocabulary the API, the SDK and the model
  card all match on; three spellings of one concept is how three surfaces stop
  agreeing.
- `.providers` is documented per runtime - ORT providers, a `.pte`'s delegate
  backends, a plan's TensorRT version and GPU target, empty on `pytorch`.
- ExecuTorch and TensorRT read their input shape off the loaded ARTIFACT rather
  than the config, which is strictly more authoritative for an AOT-compiled
  program.
- README's local-inference section rewritten; it still documented the
  `LocalModel` / `PyTorchModel` classes that 1.68 replaced with the task-typed
  ones.

### Notes
- **A mismatched `.engine` is refused BEFORE deserialization**, with a message
  naming the built-for target and the detected device, matching the API's own
  wording verbatim.
- **TensorRT remains OUT of the automatic `accelerate` ladder** (the measured
  do-not-undo in `inference/runtime.py`). An ahead-of-time `.engine` removes the
  first-inference build cost that made ORT's `TensorrtExecutionProvider` a bad
  default; it does not make that provider a good automatic choice.
- Parity is by CONSTRUCTION: the three graph runtimes share one preprocessing /
  decode / postprocess implementation and substitute only the forward pass.
  Measured ONNX Runtime and ExecuTorch agreement across all five task families at
  native and non-native input sizes: max |Δconfidence| 3.6e-07, max |Δcoordinate|
  8.1e-05 px, identical class sets.

## [1.67.14] - 2026-07-26

### Added
- **`load_model(weights, config)`** - load a trained model from its local files
  (ONNX weights + the `config.json` a training pipeline writes) fully offline, no
  API call. The offline twin of `get_model()`; returns the same `LocalModel`.
- **`InferenceModel`** protocol - the common, swappable interface of `LocalModel`
  (ONNX) and `PyTorchModel` (native), so inference code can target either backend.
- Top-level exports: `PyTorchModel`, `load_model`, `InferenceModel`.
- README "Run your trained models" section covering every path (hosted, local
  ONNX, offline config.json, native PyTorch) and their equivalence.

### Changed
- **`LocalModel` is now thread-safe** - `predict()` / `predict_batch()` serialize
  internally (the ONNX wrappers keep per-call state such as the resize ratio),
  fixing a race when sharing one model across threads.
- **`LocalModel.predict_batch()` now batches** YOLOX detection into a single ONNX
  run (a real throughput win) instead of looping `predict()`.
- `LocalModel`, `PyTorchModel` and `DeploymentClient` gained `close()` plus
  context-manager support to release native sessions and connections promptly.
- `DeploymentClient` reuses one pooled, keep-alive HTTP client instead of opening
  a fresh connection per `infer()` call.

## [1.67.13] - 2026-07-26

### Changed
- Clarified `get_model()`'s authentication docstring: the API key comes from the
  `api_key=` argument or the `PICTOGRAPH_API_KEY` environment variable. The
  `pictograph login` config file is read by the CLI only, not by `Client`.
- Inference input-shape introspection now logs through the `pictograph.inference`
  logger instead of printing to stdout.

### Added
- `NearDuplicatesResult` is now exported at the top level
  (`from pictograph import NearDuplicatesResult`) so `datasets.near_duplicates()`
  return values can be annotated directly.
- `CHANGELOG.md`, `CONTRIBUTING.md` and `SECURITY.md`.

## [1.67.12] - 2026-07-26

- Baseline for this changelog. For releases prior to this version, see the
  commit history and the [PyPI release history](https://pypi.org/project/pictograph/#history).
