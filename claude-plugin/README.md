# Pictograph for Claude Code

Eyes for Claude. It watches a camera, a video or an RTSP stream on your own device, tells you what
happens, looks at any moment of it, and makes the models it needs.

The plugin connects [Pictograph](https://pictograph.io)'s MCP server, `pictograph mcp`, and teaches
Claude Code the Pictograph CLI and Python SDK: upload and label image datasets, draft labels with
SAM3, train RF-DETR, YOLOX and Segformer models, deploy them as GPU endpoints, stream live RTSP or
WebRTC video to them, and run trained models as tools.

## Install

```text
/plugin install pictograph --marketplace pictograph-io/pictograph-sdk
```

On Claude Code older than 2.1.275, run `/plugin marketplace add pictograph-io/pictograph-sdk`, then
`/plugin install pictograph@pictograph`.

The MCP server and the CLI come with the Python package, so install it too:

```bash
pip install "pictograph[mcp]"
```

Then ask: "Watch my camera and tell me when someone comes in."

When you enable the plugin, Claude Code asks for your Pictograph API key (app.pictograph.io,
Settings, API Keys) and keeps it in your system's credential store. A session hook sets it as
`PICTOGRAPH_API_KEY` for the commands Claude runs. Leave it empty to use your own
`PICTOGRAPH_API_KEY` or `pictograph login` instead.

## Where your data goes

Live video stays on your device: the MCP server runs models on it there. Claude gets the lines that
say what happened and the pictures it looks at. Only the frames Claude saves (`capture`) and the files
it uploads go to Pictograph.

The skill works through the `pictograph` CLI and SDK, which talk only to Pictograph:

- **Pictograph's API** (`api.pictograph.io`): your annotations and your requests to train,
  export, deploy and run models, authenticated with your API key. The images and videos you upload
  go to a signed Google Cloud Storage URL the API issues for each file. Model weights you download
  come back from Pictograph.
- **Your deployments and workflow endpoints** (`workflows.pictograph.io`): the images and video
  frames you send them for inference.
- **An import from V7 or Roboflow**: the source account's API key you give is sent to Pictograph's
  API, which reads the datasets from that provider.

An image URL you give a command is fetched on your machine, except for a workflow
(`workflows run`, `invoke` and `validate`), which hands the link to Pictograph to download. A dataset
you make public is mirrored to Pictograph's Hugging Face organization by default (`pictograph datasets
update <dataset> --no-hf-mirror` turns that off). Webhook endpoints you register receive events from
Pictograph's servers, not from this plugin. The plugin and the CLI send no analytics or
telemetry. What you upload stays in your Pictograph workspace until you delete it; see the
[privacy policy](https://pictograph.io/privacy).

## What it allows

The skill pre-approves only `pictograph ...` commands and reading files. Anything else, including
its helper scripts and any file it writes, asks for your permission first. The MCP server's tools ask
as any tool does, and a step that costs money also asks you with its price.

Docs: [pictograph.io/docs/agents](https://pictograph.io/docs/agents). Support:
[GitHub issues](https://github.com/pictograph-io/pictograph-sdk/issues) or support@pictograph.io.
