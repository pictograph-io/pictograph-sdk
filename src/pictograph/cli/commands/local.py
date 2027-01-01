"""``pictograph local ...``: Pictograph local - a deployment or a workflow on this device, offline (ROADMAP Program
P). The platform is asked once, for the bundle; every run after it is local::

    pictograph local models add street-detector                      # a model, kept in ~/.pictograph/local/
    pictograph local deployments create street-detector             # a deployment of it, offline too
    pictograph local workflows create gate --graph gate.json        # and a workflow
    pictograph local deployments pull "Swift Falcon"                 # one of the platform's, as it is
    pictograph local deployments run "Swift Falcon" --source street.mp4            # the local UI, at the run
    pictograph local deployments run "Swift Falcon" --source rtsp://cam/live --headless --frames
    pictograph local deployments update "Swift Falcon" --confidence 0.6 --source camera   # a running run takes it
    pictograph local deployments logs "Swift Falcon" --live
    pictograph local deployments bench "Swift Falcon" --source street.mp4
    pictograph local cameras
    pictograph local doctor

A model is added once; every deployment and workflow made here runs it from then on, with no network. The structure is the
cloud CLI's (``pictograph deployments ...``), noun first; a local deployment or workflow is named
by its local name. A run's source is ``camera``, ``camera:N``, an ``rtsp://`` URL or a video file. ``--headless`` runs
with no UI: the engine's lines on stdout - each second's stats, and with ``--frames`` each frame's message - as
``pictograph deployments stream`` prints. Its saved settings (``update``; the local UI's Configuration) are read by
the engine as it starts and applied while it runs; a run's own flags win for that run. Every run writes its log under
``~/.pictograph/local/logs/``; ``logs`` reads it in the cloud log's own record shape.
"""

from __future__ import annotations

import contextlib
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast

import typer
from rich.markup import escape

from pictograph.cli import _live_log
from pictograph.cli._errors import CliError, ExitCode, command_group
from pictograph.cli._format import console, err_console, print_json, print_json_line, print_table

if TYPE_CHECKING:
    from collections.abc import Callable

    from pictograph.client import Client
    from pictograph.local import Bundle, LocalHome
    from pictograph.local._library import KeptModel
    from pictograph.local._service import Services
    from pictograph.local._versions import Switched
    from pictograph.models.local import LocalAccelerator, LocalPrecision

app = command_group(no_args_is_help=True)


@app.callback()
def _local() -> None:
    """Pictograph local runs on macOS with Apple silicon and on Linux with an NVIDIA GPU: on Windows every command says
    so before it starts anything (its engines, services and cameras are a Mac's or a Linux device's)."""
    if sys.platform == "win32":
        raise CliError(
            "Pictograph local runs on macOS with Apple silicon and on Linux with an NVIDIA GPU (CUDA), not on Windows. "
            "Every other command of this CLI works here (`pictograph --help`).",
            exit_code=ExitCode.UNAVAILABLE,
            code="unsupported_platform",
        )


models_app = command_group(no_args_is_help=True)
deployments_app = command_group(no_args_is_help=True)
workflows_app = command_group(no_args_is_help=True)
app.add_typer(
    models_app,
    name="models",
    help="The models on this device, ready for any deployment and any workflow here, offline: add, list, get, refresh, "
    "delete.",
)
app.add_typer(
    deployments_app,
    name="deployments",
    help="Local deployments: create, pull, list, get, update, secret, rollback, export, import, run, start, stop, "
    "logs, bench, delete.",
)
app.add_typer(
    workflows_app,
    name="workflows",
    help="Local workflows: create, pull, list, get, update, secret, rollback, export, import, run, start, stop, logs, "
    "bench, delete.",
)

SOURCE_HELP = "camera, camera:N, rtsp://... or a video file. Default: the bundle's own."
ACCELERATOR_HELP = (
    "silicon (Core ML: fp16 on the Neural Engine, fp32 on the GPU) or cuda (TensorRT on an NVIDIA GPU, in Docker). "
    "Default: this device's."
)
PRECISION_HELP = "fp16 or fp32. Default: the deployment's or the model's."
JSON_HELP = "Print JSON."
_ACCELERATORS = ("silicon", "cuda")
_PRECISIONS = ("fp16", "fp32")


def _home() -> LocalHome:
    from pictograph.local import LocalHome

    return LocalHome()


def _accelerator(value: str | None) -> LocalAccelerator:
    """The bundle's accelerator: the one named, else this device's own (a Mac with Apple silicon: silicon; an NVIDIA GPU
    with Docker: cuda). A device with neither names the one it pulls for (a bundle carried to another device)."""
    if value is None:
        from pictograph.local._doctor import device_accelerator

        found = device_accelerator()
        if found is not None:
            return found
        raise typer.BadParameter(
            "this device is neither a Mac with Apple silicon nor an NVIDIA GPU with Docker: name the target "
            "device's accelerator, silicon or cuda.",
            param_hint="--accelerator",
        )
    if value not in _ACCELERATORS:
        raise typer.BadParameter(f"silicon or cuda, not {value!r}.", param_hint="--accelerator")
    return cast("LocalAccelerator", value)


def _precision(value: str | None) -> LocalPrecision | None:
    if value is not None and value not in _PRECISIONS:
        raise typer.BadParameter(f"fp16 or fp32, not {value!r}.", param_hint="--precision")
    return cast("LocalPrecision | None", value)


def _source_option() -> Any:
    return typer.Option("--source", "-s", help=SOURCE_HELP)


def _camera_format_words(words: str | None) -> str | None:
    from pictograph.local._engine import camera_format

    if words is None:
        return None
    try:
        return camera_format(words)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--camera-format") from e


def _camera_format_option() -> Any:
    return typer.Option(
        "--camera-format",
        help="A camera source's format: WIDTHxHEIGHT@RATE, either part alone. Default: 1280x720@30.",
        callback=_camera_format_words,
    )


GPU_HELP = (
    "Linux + CUDA: the NVIDIA GPU to run on, by index (0, 1, ...) or UUID (`nvidia-smi -L` lists both). Default: every "
    "GPU given, PRT on the first."
)


def _gpu_option() -> Any:
    return typer.Option("--gpu", help=GPU_HELP)


# ------------------------------------------------------------------------------------------------------- pulling


def _say_switched(switched: Switched) -> None:
    """After a pull, an import or a rollback, for a person (stderr): the version it runs, the one kept to go back to,
    what was removed, and its service started again on it."""
    bundle = switched.bundle
    q = escape(_quoted(bundle.name))
    if switched.previous is not None and switched.previous != switched.version:
        # no command takes a model back: what was made with the model keeps the version it has until refreshed
        kept = (
            f"is at version {escape(switched.version)} now."
            if bundle.kind == "model"
            else f"runs version {escape(switched.version)}; version {escape(switched.previous)} is kept: "
            f"`pictograph local {bundle.kind}s rollback {q}` goes back."
        )
        err_console.print(f"{escape(bundle.name)} {kept}", soft_wrap=True, highlight=False)
    if switched.pruned:
        err_console.print(
            f"Removed version{'s' if len(switched.pruned) > 1 else ''} {escape(', '.join(switched.pruned))} "
            "(--keep N keeps more).",
            soft_wrap=True,
            highlight=False,
        )
    if switched.prune_deferred:
        err_console.print(
            "[dim]Older versions stay until the run going now ends (a run this pictograph did not start).[/dim]",
            soft_wrap=True,
        )
    if switched.service is not None:
        err_console.print(
            f"The service was started again on version {escape(switched.version)}.",
            soft_wrap=True,
            highlight=False,
        )


def _keep_option() -> Any:
    return typer.Option(
        "--keep",
        min=1,
        max=100,
        help="How many versions to keep on this device, the current one included (default: the last --keep, else "
        "2). A version a run may hold is never removed.",
    )


def _pull(
    kind: str,
    ref: str,
    *,
    name: str | None,
    model: bool,
    accelerator: str | None,
    precision: str | None,
    json_output: bool,
    api_key: str | None,
    keep: int | None = None,
) -> None:
    from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn

    from pictograph.cli._client import get_client
    from pictograph.local import pull

    home = _home()
    # offline, nothing is asked of the platform (and no key is looked for): said before anything else
    home.require_connected("Pulling")
    accel, prec = _accelerator(accelerator), _precision(precision)
    client = get_client(api_key)
    switched: list[Switched] = []

    def on_wait(delay: float, waited: float, message: str) -> None:
        err_console.print(
            f"[dim]{escape(message or 'The program is being built.')} Asking again in {delay:.0f} s "
            f"({waited:.0f} s so far).[/dim]",
            soft_wrap=True,
        )

    with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        DownloadColumn(),
        console=err_console,
        transient=True,
    ) as bar:
        tasks: dict[str, Any] = {}

        def progress(what: str, done: int, total: int) -> None:
            if what not in tasks:
                tasks[what] = bar.add_task(escape(f"{what}'s program"), total=total or None)
            bar.update(tasks[what], completed=done, total=total or None)

        bundle = pull(
            client,
            home,
            kind,
            ref,
            name=name,
            model=model,
            accelerator=accel,
            precision=prec,
            on_wait=on_wait,
            progress=progress,
            keep=keep,
            # the new version made ready where it stays, before the bundle switches to it
            prepare=lambda version: _prepare(version, home),
            on_switched=switched.append,
        )
    for done in switched:
        _say_switched(done)
    if json_output:
        print_json(_shown_detail(_with_versions(bundle)))
        return
    if bundle.kind == "model":
        _say_added(bundle)
        return
    models = ", ".join(
        " ".join(
            str(x) for x in (m.get("name"), f"v{m['version']}" if m.get("version") else None) if x
        )
        for m in bundle.model_summaries()
    )
    console.print(
        f"Pulled {escape(bundle.name)} ({escape(models or 'no models')}; {escape(bundle.precision or '-')} on "
        f"{escape(bundle.accelerator)}) into {escape(str(bundle.dir))}.",
        soft_wrap=True,
        highlight=False,
    )
    console.print(
        f"Run the {kind}: pictograph local {kind}s run {escape(_quoted(bundle.name))} --source FILE",
        highlight=False,
    )


def _prepare(bundle: Bundle, home: LocalHome) -> None:
    """Its programs made ready where they are kept, as it is pulled (``pictograph.local._prepare``), said on stderr: a
    failure is said and keeps the bundle (its first run prepares it, and says the same)."""
    from pictograph.local._prepare import prepare_bundle

    result = prepare_bundle(
        bundle,
        home,
        on_start=lambda doing: err_console.print(f"[dim]{doing}[/dim]", soft_wrap=True),
    )
    for proof in result.proofs:
        _say_proof(proof)
    if result.state == "ready":
        err_console.print(
            f"Ready: the first run starts at once (prepared in {(result.ms or 0) / 1000:.1f} s).",
            soft_wrap=True,
            highlight=False,
        )
    elif result.state == "timeout":
        err_console.print(
            "[yellow]Preparing took over an hour[/yellow]: the first run finishes the work."
        )
    elif result.state == "failed":
        err_console.print(
            f"[yellow]{escape(bundle.name)} could not be prepared here[/yellow]: "
            f"{escape(result.error or 'no word')}. The first run tries again.",
            soft_wrap=True,
        )
    elif result.state == "skipped" and result.error:
        # kept, never lost: this Mac has no engine it can run yet - said now, never at the first run
        err_console.print(
            f"[yellow]Not prepared[/yellow]: {escape(result.error)}",
            soft_wrap=True,
            highlight=False,
        )
        if result.docs_url:
            err_console.print(f"  Docs: {result.docs_url}", soft_wrap=True, highlight=False)


def _client_factory(api_key: str | None) -> Callable[[], Client]:
    """The platform's client, made when a connected page first asks for it - never at the hub's start, so an offline
    device with no key opens its UI as well as any."""

    def make() -> Client:
        from pictograph.cli._client import get_client

        return get_client(api_key)

    return make


def _quoted(name: str) -> str:
    return f'"{name}"' if any(c.isspace() for c in name) else name


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _shown(text: Any) -> str:
    """Words as the CLI prints them: an address's password hidden (``rtsp://user:***@host/...``)."""
    from pictograph.local._bundle import shown

    return shown(str(text))


def _shown_line(line: dict[str, Any]) -> dict[str, Any]:
    """An engine's line as the CLI prints it: a run's source and error, and its summary's source, with an address's
    password hidden (the run's own log keeps them)."""
    out = dict(line)
    for key in ("source", "error"):
        if isinstance(out.get(key), str):
            out[key] = _shown(out[key])
    summary = out.get("summary")
    if isinstance(summary, dict):
        out["summary"] = _shown_line(summary)
    return out


def _shown_detail(detail: dict[str, Any]) -> dict[str, Any]:
    """A bundle's detail as the CLI prints it: its saved source's password hidden (its settings file keeps it)."""
    settings = detail.get("settings")
    if isinstance(settings, dict) and isinstance(settings.get("source"), str):
        return {**detail, "settings": {**settings, "source": _shown(settings["source"])}}
    return detail


def _with_versions(bundle: Bundle) -> dict[str, Any]:
    """A bundle's detail with the version it runs and every version it keeps (oldest first)."""
    from pictograph.local._versions import Versions

    versions = Versions(bundle.dir, bundle.kind)
    state = versions.state()
    return {
        **bundle.detail(),
        "version": state.get("current"),
        "versions": versions.listing(state),
    }


# ------------------------------------------------------------------------------------------------------- models


def _say_added(bundle: Bundle) -> None:
    from pictograph.local import _library

    model = _library.find(_home(), bundle.name)
    version = model.entry.get("version")
    console.print(
        f"{escape(bundle.name)} is on this device ({f'v{escape(str(version))}; ' if version else ''}"
        f"{escape(model.precision)} on {escape(bundle.accelerator)}), ready for any deployment and any workflow here.",
        soft_wrap=True,
        highlight=False,
    )
    console.print(
        f"Deploy the model: pictograph local deployments create {escape(_quoted(bundle.name))}",
        soft_wrap=True,
        highlight=False,
    )


@models_app.command(
    "add",
    help="Add a model to this device, ready for any deployment and any workflow here, offline: one of your "
    "organization's by name, or a public one as organization/model (copied into your organization first). The program "
    "is built the first time: a minute or two.",
)
def add_model(
    model: Annotated[
        str, typer.Argument(help="The model, by name; a public one as organization/model.")
    ],
    name: Annotated[
        str | None,
        typer.Option("--name", help="Name for the model on this device. Default: the model's own."),
    ] = None,
    precision: Annotated[str | None, typer.Option("--precision", help=PRECISION_HELP)] = None,
    accelerator: Annotated[str | None, typer.Option("--accelerator", help=ACCELERATOR_HELP)] = None,
    keep: Annotated[int | None, _keep_option()] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    from pictograph.cli._client import get_client
    from pictograph.exceptions import NotFoundError
    from pictograph.local._registry import own_copy

    ref, (owner, slash, public) = model, model.partition("/")
    if slash and owner and public:
        _home().require_connected("Adding a model")
        client = get_client(api_key)
        try:
            ref = client.models.get(model).name  # one of its own may have a slash in its name
        except NotFoundError:
            ref = own_copy(client, owner, public)
    _pull(
        "model",
        ref,
        name=name,
        model=True,
        accelerator=accelerator,
        precision=precision,
        json_output=json_output,
        api_key=api_key,
        keep=keep,
    )


def _model_row(found: dict[str, Any]) -> dict[str, Any]:
    used = [f"{u['kind']} {u['name']}" for u in found["used_by"]]
    return {
        "name": found["name"],
        "type": found["model_type"],
        "architecture": found["architecture"],
        "version": found["version"],
        "precision": found["precision"],
        "accelerator": found["accelerator"],
        "used by": ", ".join(used) or None,
        "added": (found["added_at"] or "")[:19].replace("T", " ") if found["added"] else None,
    }


@models_app.command(
    "list",
    help="The models on this device: those added, and those that came with a deployment or a workflow.",
)
def list_models(
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    from pictograph.local import _library

    home = _home()
    used = _library.used_by(home)
    rows = [_library.summary(m, used) for m in _library.models(home)]
    if json_output:
        print_json(rows)
        return
    print_table(
        [_model_row(r) for r in rows], title=f"Local models ({len(rows)})", no_wrap=("name",)
    )


@models_app.command(
    "get",
    help="Show a model on this device: classes, versions, folder and what uses the model.",
)
def get_model(
    name: Annotated[str, typer.Argument(help="The model's name on this device.")],
) -> None:
    from pictograph.local import _library
    from pictograph.local._versions import Versions

    home = _home()
    model = _library.find(home, name)
    found = {**_library.summary(model, _library.used_by(home)), "dir": str(model.folder)}
    if model.added:
        found["versions"] = Versions(model.bundle.dir, "model").listing()
    print_json(found)


@models_app.command(
    "refresh",
    help="Bring a model's newest version. A workflow made here takes the new version at the next run; a deployment "
    "keeps the old one until made again or refreshed.",
)
def refresh_model(
    name: Annotated[str, typer.Argument(help="The model's name on this device.")],
    keep: Annotated[int | None, _keep_option()] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    from pictograph.local._registry import refresh_target

    target = refresh_target(_home().bundle("model", name))
    _pull(
        "model",
        target["ref"],
        name=target["name"],
        model=True,
        accelerator=target["accelerator"],
        precision=target["precision"],
        json_output=json_output,
        api_key=api_key,
        keep=keep,
    )


@models_app.command(
    "delete", help="Remove models from this device. What was made with a model keeps working."
)
def delete_model(
    names: Annotated[list[str], typer.Argument(help="The models' names on this device.")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask first.")] = False,
) -> None:
    home = _home()
    for name in names:
        _added(home, name)  # every one found before anything is deleted
    if not yes and not typer.confirm(
        f"Delete the model{'s' if len(names) > 1 else ''} {', '.join(names)} from this device? What was made with "
        f"the model{'s' if len(names) > 1 else ''} keeps working."
    ):
        raise typer.Abort()
    deleted = [home.delete("model", name) for name in names]
    print_json(deleted[0] if len(deleted) == 1 else deleted)


def _added(home: LocalHome, name: str) -> Bundle:
    """The model added as ``name``; one that came with something else is that one's to delete."""
    from pictograph.local import _library
    from pictograph.local._errors import LocalNotFoundError

    try:
        return home.bundle("model", name)
    except LocalNotFoundError:
        held = _library.find(home, name).bundle  # (none by that name says what is here)
        raise CliError(
            f"{name} came with the {held.kind} {held.name}, and goes with the {held.kind}: "
            f"`pictograph local {held.kind}s delete {_quoted(held.name)}`.",
            exit_code=ExitCode.CONFLICT,
            code="not_added",
        ) from None


def _made(kind: str, bundle: Bundle, *, json_output: bool) -> None:
    """Something made on this device, said."""
    if json_output:
        print_json(_shown_detail(_with_versions(bundle)))
        return
    models = ", ".join(str(m.get("name")) for m in bundle.model_summaries())
    console.print(
        f"Made the {kind} {escape(bundle.name)} from {escape(models)}, on this device.",
        soft_wrap=True,
        highlight=False,
    )
    console.print(
        f"Run the {kind}: pictograph local {kind}s run {escape(_quoted(bundle.name))} --source camera",
        soft_wrap=True,
        highlight=False,
    )


def _here(
    home: LocalHome, ref: str, name: str | None, precision: str | None, accelerator: str | None
) -> KeptModel | None:
    """The model a new deployment is made of when it is on this device as it is asked for; None: it is the platform's to give
    (it is not here, or not so; or, connected, a deployment of that name is, which then gets its newest version)."""
    from pictograph.local import _library
    from pictograph.local._bundle import default_name
    from pictograph.local._doctor import device_accelerator
    from pictograph.local._errors import LocalNotFoundError

    try:
        named = _library.find(home, ref)
    except LocalNotFoundError:
        return None
    wanted = accelerator or device_accelerator() or named.bundle.accelerator
    # (the model itself, by its id: one of its name may be kept for another kind of device)
    kept = [m for m in _library.models(home, accelerator=wanted) if m.id == named.id]
    if not kept or precision not in (None, kept[0].precision):
        return None
    model = kept[0]
    taken = home.bundle_dir("deployment", default_name(name or model.name)).exists()
    return None if taken and home.mode() == "connected" else model


@deployments_app.command(
    "create",
    help="Make a local deployment of a model. A model on this device (`pictograph local models list`) is deployed as "
    "is, offline too; any other comes from the platform, at the model's current version (the program built the first "
    "time: a minute or two).",
)
def create_deployment(
    model: Annotated[
        str,
        typer.Argument(help="The model, by name (as for `pictograph deployments create`)."),
    ],
    name: Annotated[
        str | None,
        typer.Option("--name", help="Name for the deployment. Default: the model's."),
    ] = None,
    precision: Annotated[str | None, typer.Option("--precision", help=PRECISION_HELP)] = None,
    accelerator: Annotated[str | None, typer.Option("--accelerator", help=ACCELERATOR_HELP)] = None,
    keep: Annotated[int | None, _keep_option()] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    from pictograph.local import _library

    home = _home()
    kept = _here(home, model, name, _precision(precision), accelerator)
    if kept is not None:
        made = _library.deploy(
            home, kept, name or kept.name, prepare=lambda version: _prepare(version, home)
        )
        _made("deployment", made, json_output=json_output)
        return
    _pull(
        "deployment",
        model,
        name=name,
        model=True,
        accelerator=accelerator,
        precision=precision,
        json_output=json_output,
        api_key=api_key,
        keep=keep,
    )


@deployments_app.command(
    "pull",
    help="Pull a deployment from the platform to this device: the compiled spec, the model's program and the look. "
    "Pulling again adds and switches to a new version (never touching a running run's files) and keeps the settings; "
    "`rollback` goes back.",
)
def pull_deployment(
    deployment: Annotated[str, typer.Argument(help="The deployment, by name.")],
    name: Annotated[
        str | None,
        typer.Option("--name", help="Local name for the deployment. Default: the platform's."),
    ] = None,
    precision: Annotated[str | None, typer.Option("--precision", help=PRECISION_HELP)] = None,
    accelerator: Annotated[str | None, typer.Option("--accelerator", help=ACCELERATOR_HELP)] = None,
    keep: Annotated[int | None, _keep_option()] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    _pull(
        "deployment",
        deployment,
        name=name,
        model=False,
        accelerator=accelerator,
        precision=precision,
        json_output=json_output,
        api_key=api_key,
        keep=keep,
    )


def _graph_option() -> Any:
    return typer.Option(
        "--graph", "-g", help="A graph JSON file ({version,nodes,edges}), or - for stdin."
    )


def _say_wants(name: str, why: str | None) -> None:
    """After a graph was saved: that it is ready, or what it wants first."""
    q = escape(_quoted(name))
    if why:
        err_console.print(
            f"[yellow]{escape(name)} cannot run yet[/yellow]: {escape(why)} Open the workflow in the builder with "
            "`pictograph local ui`.",
            soft_wrap=True,
            highlight=False,
        )
        return
    err_console.print(
        f"Ready. Run the workflow: pictograph local workflows run {q} --source camera",
        soft_wrap=True,
        highlight=False,
    )


@workflows_app.command(
    "create",
    help="Make a workflow on this device from a graph JSON file: each Model block names a model here by the id "
    "`pictograph local models list --json` prints. Offline too; the local UI's builder opens the workflow.",
)
def create_workflow(
    name: Annotated[str, typer.Argument(help="Name for the workflow on this device.")],
    graph: Annotated[str, _graph_option()],
) -> None:
    from pictograph.cli.commands.workflows import _read_graph
    from pictograph.local import _workflows

    said = _workflows.create(_home(), name, _read_graph(graph))
    print_json(said)
    _say_wants(said["name"], said["why"])


@workflows_app.command(
    "pull",
    help="Pull a workflow from the platform to this device: the compiled spec, each model's program and the events' "
    "names. Pulling again adds and switches to a new version; `rollback` goes back. The engine refuses what cannot "
    "run yet, and says why.",
)
def pull_workflow(
    workflow: Annotated[str, typer.Argument(help="The workflow, by name.")],
    name: Annotated[
        str | None,
        typer.Option("--name", help="Local name for the workflow. Default: the platform's."),
    ] = None,
    precision: Annotated[
        str | None, typer.Option("--precision", help="fp16 or fp32. Default: each model block's.")
    ] = None,
    accelerator: Annotated[str | None, typer.Option("--accelerator", help=ACCELERATOR_HELP)] = None,
    keep: Annotated[int | None, _keep_option()] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    _pull(
        "workflow",
        workflow,
        name=name,
        model=False,
        accelerator=accelerator,
        precision=precision,
        json_output=json_output,
        api_key=api_key,
        keep=keep,
    )


# ------------------------------------------------------------------------------------------------------- rollback


def _rollback(kind: str, name: str, *, version: str | None, json_output: bool) -> None:
    from pictograph.local._versions import Versions, rollback

    home = _home()
    done = rollback(home, kind, name, version=version, services=_services(home))
    if json_output:
        print_json(
            {
                "kind": kind,
                "name": done.bundle.name,
                "version": done.version,
                "previous": done.previous,
                "service": done.service,
                "versions": Versions(done.bundle.dir, kind).listing(),
            }
        )
        return
    q = escape(_quoted(done.bundle.name))
    console.print(
        f"{escape(done.bundle.name)} runs version {escape(done.version)}; `pictograph local {kind}s rollback {q}` "
        f"goes back to version {escape(str(done.previous))}.",
        soft_wrap=True,
        highlight=False,
    )
    if done.service is not None:
        err_console.print(
            f"The service was started again on version {escape(done.version)}.",
            soft_wrap=True,
            highlight=False,
        )
    elif _live_run(home, kind, done.bundle.name):
        err_console.print(
            f"A run going now keeps the version it opened with; the next run opens version {escape(done.version)}.",
            soft_wrap=True,
            highlight=False,
        )


#: One text for `local deployments` and `local workflows`, here and below: ``{kind}`` is the group a command is in.
_ROLLBACK_HELP = (
    "Switch a {kind} back to the version before (or the one --version names), at once: a {kind} running as a service "
    "is started again on that version. Every version a pull or an import kept stays; `get` lists them."
)


def _version_option() -> Any:
    return typer.Option(
        "--version",
        help="The version to switch to, from `get`. Default: the one before.",
    )


@deployments_app.command("rollback", help=_ROLLBACK_HELP.format(kind="deployment"))
def rollback_deployment(
    name: Annotated[str, typer.Argument(help="The deployment's local name.")],
    version: Annotated[str | None, _version_option()] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    _rollback("deployment", name, version=version, json_output=json_output)


@workflows_app.command("rollback", help=_ROLLBACK_HELP.format(kind="workflow"))
def rollback_workflow(
    name: Annotated[str, typer.Argument(help="The workflow's local name.")],
    version: Annotated[str | None, _version_option()] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    _rollback("workflow", name, version=version, json_output=json_output)


# ------------------------------------------------------------------------------------------------------- export / import


def _export(kind: str, name: str, *, output: Path, version: str | None, json_output: bool) -> None:
    from pictograph.local._transfer import export_bundle

    home = _home()
    _bundle(home, kind, name)
    done = export_bundle(home, kind, name, output, version=version)
    if json_output:
        print_json(done)
        return
    console.print(
        f"Exported {escape(done['name'])} (version {escape(str(done['version']))}: {done['files']} files, "
        f"{_bytes_words(done['bytes'])}) to {escape(done['output'])}. Carry the archive to the other device and run "
        f"`pictograph local {kind}s import {escape(_quoted(Path(done['output']).name))}` there: every file's SHA-256 "
        "is checked before anything is kept.",
        soft_wrap=True,
        highlight=False,
    )


def _import(
    kind: str, archive: Path, *, name: str | None, keep: int | None, json_output: bool
) -> None:
    from pictograph.local._transfer import engine_notes, import_bundle

    home = _home()
    switched: list[Switched] = []
    bundle, head = import_bundle(
        home,
        archive,
        kind=kind,
        name=name,
        keep=keep,
        prepare=lambda version: _prepare(version, home),
        services=_services(home),
        on_switched=switched.append,
    )
    for done in switched:
        _say_switched(done)
    for note in engine_notes(head):
        err_console.print(f"[dim]{escape(note)}[/dim]", soft_wrap=True)
    if json_output:
        print_json({**_shown_detail(_with_versions(bundle)), "archive": head})
        return
    console.print(
        f"Imported {escape(bundle.name)} from {escape(str(archive))}: every file checked by SHA-256, nothing "
        "sent anywhere.",
        soft_wrap=True,
        highlight=False,
    )


_EXPORT_HELP = (
    "Write a {kind} to one archive for a device with no network: the current version (or --version) as pulled, with a "
    "manifest of every file's SHA-256, this pictograph's version and what the engine needs. Never settings, secrets, "
    "outputs or logs."
)
_IMPORT_HELP = (
    "Import a {kind} from an archive `export` wrote, with no network: every file's SHA-256 is checked before anything "
    "is kept, then the {kind} is prepared and switched to that version (settings kept), as after a pull."
)


def _output_option() -> Any:
    return typer.Option("--output", "-o", help="The archive to write (a .tar).")


@deployments_app.command("export", help=_EXPORT_HELP.format(kind="deployment"))
def export_deployment(
    name: Annotated[str, typer.Argument(help="The deployment's local name.")],
    output: Annotated[Path, _output_option()],
    version: Annotated[
        str | None,
        typer.Option("--version", help="The version to export. Default: the current one."),
    ] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    _export("deployment", name, output=output, version=version, json_output=json_output)


@workflows_app.command("export", help=_EXPORT_HELP.format(kind="workflow"))
def export_workflow(
    name: Annotated[str, typer.Argument(help="The workflow's local name.")],
    output: Annotated[Path, _output_option()],
    version: Annotated[
        str | None,
        typer.Option("--version", help="The version to export. Default: the current one."),
    ] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    _export("workflow", name, output=output, version=version, json_output=json_output)


@deployments_app.command("import", help=_IMPORT_HELP.format(kind="deployment"))
def import_deployment(
    archive: Annotated[Path, typer.Argument(help="The archive `export` wrote.")],
    name: Annotated[
        str | None,
        typer.Option("--name", help="Local name for the deployment. Default: the archive's."),
    ] = None,
    keep: Annotated[int | None, _keep_option()] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    _import("deployment", archive, name=name, keep=keep, json_output=json_output)


@workflows_app.command("import", help=_IMPORT_HELP.format(kind="workflow"))
def import_workflow(
    archive: Annotated[Path, typer.Argument(help="The archive `export` wrote.")],
    name: Annotated[
        str | None,
        typer.Option("--name", help="Local name for the workflow. Default: the archive's."),
    ] = None,
    keep: Annotated[int | None, _keep_option()] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    _import("workflow", archive, name=name, keep=keep, json_output=json_output)


engine_app = command_group(no_args_is_help=True)
app.add_typer(
    engine_app,
    name="engine",
    help="The Linux + CUDA engine's image for a device with no network: export, import.",
)


@engine_app.command(
    "export",
    help="Write the Linux + CUDA engine's image (`docker save`) to one archive, once Docker finds the exact image this "
    "pictograph pins (tag and digest) here.",
)
def engine_export(
    output: Annotated[Path, _output_option()],
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    from pictograph.local._engine_image import export_engine

    done = export_engine(output)
    if json_output:
        print_json(done)
        return
    console.print(
        f"Exported {escape(done['image'])} ({_bytes_words(done['bytes'])}) to {escape(done['output'])}: carry the "
        "archive to the other device and run `pictograph local engine import` there.",
        soft_wrap=True,
        highlight=False,
    )


@engine_app.command(
    "import",
    help="Load an archive `engine export` wrote into Docker (`docker load`), with no network: refused unless the "
    "archive holds the exact image this pictograph pins, checked again as loaded.",
)
def engine_import(
    archive: Annotated[Path, typer.Argument(help="The archive `engine export` wrote.")],
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    from pictograph.local._engine_image import import_engine

    done = import_engine(_home(), archive)
    if json_output:
        print_json(done)
        return
    console.print(
        f"Loaded {escape(done['image'])} (config {escape(done['config'])}, checked as loaded): runs here offline.",
        soft_wrap=True,
        highlight=False,
    )


# ------------------------------------------------------------------------------------------------------- list / get / delete


def _list(kind: str, json_output: bool) -> None:
    home = _home()
    bundles = home.bundles(kind)
    services = _services(home)
    running = {b.name: services.describe(kind, b.name) for b in bundles}
    if json_output:
        print_json([{**b.summary(), "service": running[b.name]} for b in bundles])
        return
    rows = [
        {
            "name": b.name,
            "service": _service_words(running[b.name]),
            "models": ", ".join(str(m.get("name")) for m in b.model_summaries()),
            "precision": b.precision,
            "accelerator": b.accelerator,
            "from": " ".join(str(x) for x in (b.source.get("type"), b.source.get("name")) if x)
            or None,
            "pulled": (b.pulled_at or "")[:19].replace("T", " ") or None,
        }
        for b in bundles
    ]
    print_table(rows, title=f"Local {kind}s ({len(rows)})", no_wrap=("name",))


def _get(kind: str, name: str) -> None:
    home = _home()
    bundle = home.bundle(kind, name)
    runs = home.runs(kind, bundle.name)
    print_json(
        {
            **_shown_detail(_with_versions(bundle)),
            "dir": str(bundle.dir),
            "logs": str(home.logs_dir(kind, bundle.name)),
            "runs": len(runs),
            "service": _services(home).describe(kind, bundle.name),
        }
    )


def _captured(bundle: Bundle) -> int:
    """How many frames a bundle's captures hold."""
    from pictograph.local import _captures

    return sum(1 for _ in _captures.frames(_captures.root(bundle.dir)))


def _delete(kind: str, names: list[str], *, yes: bool, keep_logs: bool) -> None:
    home = _home()
    bundles = [
        home.bundle(kind, name) for name in names
    ]  # every name found before anything is deleted
    whose = "their" if len(bundles) > 1 else "its"
    also = [] if keep_logs else [f"{whose} runs' logs"]
    captured = 0 if yes or kind == "model" else sum(_captured(b) for b in bundles)
    if captured:
        also.append(f"{whose} {captured:,} captured frame{'' if captured == 1 else 's'}")
    listed = ", ".join([", ".join(b.name for b in bundles), *also[:-1]])
    if not yes and not typer.confirm(
        f"Delete the local {kind}{'s' if len(bundles) > 1 else ''} {listed}{f' and {also[-1]}' if also else ''}?"
    ):
        raise typer.Abort()
    services = _services(home)
    for b in bundles:
        services.uninstall(
            kind, b.name
        )  # its service first: an engine never runs a bundle deleted under it
    deleted = [home.delete(kind, b.name, logs=not keep_logs) for b in bundles]
    print_json(deleted[0] if len(deleted) == 1 else deleted)


@deployments_app.command("list", help="The deployments kept on this device.")
def list_deployments(
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    _list("deployment", json_output)


@workflows_app.command("list", help="The workflows kept on this device.")
def list_workflows(
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    _list("workflow", json_output)


@deployments_app.command(
    "get", help="Show a local deployment: models, classes, look, settings and folder."
)
def get_deployment(
    name: Annotated[str, typer.Argument(help="The deployment's local name.")],
) -> None:
    _get("deployment", name)


@workflows_app.command(
    "get", help="Show a local workflow: models, classes, look, settings and folder."
)
def get_workflow(name: Annotated[str, typer.Argument(help="The workflow's local name.")]) -> None:
    _get("workflow", name)


# ------------------------------------------------------------------------------------------------------- update

#: `--reset`'s words for each saved setting (the file's keys).
_RESETS = {
    "confidence": "confidence",
    "max-rate": "max_rate",
    "source": "source",
    "camera-format": "camera_format",
    "log-budget": "log_budget_bytes",
    "outputs": "outputs",
    "health": "health",
    "captures": "captures",
}
_SIZE_UNITS = {
    "": 1,
    "b": 1,
    "kb": 10**3,
    "mb": 10**6,
    "gb": 10**9,
    "tb": 10**12,
    "kib": 1 << 10,
    "mib": 1 << 20,
    "gib": 1 << 30,
    "tib": 1 << 40,
}


def _size(words: str | None) -> int | None:
    """``10GB``, ``500MB``, ``1.5GiB`` or a number of bytes, as bytes (KB/MB/GB/TB decimal, KiB/MiB/GiB/TiB binary)."""
    import re

    if words is None:
        return None
    found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*", words)
    unit = (found.group(2) if found else "").lower()
    if not found or unit not in _SIZE_UNITS:
        raise typer.BadParameter(
            f"a size, as 10GB, 500MB or 1.5GiB, not {words!r}.", param_hint="--log-budget"
        )
    return int(float(found.group(1)) * _SIZE_UNITS[unit])


def _bytes_words(n: Any) -> str:
    if not isinstance(n, int):
        return "-"
    for unit, size in (("TB", 10**12), ("GB", 10**9), ("MB", 10**6)):
        if n >= size:
            return f"{n / size:.3g} {unit}"
    return f"{n:,} bytes"


def _live_run(home: LocalHome, kind: str, name: str) -> str | None:
    """The id of the run whose log is being written now (a running engine of the bundle), else None."""
    return home.live_run(kind, name)


def _json_words(words: str | None, flag: str) -> Any:
    """``--outputs`` / ``--health`` / ``--captures``: JSON, or ``@path`` to a file of it (``@-``: stdin)."""
    import json
    import sys

    if words is None:
        return None
    text = words
    if words.startswith("@"):
        where = words[1:]
        try:
            text = sys.stdin.read() if where == "-" else Path(where).expanduser().read_text("utf-8")
        except OSError as e:
            raise typer.BadParameter(f"{where} cannot be read: {e}", param_hint=flag) from e
    try:
        return json.loads(text)
    except ValueError as e:
        raise typer.BadParameter(f"not JSON ({e}).", param_hint=flag) from e


def _watchdog_flips(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Whether a change to ``health`` changes the --watchdog a service's engine is started with."""

    def named(settings: dict[str, Any]) -> bool:
        health = settings.get("health")
        return isinstance(health, dict) and health.get("no_frames_exit_s") is not None

    return named(before) != named(after)


def _outputs_words(saved: dict[str, Any]) -> str:
    outputs = saved.get("outputs") or []
    if not outputs:
        return "none"
    return ", ".join(
        f"{o.get('type')} {_shown(o.get('url') or o.get('host') or o.get('brokers') or o.get('path') or '')}".strip()
        for o in outputs
        if isinstance(o, dict)
    )


def _health_words(saved: dict[str, Any]) -> str:
    health = saved.get("health") or {}
    words = []
    seconds = health.get("no_frames_exit_s") if isinstance(health, dict) else None
    if seconds:
        words.append(f"ends after {seconds} s with no frame")
    elif seconds == 0:
        words.append("never ends for lack of frames")
    beat = health.get("heartbeat") if isinstance(health, dict) else None
    if isinstance(beat, dict):
        words.append(
            f"a heartbeat to {_shown(beat.get('url'))} every {beat.get('interval_s') or 60} s"
        )
    return "; ".join(words) or "the engine's (a service ends after 300 s with no frame)"


def _bundle(home: LocalHome, kind: str, name: str) -> Bundle:
    """The bundle a command changes or packs. A workflow made on this device has none until its first run, and was "not
    there" to a setting before that: its first version is made here, as a run makes it, or it is said why it cannot be."""
    if kind == "workflow":
        from pictograph.local import _workflows

        if _workflows.draft_summary(home, name) is not None:
            return _workflows.ready(home, name, services=_services(home))
    return home.bundle(kind, name)


def _update(
    kind: str,
    name: str,
    *,
    confidence: float | None,
    max_rate: float | None,
    source: str | None,
    camera_format: str | None,
    log_budget: str | None,
    reset: list[str] | None,
    json_output: bool,
    outputs: str | None = None,
    health: str | None = None,
    captures: str | None = None,
) -> None:
    from pictograph.local import _captures

    home = _home()
    bundle = _bundle(home, kind, name)
    patch: dict[str, Any] = {}
    for key, value in (
        ("confidence", confidence),
        ("max_rate", max_rate),
        ("source", source),
        ("camera_format", camera_format),
        ("log_budget_bytes", _size(log_budget)),
        ("outputs", _json_words(outputs, "--outputs")),
        ("health", _json_words(health, "--health")),
        ("captures", _json_words(captures, "--captures")),
    ):
        if value is not None:
            patch[key] = value
    for words in reset or []:
        reset_key = _RESETS.get(words.strip().lower())
        if reset_key is None:
            raise typer.BadParameter(
                f"one of {', '.join(_RESETS)}, not {words!r}.", param_hint="--reset"
            )
        if reset_key in patch:
            raise typer.BadParameter(f"{words} is both set and reset.", param_hint="--reset")
        patch[reset_key] = None
    if not patch:
        raise CliError(
            "Name what to change: --confidence, --max-rate, --source, --camera-format, --log-budget, --outputs, "
            "--health, --captures, or --reset a setting to the default.",
            exit_code=ExitCode.INVALID,
            code="nothing_to_update",
        )
    before = bundle.settings()
    saved = bundle.update_settings(patch, offline=home.offline)
    live = _live_run(home, kind, bundle.name)
    restarted: dict[str, Any] | None = None
    if "health" in patch and _watchdog_flips(before, saved):
        # a service's engine is started with --watchdog unless its settings name their own: started again with words
        # that match them
        from pictograph.local._service import restart_plan

        plan = restart_plan(home, kind, bundle.name, services=_services(home))
        restarted = plan() if plan is not None else None
    if json_output:
        print_json(
            {
                "kind": kind,
                "name": bundle.name,
                "settings": _shown_detail({"settings": saved})["settings"],
                "changed": sorted(patch),
                "applied_to": live,
                "service_restarted": restarted is not None,
            }
        )
        return
    rows = [
        {
            "setting": "confidence",
            "value": "each model's own" if saved.get("confidence") is None else saved["confidence"],
        },
        {
            "setting": "max rate",
            "value": "the device's whole rate"
            if saved.get("max_rate") is None
            else f"{saved['max_rate']:g} results per second",
        },
        {
            "setting": "source",
            "value": _shown(saved["source"])
            if saved.get("source")
            else "none (each run names one)",
        },
        {
            "setting": "camera format",
            "value": saved.get("camera_format") or "the engine's (1280x720@30 on a Mac)",
        },
        {"setting": "log budget", "value": _bytes_words(saved.get("log_budget_bytes"))},
        {"setting": "outputs", "value": _outputs_words(saved)},
        {"setting": "health", "value": _health_words(saved)},
        {"setting": "captures", "value": _captures.words(saved.get("captures"))},
    ]
    print_table(rows, title=f"{bundle.name}'s settings", no_wrap=("setting",))
    err_console.print(
        f"The running run ({escape(live)}) takes these settings within a second."
        if live
        else "The next run starts with these settings.",
        soft_wrap=True,
        highlight=False,
    )
    if restarted is not None:
        err_console.print(
            "The service was started again to take the health settings.",
            soft_wrap=True,
            highlight=False,
        )


_UPDATE_HELP = (
    "Change a {kind}'s saved settings - what every run starts with, and what a running run takes at once (the "
    "confidence live; a new max rate, source, camera format or captures by starting the run again). --outputs sends the "
    "results to a webhook, MQTT, TCP, UDP or a file (Linux + CUDA: Kafka, Redis and AMQP too); --health ends a run "
    "that sees no frame and posts a heartbeat; --captures saves frames on this device. The local UI writes the same "
    "settings."
)


def _o(which: str) -> Any:
    """A fresh option of `update`'s for each command (never one object shared between two)."""
    if which == "confidence":
        return typer.Option(
            "--confidence", min=0.0, max=1.0, help="Every model's confidence (0 to 1)."
        )
    if which == "max_rate":
        return typer.Option(
            "--max-rate", min=0.1, max=10_000.0, help="At most N results per second."
        )
    if which == "source":
        return typer.Option(
            "--source",
            "-s",
            help="What a run opens on: camera, camera:N, rtsp://... or a video file.",
        )
    if which == "log_budget":
        return typer.Option(
            "--log-budget",
            help="The most the runs' logs keep, as 10GB or 500MB (the oldest go first).",
        )
    if which == "reset":
        return typer.Option(
            "--reset",
            help="Put back to the default: confidence, max-rate, source, camera-format, log-budget, outputs, health "
            "or captures (repeatable).",
        )
    if which == "outputs":
        return typer.Option(
            "--outputs",
            help='Where the results go, as JSON or @file: a list of at most 8, e.g. [{"type": "webhook", "url": '
            '"https://hooks.example/x", "secret_env": "HOOK_SECRET"}]. Replaces the list; [] sends nowhere.',
        )
    if which == "health":
        return typer.Option(
            "--health",
            help='The watchdog and the heartbeat, as JSON or @file: {"no_frames_exit_s": 300, "heartbeat": {"url": '
            '"https://...", "interval_s": 60}} (null or 0 turns either off).',
        )
    if which == "captures":
        return typer.Option(
            "--captures",
            help='The frames to save on this device, as JSON or @file: {"passive_capture": {"every_s": 10}, '
            '"active_capture": {"every_s": 2, "classes": ["person"], "directory": "/people"}} - a frame every so many '
            "seconds, and one while a class is present (a deployment's; no classes: any), at most one a second in all. "
            "null saves nothing.",
        )
    return typer.Option("--json", help=JSON_HELP)


@deployments_app.command("update", help=_UPDATE_HELP.format(kind="deployment"))
def update_deployment(
    name: Annotated[str, typer.Argument(help="The deployment's local name.")],
    confidence: Annotated[float | None, _o("confidence")] = None,
    max_rate: Annotated[float | None, _o("max_rate")] = None,
    source: Annotated[str | None, _o("source")] = None,
    camera_format: Annotated[str | None, _camera_format_option()] = None,
    log_budget: Annotated[str | None, _o("log_budget")] = None,
    outputs: Annotated[str | None, _o("outputs")] = None,
    health: Annotated[str | None, _o("health")] = None,
    captures: Annotated[str | None, _o("captures")] = None,
    reset: Annotated[list[str] | None, _o("reset")] = None,
    json_output: Annotated[bool, _o("json")] = False,
) -> None:
    _update(
        "deployment",
        name,
        confidence=confidence,
        max_rate=max_rate,
        source=source,
        camera_format=camera_format,
        log_budget=log_budget,
        reset=reset,
        json_output=json_output,
        outputs=outputs,
        health=health,
        captures=captures,
    )


def _show_captures(
    kind: str,
    name: str,
    *,
    upload: str | None,
    directory: str | None,
    json_output: bool,
    api_key: str | None,
) -> None:
    from pictograph.local import _captures

    home = _home()
    bundle = home.bundle(kind, name)
    at = "/" if directory is None else _captures.folder(directory)
    if at is None:
        raise typer.BadParameter(
            "a folder of the captures, such as /people.", param_hint="--directory"
        )
    if upload is not None:
        from pictograph.cli._client import get_client

        # nothing leaves this device but what is asked for here
        home.require_connected("Uploading captures")
        done = _captures.upload(get_client(api_key), bundle.dir, dataset=upload, directory=at)
        if json_output:
            print_json(done)
        else:
            console.print(
                f"Uploaded {done['images_uploaded']:,} frame{'' if done['images_uploaded'] == 1 else 's'} into "
                f"{escape(done['dataset'])}, {done['annotated']:,} with predictions"
                + (f"; {done['images_skipped']:,} there already" if done["images_skipped"] else "")
                + ".",
                soft_wrap=True,
                highlight=False,
            )
        if done["failures"]:
            raise CliError(
                f"{len(done['failures'])} could not be uploaded: {done['failures'][0]['filename']}: "
                f"{done['failures'][0]['reason']}",
                exit_code=ExitCode.FAILED,
                code="upload_incomplete",
                details={"failures": done["failures"][:20]},
            )
        return
    saved = bundle.settings().get("captures")
    held = _captures.held(bundle.dir, at)
    if json_output:
        print_json({"kind": kind, "name": bundle.name, "captures": saved, "directory": at, **held})
        return
    frames = held["frames"]
    if frames:
        top = frames - sum(f["frames"] for f in held["folders"])
        rows = [{"folder": "/", "frames": top}] if top else []
        rows += [{"folder": f["path"], "frames": f["frames"]} for f in held["folders"]]
        print_table(rows, title="Captured frames", no_wrap=("folder",))
        said = f"{frames:,} frame{'' if frames == 1 else 's'}, {_bytes_words(held['bytes'])}."
    else:
        said = f"{escape(bundle.name)} has saved no frame{'' if at == '/' else f' in {escape(at)}'} yet."
    how = "" if _captures.is_on(saved) else " `update --captures` turns saving frames on."
    err_console.print(
        f"{said} Saving now: {escape(_captures.words(saved))}. Kept in {escape(held['path'])}.{how}",
        soft_wrap=True,
        highlight=False,
    )


_CAPTURES_HELP = (
    "The frames a {kind}'s runs saved on this device: how many in each folder and where they are kept (JPEGs, each "
    "with the predictions beside). --upload sends the frames into a dataset, folders and annotations included. "
    "`update --captures` says what is saved."
)


def _captures_option(which: str) -> Any:
    if which == "upload":
        return typer.Option(
            "--upload",
            help="Upload the frames into this dataset (made if missing); a frame already there is passed over.",
        )
    return typer.Option("--directory", "-d", help="Only this folder, e.g. /people.")


@deployments_app.command("captures", help=_CAPTURES_HELP.format(kind="deployment"))
def deployment_captures(
    name: Annotated[str, typer.Argument(help="The deployment's local name.")],
    upload: Annotated[str | None, _captures_option("upload")] = None,
    directory: Annotated[str | None, _captures_option("directory")] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    _show_captures(
        "deployment",
        name,
        upload=upload,
        directory=directory,
        json_output=json_output,
        api_key=api_key,
    )


@workflows_app.command("captures", help=_CAPTURES_HELP.format(kind="workflow"))
def workflow_captures(
    name: Annotated[str, typer.Argument(help="The workflow's local name.")],
    upload: Annotated[str | None, _captures_option("upload")] = None,
    directory: Annotated[str | None, _captures_option("directory")] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    _show_captures(
        "workflow",
        name,
        upload=upload,
        directory=directory,
        json_output=json_output,
        api_key=api_key,
    )


@workflows_app.command(
    "update",
    help=_UPDATE_HELP.format(kind="workflow")
    + " --graph replaces the graph from the next run on; --name renames a stopped workflow.",
)
def update_workflow(
    name: Annotated[str, typer.Argument(help="The workflow's local name.")],
    graph: Annotated[str | None, _graph_option()] = None,
    new_name: Annotated[str | None, typer.Option("--name", help="A new local name.")] = None,
    confidence: Annotated[float | None, _o("confidence")] = None,
    max_rate: Annotated[float | None, _o("max_rate")] = None,
    source: Annotated[str | None, _o("source")] = None,
    camera_format: Annotated[str | None, _camera_format_option()] = None,
    log_budget: Annotated[str | None, _o("log_budget")] = None,
    outputs: Annotated[str | None, _o("outputs")] = None,
    health: Annotated[str | None, _o("health")] = None,
    captures: Annotated[str | None, _o("captures")] = None,
    reset: Annotated[list[str] | None, _o("reset")] = None,
    json_output: Annotated[bool, _o("json")] = False,
) -> None:
    if graph is not None or new_name is not None:
        from pictograph.cli.commands.workflows import _read_graph
        from pictograph.local import _workflows

        home = _home()
        wanted = _read_graph(graph) if graph is not None else None
        if new_name is not None:
            name = _workflows.rename(home, name, new_name)
        said = _workflows.save(home, name, wanted) if wanted is not None else None
        rest = (
            confidence, max_rate, source, camera_format, log_budget, outputs, health, captures, reset,
        )  # fmt: skip
        if all(x is None for x in rest):
            print_json(said if said is not None else _workflows.get(home, name))
            if said is not None:
                _say_wants(name, said["why"])
            return
    _update(
        "workflow",
        name,
        confidence=confidence,
        max_rate=max_rate,
        source=source,
        camera_format=camera_format,
        log_budget=log_budget,
        reset=reset,
        json_output=json_output,
        outputs=outputs,
        health=health,
        captures=captures,
    )


# ------------------------------------------------------------------------------------------------------- secrets


def _secret_set(kind: str, name: str, key: str, *, json_output: bool) -> None:
    import sys

    from pictograph.local._secrets import check_key, check_value, set_secret

    home = _home()
    bundle = _bundle(home, kind, name)
    check_key(key)
    if sys.stdin.isatty():
        value = typer.prompt(f"{key}'s value", hide_input=True, confirmation_prompt=True)
    else:
        value = sys.stdin.read()
        # a value piped in (`printf %s ... |`, a file) ends where its line does: one trailing newline is the pipe's
        value = value[:-1] if value.endswith("\n") else value
        value = value[:-1] if value.endswith("\r") else value
    new = set_secret(bundle, key, check_value(value))
    if json_output:
        print_json({"kind": kind, "name": bundle.name, "secret": key, "set": True, "new": new})
        return
    console.print(
        f"{escape(key)} is {'set' if new else 'changed'} for {escape(bundle.name)} (the {kind}'s secrets.env, "
        "this user's alone). The engine reads the secret when a run opens.",
        soft_wrap=True,
        highlight=False,
    )


def _secret_list(kind: str, name: str, *, json_output: bool) -> None:
    from pictograph.local._secrets import names

    home = _home()
    bundle = home.bundle(kind, name)
    found = names(bundle)
    if json_output:
        print_json({"kind": kind, "name": bundle.name, "secrets": found})
        return
    print_table([{"secret": n} for n in found], title=f"{bundle.name}'s secrets ({len(found)})")


def _secret_unset(kind: str, name: str, key: str, *, json_output: bool) -> None:
    from pictograph.local._secrets import unset_secret

    home = _home()
    bundle = home.bundle(kind, name)
    if not unset_secret(bundle, key):
        raise CliError(
            f"{bundle.name} has no secret {key}.", exit_code=ExitCode.NOT_FOUND, code="no_secret"
        )
    if json_output:
        print_json({"kind": kind, "name": bundle.name, "secret": key, "set": False})
        return
    console.print(f"{escape(key)} is removed from {escape(bundle.name)}.", highlight=False)


def _secret_app(kind: str) -> typer.Typer:
    """`secret set | list | unset` of one kind (a group of its own for each: never one object shared by two)."""
    group = command_group(no_args_is_help=True)

    @group.command(
        "set",
        help=f"Set a secret the {kind}'s outputs name by secret_env (a webhook's signing secret): the value from "
        "stdin, or a hidden prompt - never an argument (every process of the device can read those).",
    )
    def set_command(
        name: Annotated[str, typer.Argument(help="The deployment's or workflow's local name.")],
        key: Annotated[str, typer.Argument(help="The secret's name: A-Z, 0-9 and _.")],
        json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    ) -> None:
        _secret_set(kind, name, key, json_output=json_output)

    @group.command("list", help=f"List a {kind}'s secrets by name (never a value).")
    def list_command(
        name: Annotated[str, typer.Argument(help="The deployment's or workflow's local name.")],
        json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    ) -> None:
        _secret_list(kind, name, json_output=json_output)

    @group.command("unset", help="Remove a secret.")
    def unset_command(
        name: Annotated[str, typer.Argument(help="The deployment's or workflow's local name.")],
        key: Annotated[str, typer.Argument(help="The secret's name.")],
        json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    ) -> None:
        _secret_unset(kind, name, key, json_output=json_output)

    return group


deployments_app.add_typer(
    _secret_app("deployment"),
    name="secret",
    help="A deployment's secrets (secrets.env, this user's alone): set, list, unset.",
)
workflows_app.add_typer(
    _secret_app("workflow"),
    name="secret",
    help="A workflow's secrets (secrets.env, this user's alone): set, list, unset.",
)


# ------------------------------------------------------------------------------------------------------- service


def _services(home: LocalHome) -> Services:
    from pictograph.local._service import Services

    return Services(home)


def _service_words(found: dict[str, Any] | None) -> str | None:
    """A service's state in a table's cell: running, restarting, or not loaded (the system no longer has it)."""
    if found is None:
        return None
    return {"running": "running", "restarting": "restarting"}.get(
        str(found.get("state")), "not loaded"
    )


def _refuse_if_service(home: LocalHome, kind: str, name: str) -> None:
    """A run refused while the bundle runs as a service: two engines would share its camera and its log."""
    found = _services(home).describe(kind, name)
    if found is not None and found.get("state") in ("running", "restarting"):
        raise CliError(
            f"{name} runs as a service on this device: `pictograph local {kind}s stop {_quoted(name)}` ends the service.",
            exit_code=ExitCode.CONFLICT,
            code="running_as_service",
        )


def _start(
    kind: str,
    name: str,
    *,
    source: str | None,
    confidence: float | None,
    max_rate: float | None,
    camera_format: str | None,
    json_output: bool,
    at_boot: bool = False,
    gpu: str | None = None,
) -> None:
    from pictograph.local._service import start_service
    from pictograph.local._workflows import to_run

    home = _home()
    services = _services(home)
    bundle = to_run(
        home, kind, name, prepare=lambda version: _prepare(version, home), services=services
    )
    engine = _check_runs_here(bundle)
    chosen = cast("str", _run_source(bundle, source, required=True))
    err_console.print(f"Starting {escape(bundle.name)} as a service...", soft_wrap=True)
    got = start_service(
        home,
        bundle,
        engine,
        source=chosen,
        confidence=confidence,
        max_rate=max_rate,
        camera_format=camera_format,
        services=services,
        at_boot=at_boot,
        gpu=gpu,
    )
    linger = services.linger()
    if json_output:
        print_json({**got, "linger": linger})
        return
    if got["manager"] == "launchd" and got.get("at_boot"):
        when = "at each boot, with no one logged in"
    elif got["manager"] == "launchd":
        when = "at each login"
    elif linger:
        when = "at boot"
    else:
        when = "at your login (at boot once `sudo loginctl enable-linger $USER` is run)"
    q = _quoted(bundle.name)
    console.print(
        f"{escape(bundle.name)} runs as a service (pid {got['pid']}): started now, again {when}, and again "
        f"whenever the run ends. `pictograph local {kind}s logs {escape(q)} --live` follows the log; "
        f"`pictograph local {kind}s stop {escape(q)}` ends the service.",
        soft_wrap=True,
        highlight=False,
    )


def _stop(kind: str, name: str, *, json_output: bool) -> None:
    from pictograph.local import check_name

    home = _home()
    local = check_name(name)  # its service is stopped even when its bundle is gone
    if not _services(home).uninstall(kind, local):
        raise CliError(
            f"{local} does not run as a service on this device.",
            exit_code=ExitCode.NOT_FOUND,
            code="no_service",
        )
    if json_output:
        print_json({"kind": kind, "name": local, "state": "stopped"})
        return
    console.print(
        f"{escape(local)}'s service ended the run and is removed.", soft_wrap=True, highlight=False
    )


_START_HELP = (
    "Keep a {kind} running as a service of this device: started now, again at each login (macOS) or at boot (Linux), "
    "and again whenever a run ends - no terminal needed. The runs log as every run does (`logs`), and `update` reaches "
    "the service."
)

AT_BOOT_HELP = (
    "macOS: start at each boot with no one logged in, as you (an administrator's password is asked once). For an "
    "rtsp:// stream or a video file: macOS gives a camera to no one then. Linux services start at boot already."
)


@deployments_app.command("start", help=_START_HELP.format(kind="deployment"))
def start_deployment(
    name: Annotated[str, typer.Argument(help="The deployment's local name.")],
    source: Annotated[str | None, _source_option()] = None,
    confidence: Annotated[float | None, _o("confidence")] = None,
    max_rate: Annotated[float | None, _o("max_rate")] = None,
    camera_format: Annotated[str | None, _camera_format_option()] = None,
    at_boot: Annotated[bool, typer.Option("--at-boot", help=AT_BOOT_HELP)] = False,
    gpu: Annotated[str | None, _gpu_option()] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    _start(
        "deployment",
        name,
        source=source,
        confidence=confidence,
        max_rate=max_rate,
        camera_format=_camera_format_words(camera_format),
        json_output=json_output,
        at_boot=at_boot,
        gpu=gpu,
    )


@workflows_app.command("start", help=_START_HELP.format(kind="workflow"))
def start_workflow(
    name: Annotated[str, typer.Argument(help="The workflow's local name.")],
    source: Annotated[str | None, _source_option()] = None,
    confidence: Annotated[float | None, _o("confidence")] = None,
    max_rate: Annotated[float | None, _o("max_rate")] = None,
    camera_format: Annotated[str | None, _camera_format_option()] = None,
    at_boot: Annotated[bool, typer.Option("--at-boot", help=AT_BOOT_HELP)] = False,
    gpu: Annotated[str | None, _gpu_option()] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    _start(
        "workflow",
        name,
        source=source,
        confidence=confidence,
        max_rate=max_rate,
        camera_format=_camera_format_words(camera_format),
        json_output=json_output,
        at_boot=at_boot,
        gpu=gpu,
    )


@deployments_app.command(
    "stop", help="Stop and remove a deployment's service (the run ends cleanly)."
)
def stop_deployment(
    name: Annotated[str, typer.Argument(help="The deployment's local name.")],
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    _stop("deployment", name, json_output=json_output)


@workflows_app.command("stop", help="Stop and remove a workflow's service (the run ends cleanly).")
def stop_workflow(
    name: Annotated[str, typer.Argument(help="The workflow's local name.")],
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    _stop("workflow", name, json_output=json_output)


# ------------------------------------------------------------------------------------------------------- run


def _check_runs_here(bundle: Bundle) -> Path:
    """The engine to run ``bundle`` with; a failure that says why it cannot run on this device."""
    from pictograph.local._doctor import cuda_present, device
    from pictograph.local._engine import find_docker, find_engine

    if bundle.accelerator == "cuda":
        if not cuda_present():
            raise CliError(
                f"{bundle.name} is a CUDA bundle, for an NVIDIA GPU with Docker: this device does not have both.",
                exit_code=ExitCode.CONFLICT,
                code="accelerator_unavailable",
            )
        return find_docker()
    found = device()
    if not found["apple_silicon"]:
        raise CliError(
            f"{bundle.name} runs on Apple silicon, and this is {found['system']} on {found['arch']}.",
            exit_code=ExitCode.CONFLICT,
            code="accelerator_unavailable",
        )
    return find_engine()


def _run_source(bundle: Bundle, source: str | None, *, required: bool) -> str | None:
    from pictograph.local import check_source

    chosen = source if source is not None else bundle.settings().get("source")
    if chosen is None:
        if required:
            raise CliError(
                f"Name what {bundle.name} runs on: --source camera, camera:N, rtsp://... or a video file.",
                exit_code=ExitCode.INVALID,
                code="no_source",
            )
        return None
    return check_source(str(chosen))


def _say_run(line: dict[str, Any]) -> None:
    """A run's state, for a person (stderr). The engine's words are text, never markup (a file may be named
    `clip [1].mp4`; a stray `[/]` would stop the CLI)."""
    state, run = line.get("state"), escape(str(line.get("run")))
    if state == "running":
        err_console.print(
            f"Running {run} on {escape(_shown(line.get('source')))}. Ctrl-C ends the run.",
            soft_wrap=True,
        )
    elif state == "failed":
        err_console.print(
            f"[red]Run {run} failed:[/red] {escape(_shown(line.get('error')))}", soft_wrap=True
        )
    elif state == "ended":
        summary = _dict(line.get("summary"))
        latency = _dict(summary.get("latency_ms"))
        p50 = f", p50 {latency['p50']:g} ms" if isinstance(latency.get("p50"), int | float) else ""
        err_console.print(
            f"Run {run} ended: {summary.get('frames', 0):,} frames in {float(summary.get('seconds') or 0):.1f} s, "
            f"{float(summary.get('results_per_second') or 0):.1f} results per second{p50}.",
            soft_wrap=True,
        )


def _say_proof(line: dict[str, Any]) -> None:
    """A platform program's proof as the engine opened it, for a person (stderr): proven, inconclusive (it runs), or
    refused (the engine ends with its words)."""
    model, words = escape(str(line.get("model") or "A model")), escape(str(line.get("words") or ""))
    if line.get("passed") is True:
        err_console.print(f"{model}: proven here ({words}).", soft_wrap=True, highlight=False)
    elif line.get("kind") == "tensors":
        err_console.print(
            f"[yellow]{model}: the proof is inconclusive[/yellow] ({words}); the model runs.",
            soft_wrap=True,
            highlight=False,
        )
    else:
        err_console.print(
            f"[red]{model} does not answer here as the trained model does:[/red] {words}",
            soft_wrap=True,
            highlight=False,
        )


def _engine_failed(said: list[dict[str, Any]], code: int | None, tail: str) -> CliError:
    error = next((str(x.get("message")) for x in said if x.get("type") == "error"), None)
    failed = next(
        (
            str(x.get("error"))
            for x in reversed(said)
            if x.get("type") == "run" and x.get("state") == "failed"
        ),
        None,
    )
    message = error or failed or tail.strip().splitlines()[-1:] or [f"exit {code}"]
    words = message if isinstance(message, str) else message[0]
    return CliError(
        f"The engine stopped: {_shown(words)}",
        exit_code=ExitCode.INVALID if code == 2 else ExitCode.FAILED,
        code="engine_failed",
        details={"exit": code},
    )


def _take_lease(bundle: Bundle, what: str) -> Path:
    from pictograph.local._versions import Versions

    return Versions(bundle.dir, bundle.kind).take_lease(what=what)


def _release_lease(held: Path) -> None:
    from pictograph.local._versions import Versions

    Versions.release(held)


def _headless(
    bundle: Bundle,
    home: LocalHome,
    *,
    source: str,
    frames: bool,
    confidence: float | None,
    max_rate: float | None,
    seconds: float | None,
    camera_format: str | None = None,
    gpu: str | None = None,
) -> None:
    from pictograph.local._engine import EngineProcess, check_gpu, engine_command, run_args

    engine = _check_runs_here(bundle)
    gpu = check_gpu(gpu, accelerator=bundle.accelerator)
    logs = home.make(home.logs_dir(bundle.kind, bundle.name))
    # the run's own flags alone: the engine reads the bundle's saved settings as it starts, and applies their changes
    # while it runs (a flag wins for this run)
    args = run_args(
        bundle.dir,
        source=source,
        headless=True,
        frames=frames,
        confidence=confidence,
        max_rate=max_rate,
        seconds=seconds,
        log_dir=logs,
        camera_format=camera_format,
    )
    command = engine_command(
        engine,
        args,
        accelerator=bundle.accelerator,
        bundle_dir=bundle.dir,
        log_dir=logs,
        source=source,
        offline=home.offline,
        gpu=gpu,
        device_dir=home.device_dir,
    )
    # its lease on the bundle's versions while its engine lives: a pull meanwhile removes no version it may hold
    held = _take_lease(bundle, f"a headless run of {bundle.name}")
    try:
        process = EngineProcess(command.program, command.args, env=command.env)
        err_console.print(f"Opening {escape(bundle.name)}...", soft_wrap=True)
        said: list[dict[str, Any]] = []
        stopping = False
        while True:
            try:
                for line in process.lines():
                    print_json_line(_shown_line(line))
                    if line.get("type") in ("run", "error"):
                        said.append(line)
                    if line.get("type") == "run":
                        _say_run(line)
                    elif line.get("type") == "proof":
                        _say_proof(line)
                break
            except KeyboardInterrupt:
                if stopping:
                    process.end(grace=1.0)
                    break
                stopping = True
                err_console.print("[dim]Ending the run (Ctrl-C again to stop at once)...[/dim]")
                process.close_stdin()
        code = process.end(grace=5.0)
    finally:
        _release_lease(held)
    runs = [x for x in said if x.get("type") == "run" and x.get("state") in ("ended", "failed")]
    if code not in (0, None) or (runs and all(x.get("state") == "failed" for x in runs)):
        raise _engine_failed(said, code, process.stderr_tail())
    if not runs and any(x.get("type") == "error" for x in said):
        raise _engine_failed(said, code, process.stderr_tail())


def _with_ui(
    bundle: Bundle,
    home: LocalHome,
    *,
    source: str | None,
    confidence: float | None,
    max_rate: float | None,
    seconds: float | None,
    camera_format: str | None = None,
    open_browser: bool,
    gpu: str | None = None,
) -> None:
    import webbrowser

    from pictograph.local import Hub

    _check_runs_here(bundle)
    with Hub(home, client=_client_factory(None)) as hub:
        err_console.print(f"Opening {escape(bundle.name)}...", soft_wrap=True)
        session = hub.sessions.start(
            bundle.kind,
            bundle.name,
            source=source,
            confidence=confidence,
            max_rate=max_rate,
            seconds=seconds,
            camera_format=camera_format,
            gpu=gpu,
        )
        for proof in session.proofs:
            _say_proof(proof)
        if session.run is not None:
            _say_run(session.run)
        session.subscribe(lambda line: _say_run(line) if line.get("type") == "run" else None)
        # the link printed carries the token (this terminal's own); the browser opened is given a one-time code: every
        # user of the device can read a browser's command line
        err_console.print(
            f"Pictograph local: {hub.page_url(bundle.kind, bundle.name)} (Ctrl-C to stop).",
            soft_wrap=True,
            highlight=False,
        )
        if open_browser:
            with contextlib.suppress(Exception):
                webbrowser.open(hub.open_url(bundle.kind, bundle.name))
        interrupted = False
        try:
            while session.alive:
                time.sleep(0.25)
        except KeyboardInterrupt:
            interrupted = True
        err_console.print("[dim]Ending...[/dim]")
        if interrupted:
            return
        # the engine ended by itself: a crash, or a run that failed, is the command's failure (a service manager that
        # starts a failed deployment again reads it from the exit code)
        session.process.wait_ended(5.0)
        code = session.process.returncode
        said = [x for x in (session.run,) if x is not None]
        if session.error:
            said.insert(0, {"type": "error", "message": session.error})
        failed = bool(said) and (
            said[-1].get("state") == "failed" or said[0].get("type") == "error"
        )
        if code not in (0, None) or failed:
            raise _engine_failed(said, code, session.process.stderr_tail())


def _run(
    kind: str,
    name: str,
    *,
    source: str | None,
    headless: bool,
    frames: bool,
    confidence: float | None,
    max_rate: float | None,
    seconds: float | None,
    camera_format: str | None = None,
    open_browser: bool,
    gpu: str | None = None,
) -> None:
    from pictograph.local._workflows import to_run

    home = _home()
    _refuse_if_service(home, kind, name)
    if frames and not headless:
        raise typer.BadParameter(
            "--frames prints each frame's message with --headless.", param_hint="--frames"
        )
    bundle = to_run(home, kind, name, prepare=lambda version: _prepare(version, home))
    chosen = _run_source(bundle, source, required=headless)
    if headless and chosen is not None:
        _headless(
            bundle,
            home,
            source=chosen,
            frames=frames,
            confidence=confidence,
            max_rate=max_rate,
            seconds=seconds,
            camera_format=camera_format,
            gpu=gpu,
        )
        return
    _with_ui(
        bundle,
        home,
        source=chosen,
        confidence=confidence,
        max_rate=max_rate,
        seconds=seconds,
        camera_format=camera_format,
        open_browser=open_browser,
        gpu=gpu,
    )


_RUN_HELP = (
    "Run a {kind} here, offline: the local UI opens at the run (Ctrl-C to stop), or --headless prints the engine's "
    "lines - each second's stats, with --frames each frame's message - as JSON."
)


@deployments_app.command("run", help=_RUN_HELP.format(kind="deployment"))
def run_deployment(
    name: Annotated[str, typer.Argument(help="The deployment's local name.")],
    source: Annotated[str | None, _source_option()] = None,
    headless: Annotated[
        bool, typer.Option("--headless", help="No UI: the engine's lines on stdout.")
    ] = False,
    frames: Annotated[
        bool, typer.Option("--frames", help="With --headless: each frame's message.")
    ] = False,
    confidence: Annotated[
        float | None,
        typer.Option(
            "--confidence",
            min=0.0,
            max=1.0,
            help="Every model's confidence. Default: each model's own.",
        ),
    ] = None,
    max_rate: Annotated[
        float | None,
        typer.Option(
            "--max-rate",
            min=0.1,
            help="At most N results per second. Default: the device's whole rate.",
        ),
    ] = None,
    seconds: Annotated[
        float | None, typer.Option("--seconds", min=0.1, help="End after N seconds.")
    ] = None,
    camera_format: Annotated[str | None, _camera_format_option()] = None,
    gpu: Annotated[str | None, _gpu_option()] = None,
    no_open: Annotated[bool, typer.Option("--no-open", help="Do not open the browser.")] = False,
) -> None:
    _run(
        "deployment",
        name,
        source=source,
        headless=headless,
        frames=frames,
        confidence=confidence,
        max_rate=max_rate,
        seconds=seconds,
        camera_format=camera_format,
        open_browser=not no_open,
        gpu=gpu,
    )


@workflows_app.command(
    "run",
    help=_RUN_HELP.format(kind="workflow")
    + " The engine refuses what cannot run yet, and says why.",
)
def run_workflow(
    name: Annotated[str, typer.Argument(help="The workflow's local name.")],
    source: Annotated[str | None, _source_option()] = None,
    headless: Annotated[
        bool, typer.Option("--headless", help="No UI: the engine's lines on stdout.")
    ] = False,
    frames: Annotated[
        bool, typer.Option("--frames", help="With --headless: each frame's message.")
    ] = False,
    confidence: Annotated[
        float | None,
        typer.Option(
            "--confidence",
            min=0.0,
            max=1.0,
            help="Every model's confidence. Default: each model's own.",
        ),
    ] = None,
    max_rate: Annotated[
        float | None,
        typer.Option(
            "--max-rate",
            min=0.1,
            help="At most N results per second. Default: the device's whole rate.",
        ),
    ] = None,
    seconds: Annotated[
        float | None, typer.Option("--seconds", min=0.1, help="End after N seconds.")
    ] = None,
    camera_format: Annotated[str | None, _camera_format_option()] = None,
    gpu: Annotated[str | None, _gpu_option()] = None,
    no_open: Annotated[bool, typer.Option("--no-open", help="Do not open the browser.")] = False,
) -> None:
    _run(
        "workflow",
        name,
        source=source,
        headless=headless,
        frames=frames,
        confidence=confidence,
        max_rate=max_rate,
        seconds=seconds,
        camera_format=camera_format,
        open_browser=not no_open,
        gpu=gpu,
    )


# ------------------------------------------------------------------------------------------------------- logs


def _logs(
    kind: str,
    name: str,
    *,
    run: str | None,
    live: bool,
    kinds: list[str] | None,
    classes: list[str] | None,
    min_confidence: float | None,
    every: int | None,
    since: str | None,
    until: str | None,
    limit: int | None,
    json_output: bool,
) -> None:
    from pictograph.local._records import follow_records, iter_records, query_of
    from pictograph.local._store import STALE_S, quiet_s
    from pictograph.models.live_log import LogRecord

    home = _home()
    bundle = home.bundle(kind, name)
    if live and run is None:
        # a run that never ended but has written nothing for STALE_S lost its engine (killed outright): never followed
        running = [f for f in home.runs(kind, bundle.name) if not f.ended and quiet_s(f) < STALE_S]
        if not running:
            raise CliError(
                f"No run of {bundle.name} is going: start one with `pictograph local {kind}s run "
                f"{_quoted(bundle.name)}`.",
                exit_code=ExitCode.NOT_FOUND,
                code="nothing_running",
            )
        folder = running[0]
    else:
        folder = home.run(kind, bundle.name, run)
    if live and folder.ended and since is None:
        raise CliError(
            f"Run {folder.id} has ended: read the log without --live.",
            exit_code=ExitCode.INVALID,
            code="run_ended",
        )
    split = _live_log._list
    q = query_of(
        kinds=split(kinds),
        classes=split(classes),
        min_confidence=min_confidence,
        every=every,
        since=since,
        until=until,
        limit=100,
    )
    ctx = bundle.context()
    records = (
        follow_records(
            folder,
            q,
            ctx,
            sleep=time.sleep,
            from_start=since is not None,
            # its engine gone (killed outright, so no summary ends it): the follower stops
            stop=lambda: quiet_s(folder) >= STALE_S,
        )
        if live
        else iter_records(folder, q, ctx)
    )
    stream = (LogRecord.model_validate(r) for r in records)
    _live_log.show(
        stream,
        title=f"Log of {bundle.name}, run {folder.id}",
        json_output=json_output,
        limit=limit,
        download=None,
        live=live,
    )


_LOGS_HELP = (
    "The log of a {kind}'s runs, in the cloud log's record shape (as `pictograph deployments logs` prints): the newest "
    "run unless --run names one. --live prints each record as it is written, until the run ends or Ctrl-C."
)


def _log_option(which: str) -> Any:
    """A fresh `logs` option for each command, named as the cloud's `deployments logs` names it."""
    if which == "run":
        return typer.Option("--run", help="The run, by id. Default: the newest.")
    if which == "live":
        return typer.Option(
            "--live",
            "--follow",
            "-f",
            help="A live connection: each record as it is written, until the run ends or Ctrl-C (with --since, "
            "the records from then first). -f and --follow are aliases.",
        )
    if which == "kind":
        return typer.Option(
            "--kind",
            help="Only this kind: frame, event, capture, stats or status (repeatable, or comma-separated).",
        )
    if which == "class":
        return typer.Option(
            "--class",
            help="Only records with an annotation of this class (repeatable, or comma-separated).",
        )
    if which == "min_confidence":
        return typer.Option("--min-confidence", min=0.0, max=1.0, help=_live_log.CONFIDENCE_HELP)
    if which == "every":
        return typer.Option("--every", min=1, help=_live_log.EVERY_HELP)
    if which == "since":
        return typer.Option(
            "--since", help="Where to start: a duration ago (30s, 10m) or an ISO 8601 time."
        )
    if which == "until":
        return typer.Option("--until", help="Where to end (--since's forms).")
    if which == "limit":
        return typer.Option("--limit", "-n", min=0, help=_live_log.LIMIT_HELP)
    return typer.Option("--json", help=_live_log.JSON_HELP)


@deployments_app.command("logs", help=_LOGS_HELP.format(kind="deployment"))
def logs_deployment(
    name: Annotated[str, typer.Argument(help="The deployment's local name.")],
    run: Annotated[str | None, _log_option("run")] = None,
    live: Annotated[bool, _log_option("live")] = False,
    kinds: Annotated[list[str] | None, _log_option("kind")] = None,
    classes: Annotated[list[str] | None, _log_option("class")] = None,
    min_confidence: Annotated[float | None, _log_option("min_confidence")] = None,
    every: Annotated[int | None, _log_option("every")] = None,
    since: Annotated[str | None, _log_option("since")] = None,
    until: Annotated[str | None, _log_option("until")] = None,
    limit: Annotated[int | None, _log_option("limit")] = None,
    json_output: Annotated[bool, _log_option("json")] = False,
) -> None:
    _logs(
        "deployment",
        name,
        run=run,
        live=live,
        kinds=kinds,
        classes=classes,
        min_confidence=min_confidence,
        every=every,
        since=since,
        until=until,
        limit=limit,
        json_output=json_output,
    )


@workflows_app.command("logs", help=_LOGS_HELP.format(kind="workflow"))
def logs_workflow(
    name: Annotated[str, typer.Argument(help="The workflow's local name.")],
    run: Annotated[str | None, _log_option("run")] = None,
    live: Annotated[bool, _log_option("live")] = False,
    kinds: Annotated[list[str] | None, _log_option("kind")] = None,
    classes: Annotated[list[str] | None, _log_option("class")] = None,
    min_confidence: Annotated[float | None, _log_option("min_confidence")] = None,
    every: Annotated[int | None, _log_option("every")] = None,
    since: Annotated[str | None, _log_option("since")] = None,
    until: Annotated[str | None, _log_option("until")] = None,
    limit: Annotated[int | None, _log_option("limit")] = None,
    json_output: Annotated[bool, _log_option("json")] = False,
) -> None:
    _logs(
        "workflow",
        name,
        run=run,
        live=live,
        kinds=kinds,
        classes=classes,
        min_confidence=min_confidence,
        every=every,
        since=since,
        until=until,
        limit=limit,
        json_output=json_output,
    )


# ------------------------------------------------------------------------------------------------------- ui / bench / doctor


@app.command("ui", help="The local UI alone: every local deployment and workflow, until Ctrl-C.")
def ui(
    port: Annotated[
        int | None,
        typer.Option(
            "--port", min=1, max=65535, help="The local UI's port. Default: 8370, else a free one."
        ),
    ] = None,
    no_open: Annotated[bool, typer.Option("--no-open", help="Do not open the browser.")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key", hidden=True)] = None,
) -> None:
    import webbrowser

    from pictograph.local import Hub

    if api_key is not None:
        # the UI runs for hours, and every user of this device can read a running program's words: its key comes from
        # the environment or `pictograph login`, never its command line (the pre-release review's L1)
        err_console.print(
            "`pictograph local ui` takes no key on the command line (every user of this device can read a running "
            "program's arguments): set PICTOGRAPH_API_KEY, or run `pictograph login`.",
            soft_wrap=True,
            highlight=False,
        )
        raise typer.Exit(2)
    with Hub(_home(), port=port, client=_client_factory(None)) as hub:
        hub.keep_ready()
        # the link printed carries the token (this terminal's own); the browser opened is given a one-time code that the
        # page exchanges for it: every user of the device can read a browser's command line
        err_console.print(
            f"Pictograph local: {hub.link} (Ctrl-C to stop).", soft_wrap=True, highlight=False
        )
        if not no_open:
            with contextlib.suppress(Exception):
                webbrowser.open(hub.open_url())
        stop = threading.Event()
        with contextlib.suppress(KeyboardInterrupt):
            while not stop.wait(0.5):
                pass
        err_console.print("[dim]Ending...[/dim]")


def _bench(
    kind: str, name: str, *, source: str | None, seconds: float, file_rate: float, json_output: bool
) -> None:
    from pictograph.local._bundle import is_file_source
    from pictograph.local._engine import EngineProcess, engine_command, run_args

    home = _home()
    bundle = _bundle(home, kind, name)
    chosen = _run_source(bundle, source, required=True)
    if not is_file_source(chosen):
        raise CliError(
            "A bench reads a video file: name one with --source.",
            exit_code=ExitCode.INVALID,
            code="not_a_file",
        )
    engine = _check_runs_here(bundle)
    scratch = Path(tempfile.mkdtemp(prefix="pictograph-local-bench-"))
    said: list[dict[str, Any]] = []
    stats: dict[str, Any] | None = None
    held = _take_lease(bundle, f"a bench of {bundle.name}")
    try:
        args = run_args(
            bundle.dir,
            source=chosen,
            headless=True,
            seconds=seconds,
            file_rate=file_rate,
            log_dir=scratch,
            settings="none",  # a measure of the model: never a deployment's own cap or confidence
        )
        command = engine_command(
            engine,
            args,
            accelerator=bundle.accelerator,
            bundle_dir=bundle.dir,
            log_dir=scratch,
            source=chosen,
            offline=home.offline,
            device_dir=home.device_dir,
        )
        process = EngineProcess(command.program, command.args, env=command.env)
        err_console.print(f"Measuring {escape(bundle.name)} for {seconds:g} s...", soft_wrap=True)
        try:
            for line in process.lines():
                if line.get("type") == "run_stats":
                    stats = line
                elif line.get("type") in ("run", "error"):
                    said.append(line)
                elif line.get("type") == "proof":
                    _say_proof(line)
        except KeyboardInterrupt:
            process.close_stdin()
        code = process.end(grace=10.0)
    finally:
        _release_lease(held)
        shutil.rmtree(scratch, ignore_errors=True)
    ended = next(
        (x for x in reversed(said) if x.get("type") == "run" and x.get("state") == "ended"), None
    )
    if ended is None or code not in (0, None):
        raise _engine_failed(said, code, process.stderr_tail())
    summary = _dict(ended.get("summary"))
    latency = _dict(summary.get("latency_ms"))
    result = {
        "kind": bundle.kind,
        "name": bundle.name,
        "source": _shown(chosen),
        "frames": summary.get("frames"),
        "seconds": summary.get("seconds"),
        "results_per_second": summary.get("results_per_second"),
        "latency_ms": latency,
        "times_ms": (stats or {}).get("times_ms"),
        "engine": summary.get("engine"),
        "models": summary.get("models"),
    }
    if json_output:
        print_json(result)
        return
    rate = float(summary.get("results_per_second") or 0)
    print_table(
        [
            {
                "results/s": f"{rate:.1f}",
                "frames": summary.get("frames"),
                "seconds": f"{float(summary.get('seconds') or 0):.1f}",
                "p50 ms": latency.get("p50"),
                "p90 ms": latency.get("p90"),
                "p99 ms": latency.get("p99"),
                "max ms": latency.get("max"),
            }
        ],
        title=f"{bundle.name} on {Path(str(chosen)).name}",
    )


_BENCH_HELP = (
    "Measure a {kind}'s throughput on a video file at the device's whole rate, headless (saved settings set aside): "
    "prints the results per second and the capture-to-result latency."
)


def _bench_option(which: str) -> Any:
    if which == "source":
        return typer.Option(
            "--source", "-s", help="A video file. Default: the saved source, when a file."
        )
    if which == "seconds":
        return typer.Option("--seconds", min=1.0, help="How many seconds to run.")
    if which == "file_rate":
        return typer.Option(
            "--file-rate",
            min=1.0,
            help="The file's frames a second (high: the device's whole rate).",
        )
    return typer.Option("--json", help=JSON_HELP)


@deployments_app.command("bench", help=_BENCH_HELP.format(kind="deployment"))
def bench_deployment(
    name: Annotated[str, typer.Argument(help="The deployment's local name.")],
    source: Annotated[str | None, _bench_option("source")] = None,
    seconds: Annotated[float, _bench_option("seconds")] = 10.0,
    file_rate: Annotated[float, _bench_option("file_rate")] = 1000.0,
    json_output: Annotated[bool, _bench_option("json")] = False,
) -> None:
    _bench(
        "deployment",
        name,
        source=source,
        seconds=seconds,
        file_rate=file_rate,
        json_output=json_output,
    )


@workflows_app.command("bench", help=_BENCH_HELP.format(kind="workflow"))
def bench_workflow(
    name: Annotated[str, typer.Argument(help="The workflow's local name.")],
    source: Annotated[str | None, _bench_option("source")] = None,
    seconds: Annotated[float, _bench_option("seconds")] = 10.0,
    file_rate: Annotated[float, _bench_option("file_rate")] = 1000.0,
    json_output: Annotated[bool, _bench_option("json")] = False,
) -> None:
    _bench(
        "workflow",
        name,
        source=source,
        seconds=seconds,
        file_rate=file_rate,
        json_output=json_output,
    )


@deployments_app.command(
    "delete", help="Delete one or more local deployments and their runs' logs."
)
def delete_deployment(
    names: Annotated[list[str], typer.Argument(help="The deployments' local names.")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation prompt.")] = False,
    keep_logs: Annotated[bool, typer.Option("--keep-logs", help="Keep the runs' logs.")] = False,
) -> None:
    _delete("deployment", names, yes=yes, keep_logs=keep_logs)


@workflows_app.command("delete", help="Delete one or more local workflows and their runs' logs.")
def delete_workflow(
    names: Annotated[list[str], typer.Argument(help="The workflows' local names.")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation prompt.")] = False,
    keep_logs: Annotated[bool, typer.Option("--keep-logs", help="Keep the runs' logs.")] = False,
) -> None:
    _delete("workflow", names, yes=yes, keep_logs=keep_logs)


@app.command(
    "cameras",
    help="This device's cameras: the index `--source camera:N` names, each camera's formats, and whether this "
    "terminal may use them (asked, never opened).",
)
def cameras(json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False) -> None:
    from pictograph.local._doctor import device
    from pictograph.local._engine import cameras as engine_cameras, find_engine, v4l2_cameras

    # on a Mac the engine says (one that cannot run it says why: never another device's list, found empty)
    found = engine_cameras(find_engine()) if device().get("system") == "macOS" else v4l2_cameras()
    listed = found.get("cameras") or []
    if json_output:
        print_json(found)
        return
    rows = [
        {
            "source": "camera" if c.get("index") == 0 else f"camera:{c.get('index')}",
            "name": c.get("name"),
            "formats": ", ".join(str(f) for f in (c.get("formats") or [])[-4:]) or None,
        }
        for c in listed
    ]
    print_table(rows, title=f"Cameras ({len(rows)})", no_wrap=("source",))
    access = found.get("access")
    if access == "not_determined":
        err_console.print(
            "macOS asks whether this terminal may use the camera the first time a run opens one: answer Allow.",
            soft_wrap=True,
        )
    elif access not in (None, "authorized"):
        err_console.print(
            f"[yellow]Camera access is {escape(str(access))}[/yellow]: allow this terminal in System Settings > "
            "Privacy & Security > Camera.",
            soft_wrap=True,
        )


# ------------------------------------------------------------------------------------------------------- this device

device_app = command_group(no_args_is_help=True)
app.add_typer(
    device_app,
    name="device",
    help="This device's license, needed for outputs and heartbeats (first 10 devices free, $9.99 a month for "
    "each additional device): enroll, status, remove.",
)


def _enrolled_here(home: LocalHome) -> bool:
    from pictograph.local import _device

    return (home.device_dir / _device.DEVICE_FILE).exists()


def _device_named(device: dict[str, Any] | None) -> str:
    device = device or {}
    return f'"{escape(str(device.get("name") or "-"))}" ({escape(str(device.get("id") or "-"))})'


def _say_service_restart(home: LocalHome) -> None:
    """Services started before now hold the license (or none) they started with: said with the command that starts them
    again."""
    names = [str(r.get("name") or r.get("id")) for r in _services(home).records()]
    if names:
        err_console.print(
            f"{escape(', '.join(names))} run{'s' if len(names) == 1 else ''} as a service and take{'s' if len(names) == 1 else ''} "
            "this device's license at the next start: `pictograph local restart` starts the "
            f"service{'' if len(names) == 1 else 's'} again now.",
            soft_wrap=True,
            highlight=False,
        )


@device_app.command(
    "enroll",
    help="Enroll this device in your API key's organization (an admin's key: a device is billed - first 10 devices "
    "free, $9.99 a month for each additional device). You are asked first when the device costs money. The license "
    "lets runs here send outputs and heartbeats, and the engines heartbeat to the platform while connected. Enrolling "
    "again gives this device a new token and license.",
)
def device_enroll(
    name: Annotated[
        str | None,
        typer.Option("--name", help="Name for this device. Default: the host name."),
    ] = None,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Accept what this device costs without being asked.")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    from pictograph.cli._client import get_client
    from pictograph.exceptions import PaymentRequiredError
    from pictograph.local import _device

    home = _home()
    # offline, nothing is asked of the platform (and no key is looked for): said before anything else
    home.require_connected("Enrolling this device")
    client = get_client(api_key)
    try:
        done = _device.enroll(client, home, name=name, accept_charge=yes)
    except PaymentRequiredError as e:
        # a device that costs money: a person is asked, and only a person (a script, an agent and --json are refused
        # with the price, and say --yes)
        if e.code != _device.CHARGE_CODE or json_output or not sys.stdin.isatty():
            raise
        typer.confirm(f"{e.message} Enroll this device?", default=False, abort=True)
        done = _device.enroll(client, home, name=name, accept_charge=True)
    if json_output:
        print_json(done)
    else:
        console.print(
            f"{'Enrolled this device again' if done['again'] else 'Enrolled this device'} as "
            f"{_device_named(done['device'])}: the token and license are kept in {escape(done['folder'])}, this "
            "user's alone.",
            soft_wrap=True,
            highlight=False,
        )
        costs = _device.BILLING_WORDS.get(str(done["billing"]))
        if costs is not None:
            console.print(costs, soft_wrap=True, highlight=False)
        if done["state"] == "active":
            console.print(
                "The license holds: runs here send outputs and heartbeats, and while connected the engines heartbeat "
                "to the platform (a run going now takes the license at the next run or settings change).",
                soft_wrap=True,
                highlight=False,
            )
        _say_service_restart(home)
    if done["state"] != "active":
        raise CliError(
            f"This device was enrolled, but the license does not hold here: {done['words']}",
            exit_code=ExitCode.FAILED,
            code="license_invalid",
            details={"state": done["state"], "why": done["why"]},
        )


@device_app.command(
    "status",
    help="Check this device's license here (offline too: the signature, this device's own key, the status), and "
    "first with the platform when connected with an API key.",
)
def device_status(
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    from pictograph.cli._client import get_client
    from pictograph.local import _device

    home = _home()
    client: Client | None = None
    no_key: str | None = None
    if not home.offline and _enrolled_here(home):
        try:
            client = get_client(api_key)
        except CliError as e:
            no_key = f"{e.message.rstrip('.')}: checked on this device alone"
    found = _device.status(home, client=client, no_key=no_key)
    if json_output:
        print_json(found)
        return
    if not found["enrolled"]:
        console.print(
            f"This device is not enrolled. {escape(found['words'] or '')}",
            soft_wrap=True,
            highlight=False,
        )
        return
    status = found.get("status") or {}
    checked = (
        f" (checked {escape(str(status.get('checked_at')))}, by {escape(str(status.get('by')))})"
        if status.get("checked_at")
        else ""
    )
    if found["state"] == "active":
        console.print(
            f"This device is {_device_named(found['device'])}: the license holds{checked}. Runs here send "
            "outputs and heartbeats.",
            soft_wrap=True,
            highlight=False,
        )
    else:
        console.print(
            f"This device is {_device_named(found['device'])}: {escape(found['words'] or '')}",
            soft_wrap=True,
            highlight=False,
        )
    platform = found.get("platform") or {}
    if platform.get("last_seen_at"):
        console.print(
            f"The platform last heard from this device at {escape(str(platform['last_seen_at']))} ({escape(str(platform.get('state')))}).",
            soft_wrap=True,
            highlight=False,
        )
    if found.get("refresh_error"):
        err_console.print(
            f"[dim]Not asked of the platform: {escape(str(found['refresh_error']))}.[/dim]",
            soft_wrap=True,
        )


@device_app.command(
    "remove",
    help="Remove this device from the organization (an admin's key): the license ends - each engine running here stops "
    "outputs and heartbeats at the next heartbeat, within a minute - and the token and license are deleted here.",
)
def device_remove(
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation prompt.")] = False,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    from pictograph.cli._client import get_client
    from pictograph.local import _device

    home = _home()
    home.require_connected("Removing this device")
    device = _device.read_device(home.device_dir)
    if device is None:
        raise CliError(
            "This device is not enrolled.",
            exit_code=ExitCode.NOT_FOUND,
            code="not_enrolled",
            fix="`pictograph local device enroll` enrolls this device.",
        )
    if not yes:
        if json_output or not sys.stdin.isatty():
            raise CliError(
                "This removes the device from the organization and ends the license: add --yes.",
                exit_code=ExitCode.INVALID,
                code="confirm_required",
            )
        typer.confirm(
            f"Remove this device ({device.get('name')}) from the organization? Outputs and heartbeats stop.",
            abort=True,
        )
    done = _device.remove(get_client(api_key), home)
    if json_output:
        print_json(done)
        return
    console.print(
        f"Removed this device, {_device_named(done['device'])}, from the organization: the license ended. Each engine "
        "running here stops outputs and heartbeats at the next heartbeat, within a minute.",
        soft_wrap=True,
        highlight=False,
    )


@app.command(
    "doctor",
    help="What this device can run: the chip, the engine, camera access, disk, the mode, an API key. --bundle FILE "
    "writes everything support needs into one .tar.gz - never a key, a token or a secret's value.",
)
def doctor(
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
    bundle: Annotated[
        Path | None,
        typer.Option(
            "--bundle",
            help="Write a support bundle here (.tar.gz): doctor's checks, versions, OS, GPU and driver, each service, "
            "each bundle's settings (redacted), last errors and the tail of the log.",
        ),
    ] = None,
) -> None:
    from pictograph.local._doctor import checks

    def key() -> str | None:
        from pictograph.cli._config import resolve_api_key

        try:
            return resolve_api_key(None) or None
        except Exception:
            return None

    home = _home()
    found = checks(home.root, api_key=lambda: bool(key()))
    failed = any(c["status"] == "fail" for c in found)
    if bundle is not None:
        from pictograph.local._support import support_bundle

        wrote = support_bundle(
            home,
            bundle,
            doctor={"ok": not failed, "home": str(home.root), "checks": found},
            api_key=key,
        )
        if json_output:
            print_json(wrote)
        else:
            console.print(
                f"Wrote {escape(wrote['output'])} ({_bytes_words(wrote['bytes'])}; {len(wrote['bundles'])} "
                "bundle(s)): send the file to support. No API key, token or secret value is inside.",
                soft_wrap=True,
                highlight=False,
            )
        return
    if json_output:
        print_json({"ok": not failed, "home": str(home.root), "checks": found})
    else:
        print_table(
            [
                {**c, "detail": " \u00b7 ".join(str(x) for x in (c["detail"], c.get("path")) if x)}
                for c in found
            ],
            columns=["check", "status", "detail"],
            title="Pictograph local",
            no_wrap=("check",),
        )
    if failed:
        raise typer.Exit(int(ExitCode.FAILED))


MODE_WORDS = {
    "offline": "Offline: nothing leaves this device, and only the models already here run.",
    "connected": "Connected: pulls, refreshes and your organization's registry reach the platform when you ask; runs "
    "stay on this device.",
}


@app.command(
    "restart",
    help="Start every service of this device again on this SDK's engine. On Linux, do so after an upgrade: a service "
    "keeps the engine image of the last start. On a Mac, a service takes a new engine at the next start anyway. A "
    "service at boot asks an administrator's password once.",
)
def restart(json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False) -> None:
    from pictograph.local._service import restart_services

    home = _home()
    restarted = restart_services(home, services=_services(home))
    failed = [f for f in restarted if f["state"] != "restarted"]
    if json_output:
        print_json({"services": restarted})
    elif not restarted:
        console.print("No service runs on this device.", soft_wrap=True, highlight=False)
    for found in [] if json_output else restarted:
        kind, name = escape(str(found["kind"])), escape(str(found["name"]))
        if found["state"] == "restarted":
            console.print(
                f"{name} ({kind}): started again on this SDK's engine.",
                soft_wrap=True,
                highlight=False,
            )
        else:
            err_console.print(
                f"{name} ({kind}) did not start again: {escape(str(found['error']))}",
                soft_wrap=True,
                highlight=False,
            )
    if failed:
        raise CliError(
            f"{len(failed)} of {len(restarted)} services did not start again.",
            exit_code=ExitCode.FAILED,
            code="restart_failed",
        )


@app.command(
    "uninstall",
    help="Take Pictograph local off this device: every service stopped and removed, the Linux + CUDA engine's images "
    "and plans volume, and (without --keep-data) the local home: the deployments, workflows, logs and settings. "
    "The Python package stays: `pip uninstall pictograph` removes the package.",
)
def uninstall(
    keep_data: Annotated[
        bool,
        typer.Option(
            "--keep-data", help="Keep the local home (deployments, workflows, logs, settings)."
        ),
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", help="Remove the local home without asking.")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    from pictograph.local import _device
    from pictograph.local._errors import LocalInputError
    from pictograph.local._uninstall import check_removable, uninstall as take_off

    home = _home()
    # an enrolled device's license goes with the home, and the device stays enrolled (and counted) in its organization:
    # said before it is asked and after it is done, never found out on an invoice
    try:
        enrolled = _device.read_device(home.device_dir) if not keep_data else None
    except LocalInputError:  # a device file that cannot be read keeps no enrollment this could name
        enrolled = None
    stays = (
        f" This device stays enrolled in its organization as {_device_named(enrolled)} - the license goes with the "
        "home: `pictograph local device remove` first ends both."
        if enrolled
        else ""
    )
    if not keep_data and not yes and home.root.exists():
        check_removable(home.root)  # a folder that is no home is said before anything is asked
        captured = sum(_captured(b) for k in ("deployment", "workflow") for b in home.bundles(k))
        frames = (
            f", and {captured:,} captured frame{'' if captured == 1 else 's'}" if captured else ""
        )
        kept = f"model, deployment, workflow and log{frames}"
        if json_output or not sys.stdin.isatty():
            raise CliError(
                f"This removes every {kept} kept in {home.root}: add --yes, or --keep-data to keep them.{stays}",
                exit_code=ExitCode.INVALID,
                code="confirm_required",
            )
        typer.confirm(f"Remove every {kept} kept in {home.root}?{stays}", abort=True)
    done = take_off(home, keep_data=keep_data, services=_services(home))
    gone_enrolled = _device.shown(enrolled) if enrolled and done["home"] else None
    if json_output:
        print_json({**done, "still_enrolled": gone_enrolled})
        return
    if gone_enrolled:
        err_console.print(
            f"This device is still enrolled in its organization as {_device_named(gone_enrolled)}, and counted, until "
            "an admin removes this device there: the license, kept in the home, is gone.",
            soft_wrap=True,
            highlight=False,
        )
    for service in done["services"]:
        console.print(
            f"{escape(service['name'])}'s service ({escape(service['kind'])}) is stopped and removed.",
            soft_wrap=True,
            highlight=False,
        )
    if done["images"]:
        console.print(f"The engine's images are removed ({len(done['images'])}).", soft_wrap=True)
    if done["home"]:
        console.print(f"{escape(done['home'])} is removed.", soft_wrap=True, highlight=False)
    elif keep_data:
        console.print(f"{escape(str(home.root))} is kept.", soft_wrap=True, highlight=False)
    console.print(
        "Pictograph local is off this device. The Python package stays: `pip uninstall pictograph` removes the "
        "package (on a Mac, with `pictograph-local-engine`).",
        soft_wrap=True,
        highlight=False,
    )


@app.command(
    "mode",
    help="Show or set the mode, offline or connected. Offline (air-gapped): nothing leaves this device and only the "
    "models here run. Connected: pull and refresh from your organization when you ask.",
)
def mode(
    value: Annotated[
        str | None,
        typer.Argument(
            help="offline or connected. Without a value: the mode now.", show_default=False
        ),
    ] = None,
    json_output: Annotated[bool, typer.Option("--json", help=JSON_HELP)] = False,
) -> None:
    from pictograph.local._service import restart_services

    home = _home()
    restarted: list[dict[str, Any]] = []
    if value is not None:
        was = home.mode()
        home.set_mode(value.strip().lower())
        if home.mode() != was:
            # each service's engine learns the mode as it starts (its unit carries it)
            restarted = restart_services(home, services=_services(home))
    now, locked = home.mode(), home.mode_lock()
    if json_output:
        print_json({"mode": now, "locked": locked is not None, "services": restarted})
        return
    console.print(MODE_WORDS[now], soft_wrap=True, highlight=False)
    if locked is not None:
        console.print(f"[dim]Held {locked} by PICTOGRAPH_LOCAL_MODE.[/dim]", soft_wrap=True)
    for found in restarted:
        if found["state"] == "restarted":
            err_console.print(
                f"The {escape(found['kind'])} {escape(found['name'])}'s service was started again {now}.",
                soft_wrap=True,
                highlight=False,
            )
        else:
            err_console.print(
                f"[yellow]{escape(found['kind'])} {escape(found['name'])}'s service did not start {now}:[/yellow] "
                f"{escape(str(found['error']))}",
                soft_wrap=True,
                highlight=False,
            )
