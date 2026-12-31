"""``pictograph images {list,upload,bulk-upload,get,download,delete,tag,...}``.

Bulk changes over a selection of images - ``move``, ``copy``, ``set-status``,
``archive``, ``restore`` - take the selection described in
:mod:`pictograph.cli._selection` (ids, a file of ids, filters, or ``--all``).
"""

from __future__ import annotations

import csv
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

import typer
from rich.markup import escape

from pictograph.cli import _selection as sel
from pictograph.cli._client import get_client
from pictograph.cli._errors import CliError, ExitCode, command_group
from pictograph.cli._format import err_console, print_json
from pictograph.resources._resolve import IMAGE_PATH_HELP, looks_like_id

if TYPE_CHECKING:
    from pictograph.models.batch import BatchResult, CopyResult, DuplicateHandling
    from pictograph.models.image import Image, ImageSplit, ImageStatus
    from pictograph.resources.images import CaptionReplace

app = command_group(no_args_is_help=True)

#: Where an image's labels live, said once for every command that prints images.
LABELS_NOTE = (
    "An image's labels live in three places: the annotations (boxes, polygons, polylines, "
    "keypoints - annotation_count; pictograph annotations get), the tags (whole-image "
    "labels - tags; pictograph images tag) and the caption (the text in the image; pictograph "
    "images caption). Each image's path is the address the per-image commands take."
)


def _image_json(image: Image) -> dict[str, Any]:
    """An image as the CLI prints it: the API's fields, plus ``path`` - its address in the
    dataset, the string ``images get`` / ``annotations get`` take."""
    return {**image.model_dump(mode="json", exclude_none=True), "path": image.path}


@app.command(
    "list",
    help="List a dataset's images (filter by --directory / --status), newest first. " + LABELS_NOTE,
)
def list_images(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    directory: Annotated[
        str | None, typer.Option("--directory", "-f", help="Virtual directory, e.g. /train.")
    ] = None,
    status: Annotated[
        str | None,
        typer.Option("--status", "-s", help="Stage: new | annotate | review | complete."),
    ] = None,
    split: Annotated[
        str | None,
        typer.Option("--split", help="Dataset split: train | val | test."),
    ] = None,
    include_archived: Annotated[
        bool, typer.Option("--archived", help="Include archived (soft-deleted) images.")
    ] = False,
    min_confidence_lt: Annotated[
        float | None,
        typer.Option(
            "--min-confidence-lt",
            help="Active-learning: only images with model confidence below this (0..1).",
        ),
    ] = None,
    captioned: Annotated[
        bool | None,
        typer.Option(
            "--captioned/--not-captioned", help="Only images with a caption, or without one."
        ),
    ] = None,
    limit: Annotated[
        int, typer.Option("--limit", "-n", help="Max images to return (pages as needed).")
    ] = 100,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    project = client.datasets.get(dataset)
    imgs = client.images.iter(
        project.id,
        directory=directory,
        status=cast("ImageStatus | None", status),
        split=cast("ImageSplit | None", split),
        include_archived=include_archived,
        min_confidence_lt=min_confidence_lt,
        captioned=captioned,
        max_total=limit,
    ).all()
    print_json([_image_json(i) for i in imgs])


@app.command("upload", help="Upload a single image to a dataset.")
def upload_image(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    file_path: Annotated[Path, typer.Argument(help="Local image path.")],
    directory: Annotated[
        str, typer.Option("--directory", "-f", help="Virtual directory (e.g. /cars).")
    ] = "/",
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    project = client.datasets.get(dataset)
    image = client.images.upload(
        # already resolved above - a uuid short-circuits _resolve, so this
        # does not repeat the name lookup per file.
        dataset=project.id,
        file_path=file_path,
        directory=directory,
    )
    print_json(_image_json(image))


@app.command(
    "bulk-upload",
    help="Upload many images to one directory in two server round-trips. Each uploaded image is "
    "listed with the id (what images tag and the bulk commands take) and the path (what images "
    "get takes).",
)
def bulk_upload_images(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    files: Annotated[list[Path], typer.Argument(help="Local image paths (up to 500).")],
    directory: Annotated[
        str, typer.Option("--directory", "-f", help="Virtual directory (e.g. /cars).")
    ] = "/",
    no_embed: Annotated[
        bool,
        typer.Option(
            "--no-embed",
            help="Skip the SigLIP embedding / auto-tag pass; run `pictograph datasets embed` later.",
        ),
    ] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    project = client.datasets.get(dataset)
    result = client.images.bulk_upload(
        project.id, file_paths=files, directory=directory, embed=not no_embed
    )
    print_json(
        {
            # The dataset the ids belong to: an image copied into another dataset is a new
            # image with a new id, so these ids are this dataset's only.
            "dataset": project.name,
            "succeeded": [
                {
                    "filename": u.filename,
                    "id": u.id,
                    "path": u.path,
                    "directory_path": u.directory_path,
                    "image_url": u.image_url,
                }
                for u in result.succeeded
            ],
            "failed": [{"filename": f.filename, "error": f.error} for f in result.failed],
            "count": result.count,
        }
    )


@app.command(
    "upload-directory",
    help="Upload a local directory, recreating its subdirectory tree on the dataset.",
)
def upload_directory(
    dataset: Annotated[str, typer.Argument(help="Dataset name (created if missing).")],
    directory: Annotated[Path, typer.Argument(help="Local directory to walk (recursive).")],
    flat: Annotated[
        bool,
        typer.Option("--flat", help="Put every image at the dataset root instead."),
    ] = False,
    by_class: Annotated[
        bool,
        typer.Option(
            "--by-class",
            help="ImageFolder mode: use only the FIRST subdirectory level as the directory "
            "(cars/red/x.jpg -> /cars). Deeper nesting collapses.",
        ),
    ] = False,
    workers: Annotated[int, typer.Option("--workers", "-w", help="Concurrent uploads.")] = 8,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    """The CLI twin of the web app's "Add -> Directory".

    Default is full structure preservation: ``cars/red/0001.jpg`` lands in ``/cars/red``,
    and the same basename in two subdirectories stays two distinct images.
    """

    client = get_client(api_key)
    report = client.images.upload_from_directory(
        dataset,
        source_path=directory,
        organize_by_class=by_class,
        preserve_structure=not flat and not by_class,
        max_workers=workers,
    )
    print_json({**report.model_dump(mode="json"), "success": report.success})


@app.command("get", help="Fetch a single image's metadata. " + LABELS_NOTE)
def get_image(
    dataset: Annotated[str, typer.Argument(help="The dataset's name.")],
    image: Annotated[str, typer.Argument(help=IMAGE_PATH_HELP)],
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    found = client.images.get(dataset, image)
    print_json(_image_json(found))


@app.command("download", help="Download a single image to a local file.")
def download_image(
    dataset: Annotated[str, typer.Argument(help="The dataset's name.")],
    image: Annotated[
        str,
        typer.Argument(help=IMAGE_PATH_HELP),
    ],
    output: Annotated[Path, typer.Option("--output", "-o")],
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    output.parent.mkdir(parents=True, exist_ok=True)
    client.images.download(dataset, image, output_path=output)
    print_json({"dataset": dataset, "image": image, "output_path": str(output)})


@app.command(
    "download-bundle",
    help="Download an image's data bundle (image + depth map + annotations) as a zip.",
)
def download_image_bundle(
    dataset: Annotated[str, typer.Argument(help="The dataset's name.")],
    image: Annotated[
        str,
        typer.Argument(help=IMAGE_PATH_HELP),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Zip path. Defaults to ./<image-stem>.zip."),
    ] = None,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    # Default to the image's own stem in the CURRENT directory, which is what the
    # editor's "Image data" button produces - the two are meant to be equivalent,
    # so the no-flag invocation must land the same file.
    out = output or Path(f"{Path(image).stem or 'image'}.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    client.images.download_bundle(dataset, image, output_path=out)
    print_json({"dataset": dataset, "image": image, "output_path": str(out)})


@app.command(
    "delete",
    help="Archive an image (restorable), or delete it for good with --permanent.",
)
def delete_image(
    dataset: Annotated[str, typer.Argument(help="The dataset's name.")],
    image: Annotated[
        str,
        typer.Argument(help=IMAGE_PATH_HELP),
    ],
    permanent: Annotated[
        bool,
        typer.Option(
            "--permanent", help="Delete the image for good instead of archiving (admin role)."
        ),
    ] = False,
    archive: Annotated[
        bool,
        typer.Option("--archive", hidden=True, help="Archive the image (the default)."),
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Print the result as JSON.")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    if permanent and archive:
        raise typer.BadParameter("--permanent and --archive contradict each other.")
    archive = not permanent
    verb = "Archive" if archive else "Permanently delete"
    if not yes and not typer.confirm(f"{verb} image {image!r}?"):
        raise typer.Abort()
    client = get_client(api_key)
    client.images.delete(dataset, image, permanent=not archive)
    if json_output:
        print_json(
            {"dataset": dataset, "image": image, "archived": archive, "deleted": not archive}
        )
        return
    typer.echo(f"{'Archived' if archive else 'Deleted'} image {image!r}.")


@app.command(
    "tag",
    help="Add (or --remove) tags on images, by id. A tag labels the whole image and is stored "
    "in the image's tags, not the annotations. The app's Tags panel shows only the dataset's tag "
    "classes, so a tag with no tag class of that name is stored but not shown there - the command "
    "warns, and --create-class adds the missing tag classes first. Tag classes: pictograph "
    "classes list <dataset> --type tag. Not the auto-tags pictograph search tags finds.",
)
def tag_images(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    images: Annotated[
        list[str], typer.Argument(help="Image ids (pictograph images list prints them).")
    ],
    tag: Annotated[
        list[str] | None,
        typer.Option("--tag", "-t", help="Tag to apply (repeatable)."),
    ] = None,
    remove: Annotated[
        bool, typer.Option("--remove", help="Remove the given tags instead of adding.")
    ] = False,
    create_class: Annotated[
        bool,
        typer.Option(
            "--create-class",
            help="First add each tag that is not a tag class of the dataset as one (type tag), "
            "so the app's Tags panel shows the tag.",
        ),
    ] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    if not tag:
        raise typer.BadParameter("Provide at least one --tag.")
    if create_class and remove:
        raise typer.BadParameter(
            "adds tag classes for tags being added, so not with --remove.",
            param_hint="--create-class",
        )
    not_ids = [i for i in images if not looks_like_id(i)]
    if not_ids:
        raise typer.BadParameter(
            f"{not_ids[0]!r} is not an image id - pictograph images list prints each image's "
            "id (an image's path is for the per-image commands, such as images get).",
            param_hint="IMAGES",
        )
    client = get_client(api_key)
    result = client.images.bulk_tag(
        dataset, images, tags=tag, add=not remove, create_classes=create_class
    )
    failed = [sel.failure_row(f) for f in result.failed]
    print_json(
        {
            "processed": result.processed,
            "tags": result.tags,
            "added": result.added,
            "failed": failed,
            "not_tag_classes": result.not_tag_classes,
            "classes_created": result.classes_created,
        }
    )
    if result.not_tag_classes:
        names = ", ".join(repr(t) for t in result.not_tag_classes)
        many = len(result.not_tag_classes) > 1
        err_console.print(
            f"[yellow]warning: {escape(names)} {'are not tag classes' if many else 'is not a tag class'}"
            f" of {escape(dataset)}: the images have {'these tags' if many else 'the tag'}, but the "
            f"app's Tags panel does not show {'them' if many else 'it'}. Add the tag "
            f"{'classes' if many else 'class'} with --create-class, or pictograph classes add "
            f"{escape(shlex.quote(dataset))} <name> --type tag.[/yellow]",
            soft_wrap=True,
        )
    if failed:
        raise CliError(
            f"{len(failed)} of {len(set(images))} image(s) were not "
            f"{'untagged' if remove else 'tagged'} - each is listed under `failed` with the "
            "reason.",
            exit_code=ExitCode.FAILED,
            code="some_images_failed",
            details={"failed": len(failed)},
        )


def _captions_in(path: Path) -> dict[str, str | None]:
    """``{image path: text}`` of a CSV whose header names an image column and a caption one. A
    row with no text is passed over: a caption is cleared with ``--clear``, never by a blank."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        columns = {(c or "").strip().lower(): c for c in rows.fieldnames or []}
        image = next(
            (columns[c] for c in ("image", "filename", "file_name", "path") if c in columns), None
        )
        text = next((columns[c] for c in ("caption", "text") if c in columns), None)
        if image is None or text is None:
            raise typer.BadParameter(
                f"{path} needs a header with a filename and a caption column.",
                param_hint="--from-file",
            )
        found = {(r[image] or "").strip(): (r[text] or "").strip() for r in rows}
    return {name: said for name, said in found.items() if name and said}


@app.command(
    "caption",
    help="Write the text in an image: what a text recognition model learns to read. One line an "
    "image: pictograph images caption plates train/a.jpg 'KA 51-MH 7421'. --clear removes the "
    "caption. --from-file writes many, from a CSV with a filename and a caption column.",
)
def caption_images(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    image: Annotated[str | None, typer.Argument(help=IMAGE_PATH_HELP)] = None,
    caption: Annotated[str | None, typer.Argument(help="The text in the image.")] = None,
    clear: Annotated[bool, typer.Option("--clear", help="Remove the image's caption.")] = False,
    from_file: Annotated[
        Path | None,
        typer.Option(
            "--from-file",
            exists=True,
            dir_okay=False,
            help="A CSV with a filename and a caption column, a row an image.",
        ),
    ] = None,
    replace: Annotated[
        str,
        typer.Option(
            "--replace",
            help="With --from-file, which captions already there to write over: all, model (only "
            "those a model wrote) or none.",
        ),
    ] = "all",
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    if from_file is not None:
        if image is not None or clear:
            raise typer.BadParameter("takes no image and no --clear.", param_hint="--from-file")
        if replace not in ("all", "model", "none"):
            raise typer.BadParameter("must be all, model or none.", param_hint="--replace")
        captions = _captions_in(from_file)
        if not captions:
            raise typer.BadParameter(f"{from_file} holds no captions.", param_hint="--from-file")
        result = get_client(api_key).images.bulk_caption(
            dataset, captions, replace=cast("CaptionReplace", replace)
        )
        print_json(result.model_dump(mode="json"))
        if result.failed:
            raise CliError(
                f"{len(result.failed)} of {len(captions)} row(s) name no image of {dataset} - each "
                "is listed under `failed`.",
                exit_code=ExitCode.FAILED,
                code="some_images_failed",
                details={"failed": len(result.failed)},
            )
        return
    if image is None or (caption is None) != clear:
        raise typer.BadParameter(
            "Name an image and its text, or an image and --clear, or --from-file.",
            param_hint="CAPTION",
        )
    print_json(
        {
            "image": image,
            "caption": get_client(api_key).images.set_caption(dataset, image, caption=caption),
        }
    )


@app.command("review", help="Approve or request changes on an image (review workflow).")
def review_image(
    dataset: Annotated[str, typer.Argument(help="The dataset's name.")],
    image: Annotated[
        str,
        typer.Argument(help=IMAGE_PATH_HELP),
    ],
    request_changes: Annotated[
        bool,
        typer.Option(
            "--request-changes",
            help="Send the image back to 'annotate' (default is approve → complete).",
        ),
    ] = False,
    note: Annotated[
        str | None,
        typer.Option("--note", "-n", help="Note for the annotator on --request-changes."),
    ] = None,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    if request_changes:
        status = client.images.review(dataset, image, action="request_changes", note=note)
        action = "request_changes"
    else:
        status = client.images.review(dataset, image, action="approve")
        action = "approve"
    print_json({"image": image, "action": action, "status": status})


@app.command("split", help="Assign an image to a train/val/test split (or 'none' to clear).")
def set_image_split(
    dataset: Annotated[str, typer.Argument(help="The dataset's name.")],
    image: Annotated[
        str,
        typer.Argument(help=IMAGE_PATH_HELP),
    ],
    split: Annotated[str, typer.Argument(help="train | val | test | none (clear)")],
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    value = None if split.lower() in ("none", "clear", "") else split.lower()
    if value is not None and value not in ("train", "val", "test"):
        raise typer.BadParameter("split must be train, val, test, or none")
    client = get_client(api_key)
    result = client.images.set_split(dataset, image, split=cast("ImageSplit | None", value))
    print_json({"image": image, "split": result})


@app.command(
    "rebalance",
    help="One-click Rebalance: assign a whole dataset a train/val/test split by ratio.",
)
def rebalance_splits(
    dataset: Annotated[str, typer.Argument(help="The dataset to rebalance, by name or UUID.")],
    train: Annotated[
        int | None,
        typer.Option("--train", help="Train weight (%). Omitted: the dataset's saved split."),
    ] = None,
    val: Annotated[
        int | None,
        typer.Option("--val", help="Validation weight (%). Omitted: the dataset's saved split."),
    ] = None,
    test: Annotated[
        int | None,
        typer.Option("--test", help="Test weight (%). Omitted: the dataset's saved split."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic shuffle seed.")] = 42,
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help="random (one shuffle of the dataset) or embedding (the ratio within each embedding cluster).",
        ),
    ] = "random",
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    """A weight you leave out is the dataset's saved split percentage (70/20/10 unless changed)."""
    if mode not in ("random", "embedding"):
        raise typer.BadParameter("use random or embedding.", param_hint="--mode")
    client = get_client(api_key)
    result = client.images.assign_splits(
        dataset,
        train=train,
        val=val,
        test=test,
        seed=seed,
        mode=cast("Literal['random', 'embedding']", mode),
    )
    print_json(result)


# ───────────── bulk changes over a selection ─────────────


_DONE = {
    "move": "moved",
    "copy": "copied",
    "set-status": "updated",
    "archive": "archived",
    "restore": "restored",
}


def _finish(payload: dict[str, object], failed: int) -> None:
    """Print the report; some images failing is exit 1, each one named in it."""
    print_json(payload)
    if failed:
        raise CliError(
            f"{failed} of {payload['selected']} image(s) were not "
            f"{_DONE[str(payload['operation'])]} - each is listed under `failed` with the reason.",
            exit_code=ExitCode.FAILED,
            code="some_images_failed",
            details={"failed": failed},
        )


def _nothing_selected(dataset: str, selection: sel.Selection) -> None:
    raise CliError(
        f"No images of {dataset!r} match {selection.how}.",
        exit_code=ExitCode.NOT_FOUND,
        code="no_images",
        fix="Check the selection with pictograph images list (same filters).",
    )


@app.command(
    "move",
    help="Move images to another folder of the dataset. A name already in that folder "
    "is suffixed -1, -2, ... (the image there is never touched). Changes no file.",
)
def move_images(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    to: Annotated[str, typer.Option("--to", help="Destination folder ('/val'; '/' is the root).")],
    images: sel.ImagesOption = None,
    from_file: sel.FromFileOption = None,
    directory: sel.DirectoryOption = None,
    status: sel.StatusFilterOption = None,
    split: sel.SplitOption = None,
    select_all: sel.AllOption = False,
    dry_run: sel.DryRunOption = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    chosen = sel.select(
        client,
        dataset,
        images=images,
        from_file=from_file,
        directory=directory,
        status=status,
        split=split,
        select_all=select_all,
    )
    if dry_run:
        print_json(sel.dry_run_report("move", dataset, chosen))
        return
    if not chosen.image_ids:
        _nothing_selected(dataset, chosen)
    totals = sel.run_in_chunks(
        chosen.image_ids,
        lambda ids: client.batch.move(dataset, ids, directory=to),
    )
    _finish(
        sel.report("move", dataset, chosen, totals, to=to, renamed=totals.renamed),
        len(totals.failed),
    )


@app.command(
    "copy",
    help="Copy images into another folder of the dataset (a server-side copy: instant, "
    "no transfer; the copies keep their tags and split, and their annotations and stage with "
    "--with-annotations), or with --to-dataset into another dataset of your organization: the "
    "copies share the files and keep their annotations, tags, split and stage, and the classes "
    "they use are added to that dataset. `carried` in the report says what the copies kept. Each copy is "
    "a new image with a new id: list the destination for the ids.",
)
def copy_images(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    to: Annotated[
        str | None,
        typer.Option(
            "--to",
            help="Destination folder ('/val'; '/' is the root). With --to-dataset, the folder "
            "in that dataset (default: the root).",
        ),
    ] = None,
    to_dataset: Annotated[
        str | None,
        typer.Option(
            "--to-dataset",
            help="Copy into this existing dataset instead (to make one: pictograph datasets create). "
            "Names already in the folder are renamed -1, -2, ...",
        ),
    ] = None,
    duplicates: Annotated[
        str,
        typer.Option(
            "--duplicates",
            help="A name already in the folder: rename (add -2, -3, ...), skip, or overwrite.",
        ),
    ] = "rename",
    with_annotations: Annotated[
        bool,
        typer.Option(
            "--with-annotations",
            help="Copy annotations and stage too (tags and split are always copied).",
        ),
    ] = False,
    images: sel.ImagesOption = None,
    from_file: sel.FromFileOption = None,
    directory: sel.DirectoryOption = None,
    status: sel.StatusFilterOption = None,
    split: sel.SplitOption = None,
    select_all: sel.AllOption = False,
    dry_run: sel.DryRunOption = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    if duplicates not in ("rename", "skip", "overwrite"):
        raise typer.BadParameter("use rename, skip or overwrite.", param_hint="--duplicates")
    if to is None and to_dataset is None:
        raise typer.BadParameter(
            "name the destination folder ('/val'; '/' is the root), or a dataset with "
            "--to-dataset.",
            param_hint="--to",
        )
    if to_dataset is not None and duplicates != "rename":
        raise typer.BadParameter(
            "a copy into another dataset renames a name already in the folder (-1, -2, ...) "
            "and cannot skip or overwrite.",
            param_hint="--duplicates",
        )
    client = get_client(api_key)
    chosen = sel.select(
        client,
        dataset,
        images=images,
        from_file=from_file,
        directory=directory,
        status=status,
        split=split,
        select_all=select_all,
    )
    folder = to or "/"
    if dry_run:
        extra = {"to_dataset": to_dataset, "to": folder} if to_dataset is not None else {}
        print_json(sel.dry_run_report("copy", dataset, chosen, **extra))
        return
    if not chosen.image_ids:
        _nothing_selected(dataset, chosen)
    # What the copies kept, as the server says it (tags, annotations, split, stage). Reported
    # only when it said: a server that predates `carried` does not say.
    carried: list[str] = []

    def _note_carried(result: CopyResult) -> None:
        carried.extend(c for c in result.carried if c not in carried)

    if to_dataset is not None:
        target = to_dataset
        classes_added: list[str] = []

        def copy_chunk(ids: list[str]) -> BatchResult:
            result = client.batch.copy_to_dataset(dataset, ids, into=target, directory=folder)
            classes_added.extend(c for c in result.classes_added if c not in classes_added)
            _note_carried(result)
            return result

        totals = sel.run_in_chunks(chosen.image_ids, copy_chunk)
        _finish(
            sel.report(
                "copy",
                dataset,
                chosen,
                totals,
                to_dataset=target,
                to=folder,
                renamed=totals.renamed,
                classes_added=classes_added,
                **({"carried": carried} if carried else {}),
            ),
            len(totals.failed),
        )
        return

    def copy_in_dataset(ids: list[str]) -> BatchResult:
        result = client.batch.copy(
            dataset,
            ids,
            directory=folder,
            duplicate_handling=cast("DuplicateHandling", duplicates),
            copy_annotations=with_annotations,
        )
        _note_carried(result)
        return result

    totals = sel.run_in_chunks(chosen.image_ids, copy_in_dataset)
    _finish(
        sel.report(
            "copy", dataset, chosen, totals, to=folder, **({"carried": carried} if carried else {})
        ),
        len(totals.failed),
    )


@app.command(
    "set-status",
    help="Move images to a stage: new, annotate, review or complete. To record a "
    "review decision with a note, use pictograph images review.",
)
def set_status(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    to: Annotated[str, typer.Option("--to", help="The stage: new, annotate, review or complete.")],
    images: sel.ImagesOption = None,
    from_file: sel.FromFileOption = None,
    directory: sel.DirectoryOption = None,
    status: sel.StatusFilterOption = None,
    split: sel.SplitOption = None,
    select_all: sel.AllOption = False,
    dry_run: sel.DryRunOption = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    if to not in sel.STATUSES:
        raise typer.BadParameter(f"use one of {', '.join(sel.STATUSES)}.", param_hint="--to")
    client = get_client(api_key)
    chosen = sel.select(
        client,
        dataset,
        images=images,
        from_file=from_file,
        directory=directory,
        status=status,
        split=split,
        select_all=select_all,
    )
    if dry_run:
        print_json(sel.dry_run_report("set-status", dataset, chosen))
        return
    if not chosen.image_ids:
        _nothing_selected(dataset, chosen)
    totals = sel.run_in_chunks(
        chosen.image_ids, lambda ids: client.batch.update(dataset, ids, status=to)
    )
    _finish(sel.report("set-status", dataset, chosen, totals, to=to), len(totals.failed))


@app.command(
    "set-split",
    help="Assign many images to a dataset split: train, val or test (none clears the split). "
    "One image: pictograph images split.",
)
def set_split(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    to: Annotated[str, typer.Option("--to", help="The split: train, val, test or none.")],
    images: sel.ImagesOption = None,
    from_file: sel.FromFileOption = None,
    directory: sel.DirectoryOption = None,
    status: sel.StatusFilterOption = None,
    split: sel.SplitOption = None,
    select_all: sel.AllOption = False,
    dry_run: sel.DryRunOption = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    to = to.lower()
    if to not in (*sel.SPLITS, "none"):
        raise typer.BadParameter(f"use one of {', '.join(sel.SPLITS)} or none.", param_hint="--to")
    client = get_client(api_key)
    chosen = sel.select(
        client,
        dataset,
        images=images,
        from_file=from_file,
        directory=directory,
        status=status,
        split=split,
        select_all=select_all,
    )
    if dry_run:
        print_json(sel.dry_run_report("set-split", dataset, chosen))
        return
    if not chosen.image_ids:
        _nothing_selected(dataset, chosen)
    if to == "none":
        totals = sel.run_in_chunks(
            chosen.image_ids, lambda ids: client.batch.update(dataset, ids, clear_split=True)
        )
    else:
        value = cast("ImageSplit", to)
        totals = sel.run_in_chunks(
            chosen.image_ids, lambda ids: client.batch.update(dataset, ids, split=value)
        )
    _finish(sel.report("set-split", dataset, chosen, totals, to=to), len(totals.failed))


@app.command(
    "archive",
    help="Archive images: they move to the dataset's Archive and out of new exports; "
    "pictograph images restore brings them back. The files are kept.",
)
def archive_images(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    images: sel.ImagesOption = None,
    from_file: sel.FromFileOption = None,
    directory: sel.DirectoryOption = None,
    status: sel.StatusFilterOption = None,
    split: sel.SplitOption = None,
    select_all: sel.AllOption = False,
    dry_run: sel.DryRunOption = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation.")] = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    chosen = sel.select(
        client,
        dataset,
        images=images,
        from_file=from_file,
        directory=directory,
        status=status,
        split=split,
        select_all=select_all,
    )
    if dry_run:
        print_json(sel.dry_run_report("archive", dataset, chosen))
        return
    if not chosen.image_ids:
        _nothing_selected(dataset, chosen)
    if not yes and not typer.confirm(
        f"Archive {len(chosen.image_ids)} image(s) of {dataset!r} ({chosen.how})?"
    ):
        raise typer.Abort()
    totals = sel.run_in_chunks(
        chosen.image_ids, lambda ids: client.batch.delete(dataset, ids, permanent=False)
    )
    _finish(sel.report("archive", dataset, chosen, totals), len(totals.failed))


@app.command(
    "restore",
    help="Bring archived images back. Filters (or --all) select among the archived images.",
)
def restore_images(
    dataset: Annotated[str, typer.Argument(help="Dataset name.")],
    images: sel.ImagesOption = None,
    from_file: sel.FromFileOption = None,
    directory: sel.DirectoryOption = None,
    status: sel.StatusFilterOption = None,
    split: sel.SplitOption = None,
    select_all: sel.AllOption = False,
    dry_run: sel.DryRunOption = False,
    api_key: Annotated[str | None, typer.Option("--api-key")] = None,
) -> None:
    client = get_client(api_key)
    chosen = sel.select(
        client,
        dataset,
        images=images,
        from_file=from_file,
        directory=directory,
        status=status,
        split=split,
        select_all=select_all,
        archived=True,
    )
    if dry_run:
        print_json(sel.dry_run_report("restore", dataset, chosen))
        return
    if not chosen.image_ids:
        _nothing_selected(dataset, chosen)
    totals = sel.run_in_chunks(
        chosen.image_ids, lambda ids: client.batch.update(dataset, ids, is_archived=False)
    )
    if totals.processed:
        err_console.print(
            f"[dim]Restored {totals.processed} image(s) to {dataset}.[/dim]", soft_wrap=True
        )
    _finish(sel.report("restore", dataset, chosen, totals), len(totals.failed))
