"""Tests for the ``pictograph images get`` command (CLI parity).

Self-contained: a :class:`~typer.testing.CliRunner` invokes the command group
in-process, the SDK client is a :class:`~unittest.mock.MagicMock` patched at the
``images`` command-module boundary, and ``~/.pictograph`` is redirected to a
``tmp_path`` so the suite never touches real config (mirrors ``test_models_cli``).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from pictograph.cli._config import write_config
from pictograph.cli.commands.images import app
from pictograph.models.batch import BatchFailure
from pictograph.models.image import BulkCaptionResult, BulkTagResult, CaptionFailure, Image
from pictograph.resources.images import BulkUploadResult, Images
from tests.unit.resources._orchestration import build, sibling_resources


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.delenv("PICTOGRAPH_API_KEY", raising=False)
    monkeypatch.setattr("pictograph.cli._config.CONFIG_DIR", fake_home / ".pictograph")
    monkeypatch.setattr(
        "pictograph.cli._config.CONFIG_PATH", fake_home / ".pictograph" / "config.toml"
    )
    return fake_home


def _image() -> Image:
    return Image(
        id="img-uuid-1",
        project_id="proj-uuid",
        filename="x.jpg",
        gcs_image_path="x",
        directory_path="/",
        status="new",
        annotation_count=0,
        file_size=100,
        image_url="https://x/img",
        created_at=datetime.now(timezone.utc),
    )


def _patch_client(client: MagicMock) -> Any:
    return patch("pictograph.cli.commands.images.get_client", return_value=client)


def test_list_command_outputs_images_and_threads_filters(
    runner: CliRunner, isolated_config: Path
) -> None:
    client = MagicMock()
    _unused_datasets_get = MagicMock(id="proj-uuid")
    pager = MagicMock()
    pager.all.return_value = [_image()]
    client.images.iter.return_value = pager
    with _patch_client(client):
        result = runner.invoke(
            app,
            [
                "list",
                "my-dataset",
                "--directory",
                "/train",
                "--status",
                "complete",
                "--limit",
                "5",
                "--api-key",
                "pk_live_x",
            ],
        )
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert isinstance(out, list)
    assert out[0]["id"] == "img-uuid-1"
    assert client.datasets.get.call_args[0][0] == "my-dataset"
    _, kwargs = client.images.iter.call_args
    assert kwargs["directory"] == "/train"
    assert kwargs["status"] == "complete"
    assert kwargs["include_archived"] is False
    assert kwargs["max_total"] == 5


def test_get_renders_json(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.get.return_value = _image()
    with _patch_client(client):
        res = runner.invoke(app, ["get", "road-signs", "img-uuid-1"])
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload["id"] == "img-uuid-1"
    assert payload["filename"] == "x.jpg"
    client.images.get.assert_called_once_with("road-signs", "img-uuid-1")


ID_1 = "d9a4caa1-fbb8-4f5c-8ff4-6f4bec837c26"
ID_2 = "92955e65-83a5-4af2-a5f1-0df5424adabc"


def test_tag_adds_tags(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.bulk_tag.return_value = BulkTagResult(
        processed=2, tags=["wet", "night"], added=True
    )
    with _patch_client(client):
        res = runner.invoke(app, ["tag", "MyDataset", ID_1, ID_2, "--tag", "wet", "-t", "night"])
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload == {
        "processed": 2,
        "tags": ["wet", "night"],
        "added": True,
        "failed": [],
        "not_tag_classes": [],
        "classes_created": [],
    }
    assert "warning" not in res.stderr
    client.images.bulk_tag.assert_called_once_with(
        "MyDataset", [ID_1, ID_2], tags=["wet", "night"], add=True, create_classes=False
    )


def test_caption_writes_one_images_text_and_clears_it(
    runner: CliRunner, isolated_config: Path
) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.set_caption.side_effect = lambda *_, caption: caption
    with _patch_client(client):
        wrote = runner.invoke(app, ["caption", "plates", "train/a.jpg", "KA 51-MH 7421"])
        cleared = runner.invoke(app, ["caption", "plates", "train/a.jpg", "--clear"])
    assert json.loads(wrote.stdout) == {"image": "train/a.jpg", "caption": "KA 51-MH 7421"}
    assert json.loads(cleared.stdout) == {"image": "train/a.jpg", "caption": None}


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["a.jpg"],
        ["a.jpg", "text", "--clear"],
        ["--clear"],
    ],
)
def test_caption_never_guesses_what_was_meant(
    runner: CliRunner, isolated_config: Path, args: list[str]
) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    with _patch_client(client):
        res = runner.invoke(app, ["caption", "plates", *args])
    assert res.exit_code != 0
    client.images.set_caption.assert_not_called()


def test_caption_from_a_file_writes_many_and_names_the_rows_it_could_not(
    runner: CliRunner, isolated_config: Path, tmp_path: Path
) -> None:
    write_config(api_key="pk_live_x")
    table = tmp_path / "captions.csv"
    table.write_text('filename,split,caption\na.jpg,train,"KA, 51"\nb.jpg,val,\nx.jpg,val,DL 8\n')
    client = MagicMock()
    client.images.bulk_caption.return_value = BulkCaptionResult(
        processed=1,
        failed=[CaptionFailure(image="x.jpg", reason="not an image of dataset 'plates'")],
    )
    with _patch_client(client):
        res = runner.invoke(
            app, ["caption", "plates", "--from-file", str(table), "--replace", "model"]
        )
        none = runner.invoke(app, ["caption", "plates", "--from-file", str(isolated_config)])
    client.images.bulk_caption.assert_called_once_with(
        "plates", {"a.jpg": "KA, 51", "x.jpg": "DL 8"}, replace="model"
    )
    assert res.exit_code != 0 and '"processed": 1' in res.stdout and "x.jpg" in res.stdout
    assert none.exit_code != 0


def test_tag_remove_sets_add_false(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.bulk_tag.return_value = BulkTagResult(processed=1, tags=["wet"], added=False)
    with _patch_client(client):
        res = runner.invoke(app, ["tag", "MyDataset", ID_1, "--tag", "wet", "--remove"])
    assert res.exit_code == 0, res.stdout
    client.images.bulk_tag.assert_called_once_with(
        "MyDataset", [ID_1], tags=["wet"], add=False, create_classes=False
    )


def test_tag_warns_when_a_tag_is_not_a_tag_class(runner: CliRunner, isolated_config: Path) -> None:
    """The tag is stored either way, but the app's Tags panel lists tag classes only: the CLI
    says so, names the tag and the fix (2026-11-30: an agent's tags read back fine and never
    showed in the app, and nothing said why)."""
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.bulk_tag.return_value = BulkTagResult(
        processed=1, tags=["ok", "prereview-ok"], added=True, not_tag_classes=["prereview-ok"]
    )
    with _patch_client(client):
        res = runner.invoke(app, ["tag", "road signs", ID_1, "-t", "ok", "-t", "prereview-ok"])
    assert res.exit_code == 0, res.stdout
    assert json.loads(res.stdout)["not_tag_classes"] == ["prereview-ok"]
    warning = " ".join(res.stderr.split())
    assert "'prereview-ok' is not a tag class of road signs" in warning
    assert "Tags panel does not show it" in warning
    assert "--create-class" in warning and "pictograph classes add 'road signs'" in warning


def test_tag_create_class_is_passed_through(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.bulk_tag.return_value = BulkTagResult(
        processed=1, tags=["ok"], added=True, classes_created=["ok"]
    )
    with _patch_client(client):
        res = runner.invoke(app, ["tag", "MyDataset", ID_1, "-t", "ok", "--create-class"])
    assert res.exit_code == 0, res.stdout
    assert json.loads(res.stdout)["classes_created"] == ["ok"]
    assert "warning" not in res.stderr
    client.images.bulk_tag.assert_called_once_with(
        "MyDataset", [ID_1], tags=["ok"], add=True, create_classes=True
    )


def test_tag_create_class_with_remove_is_refused(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    with _patch_client(client):
        res = runner.invoke(
            app, ["tag", "MyDataset", ID_1, "-t", "ok", "--remove", "--create-class"]
        )
    assert res.exit_code != 0
    client.images.bulk_tag.assert_not_called()


def test_tag_takes_ids_and_refuses_a_path_before_any_request(
    runner: CliRunner, isolated_config: Path
) -> None:
    """A path (what images get takes) is not an image id: refused before anything is sent -
    the API answered a non-uuid with a server error."""
    write_config(api_key="pk_live_x")
    client = MagicMock()
    with _patch_client(client):
        res = runner.invoke(app, ["tag", "MyDataset", ID_1, "cam/a.png", "-t", "ok"])
    assert res.exit_code != 0
    assert "'cam/a.png' is not an image id" in " ".join(res.output.split())
    client.images.bulk_tag.assert_not_called()


def test_tag_names_each_id_not_tagged_and_where_it_is(
    runner: CliRunner, isolated_config: Path
) -> None:
    """An id of another dataset's image (a copy into another dataset is a new image with a new
    id) fails with where it is, and the command exits 1, like every bulk command."""
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.bulk_tag.return_value = BulkTagResult(
        processed=1,
        tags=["ok"],
        added=True,
        failed=[
            BatchFailure(
                id=ID_2,
                reason="Not an image of dataset 'dst': it is in dataset 'src' as 'cam/a.png'",
                dataset="src",
                path="cam/a.png",
            )
        ],
    )
    with _patch_client(client):
        res = runner.invoke(app, ["tag", "dst", ID_1, ID_2, "-t", "ok"])
    assert res.exit_code == 1, res.stdout
    payload = json.loads(res.stdout)
    assert payload["failed"] == [
        {
            "image_id": ID_2,
            "reason": "Not an image of dataset 'dst': it is in dataset 'src' as 'cam/a.png'",
            "dataset": "src",
            "path": "cam/a.png",
        }
    ]
    assert "1 of 2 image(s) were not tagged" in " ".join(res.stderr.split())


def test_tag_requires_at_least_one_tag(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    with _patch_client(client):
        res = runner.invoke(app, ["tag", "MyDataset", "i1"])
    assert res.exit_code != 0


def test_delete_archives_by_default(runner: CliRunner, isolated_config: Path) -> None:
    """As the SDK's images.delete does: archiving is the default, deleting for good is asked for."""
    write_config(api_key="pk_live_x")
    client = MagicMock()
    with _patch_client(client):
        res = runner.invoke(app, ["delete", "road-signs", "img-uuid-1", "--yes"])
    assert res.exit_code == 0, res.stdout
    assert "Archived image" in res.stdout
    client.images.delete.assert_called_once_with("road-signs", "img-uuid-1", permanent=False)


def test_delete_permanent_flag_deletes_for_good(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    with _patch_client(client):
        res = runner.invoke(app, ["delete", "road-signs", "img-uuid-1", "--permanent", "--yes"])
    assert res.exit_code == 0, res.stdout
    assert "Deleted image" in res.stdout
    client.images.delete.assert_called_once_with("road-signs", "img-uuid-1", permanent=True)


def test_delete_archive_flag_still_archives(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    with _patch_client(client):
        res = runner.invoke(app, ["delete", "road-signs", "img-uuid-1", "--archive", "--yes"])
    assert res.exit_code == 0, res.stdout
    client.images.delete.assert_called_once_with("road-signs", "img-uuid-1", permanent=False)


def test_delete_refuses_permanent_with_archive(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    with _patch_client(client):
        res = runner.invoke(
            app, ["delete", "road-signs", "img-uuid-1", "--permanent", "--archive", "--yes"]
        )
    assert res.exit_code != 0
    client.images.delete.assert_not_called()


def test_review_approve_default(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.review.return_value = "complete"
    with _patch_client(client):
        res = runner.invoke(app, ["review", "road-signs", "img-1"])
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload == {"image": "img-1", "action": "approve", "status": "complete"}
    client.images.review.assert_called_once_with("road-signs", "img-1", action="approve")


def test_review_request_changes_with_note(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.review.return_value = "annotate"
    with _patch_client(client):
        res = runner.invoke(
            app, ["review", "road-signs", "img-2", "--request-changes", "--note", "fix bbox"]
        )
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload == {"image": "img-2", "action": "request_changes", "status": "annotate"}
    client.images.review.assert_called_once_with(
        "road-signs", "img-2", action="request_changes", note="fix bbox"
    )


def test_split_assigns(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.set_split.return_value = "train"
    with _patch_client(client):
        res = runner.invoke(app, ["split", "road-signs", "img-1", "train"])
    assert res.exit_code == 0, res.stdout
    assert json.loads(res.stdout) == {"image": "img-1", "split": "train"}
    client.images.set_split.assert_called_once_with("road-signs", "img-1", split="train")


def test_split_none_clears(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.set_split.return_value = None
    with _patch_client(client):
        res = runner.invoke(app, ["split", "road-signs", "img-2", "none"])
    assert res.exit_code == 0, res.stdout
    client.images.set_split.assert_called_once_with("road-signs", "img-2", split=None)


def test_rebalance_with_no_weights_leaves_them_to_the_dataset(
    runner: CliRunner, isolated_config: Path
) -> None:
    """B604: `images rebalance road-signs` takes the dataset by NAME (the route resolves it) and
    leaves every weight to the dataset's saved split - the old 70/20/10 defaults overrode it."""
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.assign_splits.return_value = {"processed": 10, "train": 8, "val": 1, "test": 1}
    with _patch_client(client):
        res = runner.invoke(app, ["rebalance", "road-signs"])
    assert res.exit_code == 0, res.stdout
    client.images.assign_splits.assert_called_once_with(
        "road-signs", train=None, val=None, test=None, seed=42, mode="random"
    )


def test_rebalance_takes_the_embedding_mode_and_weights(
    runner: CliRunner, isolated_config: Path
) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    client.images.assign_splits.return_value = {"processed": 10, "train": 8, "val": 1, "test": 1}
    with _patch_client(client):
        res = runner.invoke(
            app,
            [
                "rebalance",
                "road-signs",
                "--train",
                "80",
                "--val",
                "10",
                "--test",
                "10",
                "--mode",
                "embedding",
            ],
        )
    assert res.exit_code == 0, res.stdout
    client.images.assign_splits.assert_called_once_with(
        "road-signs", train=80, val=10, test=10, seed=42, mode="embedding"
    )


def test_rebalance_refuses_an_unknown_mode(runner: CliRunner, isolated_config: Path) -> None:
    write_config(api_key="pk_live_x")
    client = MagicMock()
    with _patch_client(client):
        res = runner.invoke(app, ["rebalance", "road-signs", "--mode", "clusters"])
    assert res.exit_code != 0
    client.images.assign_splits.assert_not_called()


# ───────────── upload-directory ─────────────


@pytest.fixture
def nested_tree(tmp_path: Path) -> Path:
    """Same basename in two subdirectories - the case a flat upload silently loses."""
    root = tmp_path / "tree"
    (root / "cars" / "red").mkdir(parents=True)
    (root / "cars" / "red" / "0001.jpg").write_bytes(b"\xff\xd8\xff" + b"a" * 10)
    (root / "trucks").mkdir()
    (root / "trucks" / "0001.jpg").write_bytes(b"\xff\xd8\xff" + b"b" * 10)
    return root


def _upload_directories(client: MagicMock) -> list[str]:
    return sorted(c.kwargs["directory"] for c in client.images.upload.call_args_list)


def _directory_upload_client() -> MagicMock:
    """A Client whose ``images`` is the REAL resource.

    ``upload-directory`` now goes through ``client.images.upload_from_directory``, so a
    fully-mocked client would assert nothing about the directory walk. Only the
    single-file ``upload`` is stubbed - the tree walking and directory mapping are the
    real thing.
    """
    client = MagicMock()
    client.images.upload.return_value = MagicMock(id="img-1")
    client.images = build(Images, client, own="images", delegate=["upload"])
    return client


def test_upload_directory_preserves_the_tree_by_default(
    runner: CliRunner, isolated_config: Path, nested_tree: Path
) -> None:
    """The CLI twin of the web app's "Add -> Directory": full structure, no flags needed."""
    write_config(api_key="pk_live_x")
    client = _directory_upload_client()
    with _patch_client(client), sibling_resources(client):
        res = runner.invoke(app, ["upload-directory", "ds", str(nested_tree)])
    assert res.exit_code == 0, res.stdout

    # Both 0001.jpg files uploaded, into their own recreated directories.
    assert _upload_directories(client) == ["/cars/red", "/trucks"]
    assert json.loads(res.stdout)["images_uploaded"] == 2


def test_upload_directory_flat_puts_everything_at_root(
    runner: CliRunner, isolated_config: Path, nested_tree: Path
) -> None:
    write_config(api_key="pk_live_x")
    client = _directory_upload_client()
    with _patch_client(client), sibling_resources(client):
        res = runner.invoke(app, ["upload-directory", "ds", str(nested_tree), "--flat"])
    assert res.exit_code == 0, res.stdout
    assert _upload_directories(client) == ["/", "/"]


def test_upload_directory_by_class_uses_only_the_first_level(
    runner: CliRunner, isolated_config: Path, nested_tree: Path
) -> None:
    """ImageFolder mode: cars/red/x.jpg collapses onto /cars."""
    write_config(api_key="pk_live_x")
    client = _directory_upload_client()
    with _patch_client(client), sibling_resources(client):
        res = runner.invoke(app, ["upload-directory", "ds", str(nested_tree), "--by-class"])
    assert res.exit_code == 0, res.stdout
    assert _upload_directories(client) == ["/cars", "/trucks"]


def test_bulk_upload_no_embed_defers_the_embedding_pass(
    runner: CliRunner, isolated_config: Path, tmp_path: Path
) -> None:
    write_config(api_key="pk_live_x")
    f = tmp_path / "a.jpg"
    f.write_bytes(b"\xff\xd8\xff")
    client = MagicMock()
    client.datasets.get.return_value = MagicMock(id="ds-1")
    client.images.bulk_upload.return_value = MagicMock(succeeded=[], failed=[], count=0)
    with _patch_client(client):
        res = runner.invoke(app, ["bulk-upload", "road-signs", str(f), "--no-embed"])
    assert res.exit_code == 0, res.stdout
    kwargs = client.images.bulk_upload.call_args.kwargs
    assert kwargs["embed"] is False and kwargs["directory"] == "/"


def test_bulk_upload_embeds_by_default(
    runner: CliRunner, isolated_config: Path, tmp_path: Path
) -> None:
    write_config(api_key="pk_live_x")
    f = tmp_path / "a.jpg"
    f.write_bytes(b"\xff\xd8\xff")
    client = MagicMock()
    client.datasets.get.return_value = MagicMock(id="ds-1")
    client.images.bulk_upload.return_value = MagicMock(succeeded=[], failed=[], count=0)
    with _patch_client(client):
        res = runner.invoke(app, ["bulk-upload", "road-signs", str(f)])
    assert res.exit_code == 0, res.stdout
    assert client.images.bulk_upload.call_args.kwargs["embed"] is True


def test_bulk_upload_lists_each_image_by_id_and_by_path(
    runner: CliRunner, isolated_config: Path, tmp_path: Path
) -> None:
    """Every uploaded image comes back with the id the bulk commands take AND the path the
    per-image commands take, under the dataset the ids belong to (2026-11-30: an agent fed
    the ids to `images get`, which takes a path)."""
    write_config(api_key="pk_live_x")
    f = tmp_path / "a.jpg"
    f.write_bytes(b"\xff\xd8\xff")
    client = MagicMock()
    project = MagicMock(id="ds-1")
    project.name = "road-signs"
    client.datasets.get.return_value = project
    uploaded = Image(
        id=ID_1,
        filename="a.jpg",
        directory_path="/camera/existing",
        image_url=f"https://api.pictograph.io/api/v1/developer/images/{ID_1}",
        created_at=datetime.now(timezone.utc),
    )
    client.images.bulk_upload.return_value = BulkUploadResult(succeeded=[uploaded], failed=[])
    with _patch_client(client):
        res = runner.invoke(
            app, ["bulk-upload", "road-signs", str(f), "--directory", "/camera/existing"]
        )
    assert res.exit_code == 0, res.stdout
    payload = json.loads(res.stdout)
    assert payload["dataset"] == "road-signs" and payload["count"] == 1
    assert payload["succeeded"] == [
        {
            "filename": "a.jpg",
            "id": ID_1,
            "path": "camera/existing/a.jpg",
            "directory_path": "/camera/existing",
            "image_url": f"https://api.pictograph.io/api/v1/developer/images/{ID_1}",
        }
    ]


def test_list_and_get_print_each_image_s_path(runner: CliRunner, isolated_config: Path) -> None:
    """The address the per-image commands take is on every image the CLI prints."""
    write_config(api_key="pk_live_x")
    client = MagicMock()
    in_dir = _image().model_copy(update={"directory_path": "/val", "filename": "y.jpg"})
    pager = MagicMock()
    pager.all.return_value = [_image(), in_dir]
    client.images.iter.return_value = pager
    client.images.get.return_value = in_dir
    with _patch_client(client):
        listed = runner.invoke(app, ["list", "road-signs"])
        got = runner.invoke(app, ["get", "road-signs", "val/y.jpg"])
    assert listed.exit_code == 0 and got.exit_code == 0, listed.stdout + got.stdout
    assert [i["path"] for i in json.loads(listed.stdout)] == ["x.jpg", "val/y.jpg"]
    assert json.loads(got.stdout)["path"] == "val/y.jpg"


def test_list_and_get_help_say_where_an_image_s_labels_live(runner: CliRunner) -> None:
    for command in ("list", "get"):
        res = runner.invoke(app, [command, "--help"])
        text = " ".join(res.output.replace("│", " ").split())
        assert "annotations" in text and "pictograph images tag" in text, command
        assert "annotation_count" in text


def test_tag_help_says_how_tags_and_tag_classes_relate(runner: CliRunner) -> None:
    text = " ".join(runner.invoke(app, ["tag", "--help"]).output.replace("│", " ").split())
    assert "Tags panel shows only the dataset's tag classes" in text
    assert "--create-class" in text and "classes list <dataset> --type tag" in text
    assert "search tags" in text
