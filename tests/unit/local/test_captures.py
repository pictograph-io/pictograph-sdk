"""The frames a local run saves on its device (a bundle's ``captures``, pictograph.local._captures): checked as both engines
check them, by the contract the engines' own tests read too (``data/captures.json``); the folders they are kept in; the CLI's
``update --captures`` and ``captures``, their upload into a dataset; the hub's two routes; and a delete that says they go."""

from __future__ import annotations

import json
import stat
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from pictograph.cli._app import app
from pictograph.exceptions import NotFoundError
from pictograph.local import Hub, LocalHome, LocalInputError, _captures, _engine, _hub
from pictograph.local._bundle import DEFAULT_SETTINGS, SETTINGS_KEYS, settings_problem
from tests.unit.local.helpers import make_bundle
from tests.unit.local.test_hub import call

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

CONTRACT = json.loads((Path(__file__).parent / "data" / "captures.json").read_text())
runner = CliRunner()


def _said(words: str) -> str:
    """The engines' words for a setting they refuse, as the SDK says them."""
    return words.removeprefix("settings.json: ")


# ------------------------------------------------------------------------------------------------------- the rules


@pytest.mark.parametrize("case", CONTRACT["taken"], ids=lambda c: c["what"])
def test_captures_are_taken_as_the_engines_take_them(case: dict[str, Any]) -> None:
    assert _captures.check_captures(case["captures"]) == case["said"]
    assert settings_problem({"captures": case["captures"]}) is None


@pytest.mark.parametrize("case", CONTRACT["refused"], ids=lambda c: c["what"])
def test_captures_are_refused_as_the_engines_refuse_them(case: dict[str, Any]) -> None:
    with pytest.raises(LocalInputError) as refused:
        _captures.check_captures(case["captures"])
    assert refused.value.message.replace("`", "").rstrip(".") == _said(case["words"])
    assert settings_problem({"captures": case["captures"]}) == ("captures", refused.value.message)


def test_a_workflow_takes_passive_capture_alone() -> None:
    passive = {"passive_capture": {"every_s": 5}}
    assert _captures.check_captures(passive, kind="workflow") is not None
    with pytest.raises(LocalInputError, match="Active capture is a deployment's"):
        _captures.check_captures({**passive, "active_capture": {}}, kind="workflow")


def test_its_classes_are_ones_the_model_finds_and_a_refusal_names_them() -> None:
    asked = {"active_capture": {"classes": ["car", "horse", "cow"]}}
    with pytest.raises(LocalInputError, match=r"does not find: horse, cow\.") as refused:
        _captures.check_captures(asked, kind="deployment", finds=["car", "person"])
    assert str(refused.value.fix).startswith("The model finds car, person. ")
    with pytest.raises(LocalInputError) as many:
        _captures.check_captures(asked, finds=[f"class {i}" for i in range(80)])
    assert "class 19 and 60 more." in str(many.value.fix)
    assert _captures.check_captures(asked) is not None, (
        "a file read back is checked for its shape alone"
    )


def test_a_model_finds_a_pose_by_its_skeletons_name(home: LocalHome) -> None:
    folder = make_bundle(home)
    config = {
        "_pictograph": {"class_mapping": {"classes": ["nose", "tail", "ball"]}},
        "training": {
            "keypoint_templates": {
                "dog": {"nodes": [{"name": "nose"}, {"name": "tail"}]},
                "ear": {"nodes": [{"name": "nose"}]},
                " ": {"nodes": ["nose", "tail"]},
            }
        },
    }
    (folder / "configs.json").write_text(json.dumps([config]))
    bundle = home.bundle("deployment", "street")
    assert bundle.finds() == bundle.detail()["finds"] == ["dog", "ball"]
    # a joint is a name of its own in a frame's record, so a capture may look for one
    assert bundle.found_names() == ["dog", "ball", "nose", "tail"]


def test_they_are_said_in_words() -> None:
    both = _captures.check_captures(
        {
            "passive_capture": {},
            "active_capture": {"every_s": 2.5, "classes": ["person", "car"], "directory": "people"},
        }
    )
    assert _captures.words(both) == (
        "Passive capture: a frame every 10 s; Active capture: a frame every 2.5 s when person, car are present, "
        "into /people"
    )
    one = _captures.check_captures({"active_capture": {"classes": ["car"]}})
    assert _captures.words(one) == "Active capture: a frame every 10 s when car is present"
    assert (
        _captures.words(_captures.check_captures({"active_capture": {}}))
        == "Active capture: a frame every 10 s when any class is present"
    )
    assert _captures.words(None) == "none"


# ------------------------------------------------------------------------------------------------------- the folders


def _frame(
    top: Path, folder: str, number: int, *, found: int = 1, record: str | None = None
) -> Path:
    """A captured frame as an engine keeps one: its picture, and its record beside it."""
    into = top / folder.strip("/")
    into.mkdir(parents=True, exist_ok=True)
    picture = into / f"20261226T1800{number:02d}.345Z-{number:06d}.jpg"
    picture.write_bytes(b"\xff\xd8\xff" + b"x" * 97)
    annotations = [
        {
            "id": f"6d1f4c1e-8f0c-4f0e-9a51-0000000000{number:02d}",
            "name": "car",
            "type": "bbox",
            "confidence": 0.9,
            "bounding_box": {"x": 1, "y": 2, "w": 30, "h": 40},
        }
    ] * found
    said = (
        record
        if record is not None
        else json.dumps(
            {
                "image": picture.name,
                "image_width": 640,
                "image_height": 360,
                "image_tags": [],
                "annotation_count": found,
                "annotations": annotations,
            }
        )
    )
    picture.with_suffix(".json").write_text(said)
    return picture


def test_what_they_hold_is_counted_by_folder(home: LocalHome, tmp_path: Path) -> None:
    folder = make_bundle(home)
    top = _captures.root(folder)
    empty = {"path": str(top), "frames": 0, "bytes": 0, "folders": []}
    assert _captures.held(folder) == empty
    pictures = [_frame(top, "/", 1), _frame(top, "/people", 2), _frame(top, "/people/night", 3)]
    (top / "yard").mkdir()
    # a person's own file, a hidden folder and a link are none of them
    (top / "people" / "notes.txt").write_text("mine")
    _frame(top, "/.hidden", 4)
    outside = tmp_path / "outside"
    _frame(outside, "/", 5)
    (top / "linked").symlink_to(outside)
    (top / pictures[0].name.replace("01.", "09.")).symlink_to(pictures[0])
    held = _captures.held(folder)
    assert held["frames"] == 3
    assert held["bytes"] == sum(
        p.stat().st_size + p.with_suffix(".json").stat().st_size for p in pictures
    )
    assert held["folders"] == [
        {"path": "/people", "frames": 1},
        {"path": "/people/night", "frames": 1},
        {"path": "/yard", "frames": 0},
    ]


def test_saved_settings_are_written_whole_and_their_folder_is_this_users_alone(
    home: LocalHome,
) -> None:
    folder = make_bundle(home)
    bundle = home.bundle("deployment", "street")
    assert "captures" in SETTINGS_KEYS and bundle.settings()["captures"] is None
    saved = bundle.update_settings(
        {"captures": {"active_capture": {"every_s": 2, "classes": ["car"]}}}
    )
    assert saved["captures"]["active_capture"] == {
        "every_s": 2.0,
        "directory": "/",
        "new_folder_each_run": False,
        "classes": ["car"],
    }
    assert json.loads((folder / "settings.json").read_text())["captures"] == saved["captures"]
    assert stat.S_IMODE((folder / "outputs" / "captures").stat().st_mode) == 0o700
    with pytest.raises(LocalInputError, match="does not find: horse"):
        bundle.update_settings({"captures": {"active_capture": {"classes": ["horse"]}}})
    assert bundle.update_settings({"captures": None})["captures"] is None
    (folder / "settings.json").write_text(
        json.dumps({"captures": {"passive_capture": {"every_s": 0}}})
    )
    assert "every_s` is seconds, 1 to 3600" in str(bundle.settings_error())


def test_a_container_is_given_the_folder_whatever_the_settings_say(home: LocalHome) -> None:
    """A capture (or a file output) turned on while its engine runs is written at once: its folder is there from the start."""
    folder = make_bundle(home, accelerator="cuda")
    (folder / "settings.json").write_text(json.dumps(DEFAULT_SETTINGS))  # as a pull leaves them
    assert _engine.BundleReach.of(folder).outputs == folder / "outputs"


# ------------------------------------------------------------------------------------------------------- the CLI


def test_the_cli_saves_them_and_says_what_is_saved(home: LocalHome) -> None:
    make_bundle(home)
    asked = json.dumps(
        {"passive_capture": {"every_s": 30}, "active_capture": {"classes": ["person"]}}
    )
    done = runner.invoke(
        app, ["local", "deployments", "update", "street", "--captures", asked, "--json"]
    )
    assert done.exit_code == 0, done.output
    said = json.loads(done.stdout)
    assert said["changed"] == ["captures"]
    assert said["settings"]["captures"]["active_capture"]["classes"] == ["person"]
    shown = runner.invoke(app, ["local", "deployments", "update", "street", "--confidence", "0.4"])
    assert "Passive capture: a frame every 30 s" in " ".join(shown.stdout.split())
    refused = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "update",
            "street",
            "--captures",
            '{"passive_capture": {"every_s": 0}}',
        ],
    )
    assert refused.exit_code != 0 and "1 to 3600" in refused.output
    back = runner.invoke(
        app, ["local", "deployments", "update", "street", "--reset", "captures", "--json"]
    )
    assert json.loads(back.stdout)["settings"]["captures"] is None


def test_the_cli_lists_their_folders_and_where_they_are(home: LocalHome) -> None:
    top = _captures.root(make_bundle(home))
    _frame(top, "/people", 1)
    _frame(top, "/people", 2)
    done = runner.invoke(app, ["local", "deployments", "captures", "street", "--json"])
    assert done.exit_code == 0, done.output
    said = json.loads(done.stdout)
    assert (said["frames"], said["folders"]) == (2, [{"path": "/people", "frames": 2}])
    assert said["path"] == str(top) and said["captures"] is None
    table = runner.invoke(app, ["local", "deployments", "captures", "street"])
    assert "/people" in table.stdout
    assert "2 frames, " in table.output and "Saving now: none." in table.output


def test_the_cli_lists_one_folder_of_them_when_asked(home: LocalHome) -> None:
    top = _captures.root(make_bundle(home))
    pictures = [
        _frame(top, at, i) for i, at in enumerate(["/", "/people", "/people/night", "/peoples"])
    ]
    one = ["local", "deployments", "captures", "street", "--directory", "people"]
    said = json.loads(runner.invoke(app, [*one, "--json"]).stdout)
    assert (said["directory"], said["frames"]) == ("/people", 2)
    assert said["folders"] == [
        {"path": "/people", "frames": 1},
        {"path": "/people/night", "frames": 1},
    ]
    assert said["bytes"] == sum(
        p.stat().st_size + p.with_suffix(".json").stat().st_size for p in pictures[1:3]
    )
    assert "/peoples" not in runner.invoke(app, one).output


def test_the_cli_says_when_none_is_saved_yet_and_how_to(home: LocalHome) -> None:
    make_bundle(home)
    none = " ".join(
        runner.invoke(app, ["local", "deployments", "captures", "street"]).output.split()
    )
    assert "street has saved no frame yet." in none and "--captures" in none
    asked = json.dumps({"passive_capture": {}})
    runner.invoke(app, ["local", "deployments", "update", "street", "--captures", asked])
    waiting = " ".join(
        runner.invoke(app, ["local", "deployments", "captures", "street"]).output.split()
    )
    assert "Saving now: Passive capture: a frame every 10 s." in waiting
    assert "--captures" not in waiting, "it saves them already"


def test_a_delete_says_the_captured_frames_go_with_it(home: LocalHome) -> None:
    top = _captures.root(make_bundle(home))
    _frame(top, "/", 1)
    asked = runner.invoke(app, ["local", "deployments", "delete", "street"], input="n\n")
    said = " ".join(asked.output.split())
    assert "street, its runs' logs and its 1 captured frame?" in said
    assert home.bundle("deployment", "street").dir.is_dir(), "refused: nothing is deleted"


class _Platform:
    """The platform as an upload asks it: one dataset, what each of its images holds, and what it was sent."""

    def __init__(self, *, there: bool = True, room: int | None = None) -> None:
        self.held: dict[tuple[str, str], dict[str, Any]] = {}
        self.sent: list[tuple[str, str]] = []
        self.there, self.room = there, room
        self.classes: list[Any] = []
        self.before: Callable[[], None] = lambda: None
        self.datasets = SimpleNamespace(get=self._get, create=self._create, update=self._update)
        self.images = SimpleNamespace(bulk_upload=self._bulk_upload, bulk_tag=self._bulk_tag)

    def _get(self, _dataset: str) -> Any:
        if not self.there:
            raise NotFoundError("no such dataset", status_code=404)
        return SimpleNamespace(name="Yard", classes=list(self.classes))

    def _create(self, dataset: str) -> Any:
        self.there = True
        return SimpleNamespace(name=dataset, classes=[])

    def _update(self, _dataset: str, *, classes: list[Any], classes_base: list[Any]) -> None:
        assert classes_base == self.classes, "merged onto the ones there"
        self.classes = classes

    def _bulk_upload(
        self, _dataset: str, *, file_paths: list[Path], directory: str, annotations: list[Any]
    ) -> Any:
        self.before()
        assert 0 < len(file_paths) == len(annotations) <= _captures.UPLOAD_AT_ONCE
        done, failed = [], []
        for path, found in zip(file_paths, annotations, strict=True):
            key = (directory, path.name)
            assert {a.name for a in found} <= {c.name for c in self.classes}, "its classes first"
            if key in self.held:
                error = f"Image '{path.name}' already exists in directory '{directory}'"
            elif self.room is not None and len(self.held) >= self.room:
                error = "Your plan's image limit is reached."
            else:
                path.read_bytes()
                self.sent.append(key)
                self.held[key] = {"names": [a.name for a in found], "tags": []}
                done.append(SimpleNamespace(id=f"{directory}:{path.name}", filename=path.name))
                continue
            failed.append(SimpleNamespace(filename=path.name, error=error))
        return SimpleNamespace(succeeded=done, failed=failed)

    def _bulk_tag(
        self, _dataset: str, images: list[str], *, tags: Sequence[str], create_classes: bool
    ) -> None:
        assert create_classes, "the app's Tags panel lists the tag classes"
        for image in images:
            self.held[tuple(image.split(":", 1))]["tags"] = list(tags)  # type: ignore[index]


@pytest.fixture
def platform(monkeypatch: pytest.MonkeyPatch) -> _Platform:
    made = _Platform()
    monkeypatch.setattr("pictograph.cli._client.get_client", lambda _key=None: made)
    return made


def _upload(*more: str) -> Any:
    return runner.invoke(
        app,
        ["local", "deployments", "captures", "street", "--upload", "Yard", "--json", *more],
    )


def test_they_are_uploaded_each_in_its_folder_with_what_was_found_in_it(
    home: LocalHome, platform: _Platform
) -> None:
    top = _captures.root(make_bundle(home))
    first, second = _frame(top, "/people", 1), _frame(top, "/", 2, found=0)
    # a person's own picture beside them, and a link to one, are none of the run's: never sent
    (top / "people" / "holiday.jpg").write_bytes(b"\xff\xd8\xffmine")
    (top / "20261226T180008.345Z-000008.jpg").symlink_to(top / "people" / "holiday.jpg")
    platform.there = False
    done = _upload()
    assert done.exit_code == 0, done.output
    said = json.loads(done.stdout)
    assert said == {
        "dataset": "Yard",
        "images_uploaded": 2,
        "images_skipped": 0,
        "annotated": 1,
        "failures": [],
    }
    assert platform.held == {
        ("/", second.name): {"names": [], "tags": []},
        ("/people", first.name): {"names": ["car"], "tags": []},
    }
    assert [(c.name, c.type) for c in platform.classes] == [("car", "bbox")]
    # one folder of them keeps its place, and one that holds none is said
    platform.held.clear()
    assert _upload("-d", "people").exit_code == 0
    assert list(platform.held) == [("/people", first.name)]
    none = _upload("-d", "/yard")
    assert none.exit_code != 0 and "No captured frame in /yard" in none.output


def test_what_a_person_corrected_in_the_dataset_is_never_written_over(
    home: LocalHome, platform: _Platform
) -> None:
    """Uploaded, corrected there, uploaded again for the newer frames: only those are sent (2026-12-26: a second upload would
    have put the model's own labels back over every one a person had corrected)."""
    top = _captures.root(make_bundle(home))
    first = _frame(top, "/people", 1)
    assert _upload().exit_code == 0
    platform.held["/people", first.name]["names"] = ["person", "person"]
    platform.sent.clear()
    second = _frame(top, "/people", 2)
    again = json.loads(_upload().stdout)
    assert (again["images_uploaded"], again["images_skipped"], again["annotated"]) == (1, 1, 1)
    assert platform.sent == [("/people", second.name)]
    assert platform.held["/people", first.name]["names"] == ["person", "person"]


def test_one_let_go_as_they_are_uploaded_never_arrives_without_its_labels(
    home: LocalHome, platform: _Platform, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run at its budget lets the oldest go meanwhile: gone before its turn it is not sent, and one sent has its record."""
    top = _captures.root(make_bundle(home))
    pictures = [_frame(top, "/", i) for i in range(6)]
    monkeypatch.setattr(_captures, "UPLOAD_AT_ONCE", 2)

    def lets_go() -> None:
        for gone in pictures[2:4]:
            gone.unlink(missing_ok=True)
            gone.with_suffix(".json").unlink(missing_ok=True)

    platform.before = lets_go
    said = json.loads(_upload().stdout)
    assert (said["images_uploaded"], said["annotated"], said["failures"]) == (4, 4, [])
    assert [name for _at, name in platform.sent] == [p.name for p in pictures[:2] + pictures[4:]]


def test_a_classifiers_labels_are_the_images_tags(home: LocalHome, platform: _Platform) -> None:
    top = _captures.root(make_bundle(home))
    for i, label in enumerate(["night", "night", "day"]):
        _frame(top, "/", i, record=json.dumps({"annotations": [], "image_tags": [label]}))
    said = json.loads(_upload().stdout)
    assert (said["images_uploaded"], said["annotated"]) == (3, 3)
    assert [v["tags"] for v in platform.held.values()] == [["night"], ["night"], ["day"]]


def test_what_could_not_be_uploaded_is_said_and_the_rest_goes_on(
    home: LocalHome, platform: _Platform
) -> None:
    top = _captures.root(make_bundle(home))
    broken = _frame(top, "/", 1, record="{not json")
    kept, refused = _frame(top, "/", 2), _frame(top, "/", 3)
    platform.room = 2
    done = _upload()
    said = json.loads(done.stdout)
    assert (said["images_uploaded"], said["annotated"]) == (2, 1)
    assert [f["filename"] for f in said["failures"]] == [broken.name, refused.name]
    assert "record cannot be read" in said["failures"][0]["reason"]
    assert "image limit" in said["failures"][1]["reason"]
    assert ("/", kept.name) in platform.held and done.exit_code != 0


def test_offline_nothing_is_uploaded(home: LocalHome, monkeypatch: pytest.MonkeyPatch) -> None:
    _frame(_captures.root(make_bundle(home)), "/", 1)
    monkeypatch.setenv("PICTOGRAPH_LOCAL_MODE", "offline")
    monkeypatch.setattr(
        "pictograph.cli._client.get_client", lambda _key=None: pytest.fail("asked the platform")
    )
    done = runner.invoke(app, ["local", "deployments", "captures", "street", "--upload", "Yard"])
    assert done.exit_code != 0 and "offline" in done.output.lower()


# ------------------------------------------------------------------------------------------------------- the hub


def _opener(folder: Path, script: str) -> str:
    """A device's own opener, standing in for ``xdg-open``."""
    made = folder / "opener"
    made.write_text(f"#!/bin/sh\n{script}\n")
    made.chmod(0o755)
    return str(made)


def test_a_file_manager_that_stays_in_front_of_its_opener_never_holds_the_page(
    home: LocalHome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``xdg-open`` may become the file manager itself, which ends as its window is closed: opened, all the same."""
    bundle = make_bundle(home)
    _captures.root(bundle).mkdir(parents=True)
    opened = tmp_path / "opened"
    stays = _opener(tmp_path, f'echo "$1" > {opened}; sleep 30')
    monkeypatch.setattr(_hub, "_opener", lambda: stays)
    monkeypatch.setattr(_hub, "OPENED_WITHIN_S", 0.5)
    began = time.monotonic()
    assert _hub.open_captures(home.bundle("deployment", "street"))["path"]
    assert time.monotonic() - began < 10
    assert opened.read_text().strip() == str(_captures.root(bundle))


def test_the_hub_says_what_they_hold_and_opens_their_folder(
    home: LocalHome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    top = _captures.root(make_bundle(home))
    ran = tmp_path / "ran"
    opener: dict[str, str | None] = {"is": _opener(tmp_path, f'echo "$1" >> {ran}')}
    monkeypatch.setattr(_hub, "_opener", lambda: opener["is"])
    with Hub(home, port=0) as hub:
        path = "/api/local/bundles/deployment/street/captures"
        assert call(hub, "GET", path).json()["frames"] == 0
        gone = call(hub, "POST", f"{path}/open")
        assert gone.status == 404 and "captured no frame yet" in gone.json()["detail"]
        _frame(top, "/people", 1)
        said = call(hub, "GET", path).json()
        assert said["folders"] == [{"path": "/people", "frames": 1}] and said["path"] == str(top)
        assert call(hub, "POST", f"{path}/open").json() == {"path": str(top)}
        assert ran.read_text().splitlines() == [str(top)]
        for none in (_opener(tmp_path, "exit 3"), None):  # it says it cannot, or there is none
            opener["is"] = none
            refused = call(hub, "POST", f"{path}/open")
            assert refused.status == 409 and str(top) in refused.json()["detail"]
        assert call(hub, "GET", f"{path}/open").status == 405
        saved = call(
            hub,
            "PATCH",
            "/api/local/bundles/deployment/street",
            body={"settings": {"captures": {"passive_capture": {"every_s": 5}}}},
        )
        assert saved.json()["settings"]["captures"]["passive_capture"]["every_s"] == 5.0
