"""A local bundle and the home it is kept in: names a folder takes, sources, settings, its classes and look, what the
hub says of it, and the home's list, get, delete and runs."""

from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import Any

import pytest

from pictograph.local import Bundle, LocalHome, LocalInputError, LocalNotFoundError
from pictograph.local._bundle import (
    DEFAULT_LOG_BUDGET,
    MIN_LOG_BUDGET,
    check_kind,
    check_name,
    check_settings,
    check_source,
    default_name,
    is_file_source,
    read_json,
    write_json,
)
from pictograph.local._store import home_root
from tests.unit.local.helpers import make_bundle, write_run
from tests.unit.local.logwriter import envelope


@pytest.mark.parametrize("name", ["street", "Swift Falcon", "dock-gate (2)", "camión"])
def test_a_local_name_is_a_folders_name(name: str) -> None:
    assert check_name(name) == name


@pytest.mark.parametrize(
    "name", ["", "  ", ".", "..", ".hidden", "a/b", "a\\b", "tab\tname", "x" * 201, None]
)
def test_anything_a_folder_cannot_be_named_is_refused(name: object) -> None:
    with pytest.raises(LocalInputError, match="cannot be a local name"):
        check_name(name)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["a:b", "street:/tmp", "Line 2: entrance"])
def test_a_name_holding_a_colon_is_refused_and_a_pulled_one_loses_it(name: str) -> None:
    """A CUDA bundle's folder is handed to Docker, whose volume words a ':' splits. A name given with
    one is refused in words; the name a pull takes from the platform makes it a '-'."""
    with pytest.raises(LocalInputError, match="no '/', '\\\\' or ':'"):
        check_name(name)
    assert ":" not in default_name(name) and check_name(default_name(name)) == default_name(name)
    assert default_name("Line 2: entrance") == "Line 2- entrance"


#: An address's query as it is shown: a key named for a credential, or a value too long to be a camera's setting, hidden.
SHOWN_QUERIES = [
    ("rtsp://cam/live?token=abc", "rtsp://cam/live?token=***"),
    ("rtsp://cam/live?channel=1&subtype=0", "rtsp://cam/live?channel=1&subtype=0"),
    (
        "rtsp://cam/live?channel=1&Access_Token=abc&subtype=0",
        "rtsp://cam/live?channel=1&Access_Token=***&subtype=0",
    ),
    ("https://cam/hls.m3u8?X-Goog-Signature=abc", "https://cam/hls.m3u8?X-Goog-Signature=***"),
    ("rtsp://u:p@cam/live?user=u&pwd=p", "rtsp://u:***@cam/live?user=u&pwd=***"),
    ("rtsp://cam/live?id=" + "a" * 17, "rtsp://cam/live?id=***"),
    ("rtsp://cam/live?id=" + "a" * 16, "rtsp://cam/live?id=" + "a" * 16),
    (
        "rtsp://cam/live?token=a:b.c: no frame for 10 s (tried 3x).",
        "rtsp://cam/live?token=***: no frame for 10 s (tried 3x).",
    ),
]


def test_a_source_is_shown_with_its_password_hidden_and_kept_whole() -> None:
    """Wherever a source is shown, an address's password is not; what is kept keeps it."""
    with pytest.raises(LocalInputError) as refused:
        check_source("rtsp://admin:s3cret@cam:port/live")
    assert "s3cret" not in refused.value.message and "admin:***@cam" in refused.value.message
    from pictograph.local._bundle import shown

    assert shown("rtsp://admin:s3cret@10.0.0.5:554/live") == "rtsp://admin:***@10.0.0.5:554/live"
    assert shown("rtsps://admin:p@ss@cam/live") == "rtsps://admin:***@cam/live", (
        "the password runs to its last @"
    )
    assert shown("rtsp://:s3cret@cam/live") == "rtsp://:***@cam/live"
    assert shown("RTSP://Admin:x:y@cam/live?a=b") == "RTSP://Admin:***@cam/live?a=b"
    for kept in (
        "rtsp://admin@cam/live",
        "rtsp://cam:554/live",
        "camera:1",
        "/videos/a:b@c.mp4",
        "camera",
    ):
        assert shown(kept) == kept, kept
    assert shown(None) is None
    for given, seen in SHOWN_QUERIES:
        assert shown(given) == seen, given
    said = "could not open rtsp://a:b@cam/x, then rtsp://c:d@cam2:8554/y"
    assert shown(said) == "could not open rtsp://a:***@cam/x, then rtsp://c:***@cam2:8554/y"


def test_a_bundles_paths_resolve_inside_its_folder(home: LocalHome, tmp_path: Path) -> None:
    """A bundle.json naming a file elsewhere on the device - its spec, its configs, by an absolute
    path, a '..' or a link out - is unreadable in words, never read."""
    (tmp_path / "outside.json").write_text(json.dumps({"secret": True}))
    folder = make_bundle(home)
    (folder / "escape.json").symlink_to(tmp_path / "outside.json")
    for key, value in (
        ("spec", "../../../outside.json"),
        ("configs", str(tmp_path / "outside.json")),
        ("spec", "escape.json"),
        ("configs", "."),
    ):
        manifest = json.loads((folder / "bundle.json").read_text())
        (folder / "bundle.json").write_text(json.dumps({**manifest, key: value}))
        with pytest.raises(LocalInputError, match="is not inside its folder") as refused:
            home.bundle("deployment", "street")
        assert refused.value.code == "unreadable_bundle"
        assert home.bundles() == [], "listed never: `get` says why"
        (folder / "bundle.json").write_text(json.dumps(manifest))
    assert home.bundle("deployment", "street").spec() == {"version": 1, "name": "local-street"}
    from pictograph.local._bundle import inside

    assert (
        inside(folder, "models/street-detector")
        == (folder / "models" / "street-detector").resolve()
    )
    with pytest.raises(LocalInputError):
        inside(folder, "models/..")


def test_a_pulled_bundles_name_is_its_platform_name_made_a_folders() -> None:
    assert default_name("Dock / Gate") == "Dock - Gate"
    assert default_name(".secret") == "secret"
    with pytest.raises(LocalInputError):
        default_name("///")


def test_a_kind_is_a_deployment_or_a_workflow() -> None:
    assert check_kind("workflow") == "workflow"
    with pytest.raises(LocalInputError, match="not 'model'"):
        check_kind("model")


def test_a_source_is_a_camera_a_stream_or_a_file(tmp_path: Path) -> None:
    video = tmp_path / "street.mp4"
    video.write_bytes(b"x")
    assert check_source("camera") == "camera" and check_source("camera:2") == "camera:2"
    assert check_source("rtsp://cam/live") == "rtsp://cam/live"
    assert check_source(str(video)) == str(video.resolve())
    assert check_source(None) is None
    assert check_source(str(tmp_path / "later.mp4"), must_exist=False) == str(
        tmp_path / "later.mp4"
    )
    for bad, words in [
        ("", "Name a source"),
        ("http://x/y", "not a source"),
        (str(tmp_path / "no.mp4"), "no file"),
        ("x" * 5000, "4096"),
    ]:
        with pytest.raises(LocalInputError, match=words):
            check_source(bad)
    assert (
        is_file_source(str(video))
        and not is_file_source("camera:1")
        and not is_file_source("rtsp://x")
    )


def test_settings_take_only_what_they_know(tmp_path: Path) -> None:
    video = tmp_path / "a.mp4"
    video.write_bytes(b"x")
    assert check_settings(
        {"confidence": 0.4, "max_rate": 30, "source": str(video), "log_budget_bytes": 1 << 30}
    ) == {
        "confidence": 0.4,
        "max_rate": 30.0,
        "source": str(video.resolve()),
        "log_budget_bytes": 1 << 30,
    }
    assert check_settings({"confidence": None, "log_budget_bytes": None}) == {
        "confidence": None,
        "log_budget_bytes": DEFAULT_LOG_BUDGET,
    }
    for bad, words in [
        ([], "is an object"),
        ({"fps": 1}, "Unknown setting"),
        ({"confidence": 2}, "between 0 and 1"),
        ({"confidence": True}, "between 0 and 1"),
        ({"max_rate": 0}, "more than 0"),
        ({"source": 5}, "is text"),
        ({"log_budget_bytes": 0}, "at least 16777216"),
        ({"log_budget_bytes": 1.5e9}, "whole number"),
        ({"log_budget_bytes": (16 << 20) - 1}, "at least 16777216"),
    ]:
        with pytest.raises(LocalInputError, match=words):
            check_settings(bad)
    # what is said is what is kept: under 128 MiB it was raised to it, and nobody was told
    assert MIN_LOG_BUDGET == 16 << 20
    for budget in (MIN_LOG_BUDGET, round(0.1 * (1 << 30))):
        assert check_settings({"log_budget_bytes": budget}) == {"log_budget_bytes": budget}


def test_json_is_written_whole_and_read_back(tmp_path: Path) -> None:
    write_json(tmp_path / "x.json", {"b": 1, "a": [1]})
    assert read_json(tmp_path / "x.json") == {"a": [1], "b": 1}
    assert read_json(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(LocalInputError, match="cannot be read"):
        read_json(tmp_path / "bad.json")
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "bad.json",
        "x.json",
    ]  # no temporary file left


def test_a_bundle_says_how_its_poses_joints_are_joined(home: LocalHome) -> None:
    folder = make_bundle(home)
    assert home.bundle("deployment", "street").skeletons() == {}
    person = {"nodes": [{"name": "nose"}, {"name": "neck"}], "edges": [[0, 1]]}
    hand = {"nodes": [{"name": "wrist"}, {"name": "thumb"}], "edges": [[0, 1]]}
    trained = [{"person": person}, {"hand": hand, "person": hand}, None, "?"]
    configs = [{"training": {"keypoint_templates": t}} for t in trained]
    (folder / "configs.json").write_text(json.dumps([{}, {"training": None}, *configs]))
    # a workflow of two pose models: a name both have is the first model's
    assert home.bundle("deployment", "street").skeletons() == {"person": person, "hand": hand}


@pytest.mark.parametrize(
    ("proof", "says"),
    [
        # a program made for both chips: this Mac proved it on its Neural Engine, and runs it there
        ({"passed": True, "compute_units": "cpuAndNeuralEngine"}, "cpuAndNeuralEngine"),
        # an M1's own word, an engine before 0.1.10 (it said none), a file cut short, and no proof yet
        ({"passed": True, "compute_units": "cpuAndGPU"}, "cpuAndGPU"),
        ({"passed": True}, "cpuAndGPU"),
        ([], "cpuAndGPU"),
        (None, "cpuAndGPU"),
    ],
)
def test_a_model_runs_on_the_chip_this_device_proved_it_on(
    home: LocalHome, proof: Any, says: str
) -> None:
    folder = make_bundle(home)
    manifest = json.loads((folder / "bundle.json").read_text())
    manifest["models"][0].update(sha256="AB" * 32, compute_units="cpuAndGPU")
    (folder / "bundle.json").write_text(json.dumps(manifest))
    if proof is not None:
        kept = home.programs_dir / ("ab" * 32)
        kept.mkdir(parents=True)
        (kept / "proof.json").write_text(json.dumps(proof))
    bundle = home.bundle("deployment", "street")
    assert [m["compute_units"] for m in bundle.summary()["models"]] == [says]
    assert [b.model_summaries()[0]["compute_units"] for b in home.bundles()] == [says]
    assert bundle.models[0]["compute_units"] == "cpuAndGPU", (
        "the bundle goes to another device as it came"
    )


def test_a_program_named_by_no_sha256_is_never_looked_for(home: LocalHome) -> None:
    folder = make_bundle(home)
    manifest = json.loads((folder / "bundle.json").read_text())
    manifest["models"][0].update(sha256="../../elsewhere", compute_units="cpuAndGPU")
    (folder / "bundle.json").write_text(json.dumps(manifest))
    (home.root / "elsewhere").mkdir()
    (home.root / "elsewhere" / "proof.json").write_text('{"compute_units": "all"}')
    assert home.bundle("deployment", "street").model_summaries()[0]["compute_units"] == "cpuAndGPU"


def test_a_bundle_says_what_it_is(home: LocalHome) -> None:
    make_bundle(home, settings={"confidence": 0.3})
    bundle = home.bundle("deployment", "street")
    assert bundle.accelerator == "silicon" and bundle.precision == "fp16"
    assert bundle.source == {"type": "deployment", "id": "dep-1", "name": "Street"}
    assert bundle.classes() == [
        {"name": "car", "color": "#ed3e49"},
        {"name": "person", "color": "#00e5ff"},
    ]
    summary = bundle.summary(running=True)
    assert summary["models"] == [
        {
            "name": "street-detector",
            "model_type": "object_detection",
            "architecture": "RF-DETR Nano",
            "version": 3,
            "precision": "fp16",
            "compute_units": "cpuAndNeuralEngine",
        }
    ]
    assert summary["running"] is True and summary["pulled_at"] == "2026-11-29T10:00:00Z"
    detail = bundle.detail()
    assert detail["settings"] == {
        "confidence": 0.3,
        "max_rate": None,
        "source": None,
        "camera_format": None,
        "log_budget_bytes": DEFAULT_LOG_BUDGET,
        "outputs": None,
        "health": None,
        "captures": None,
    }
    assert (
        detail["visualization"]["class_seed"] == ["car", "person"]
        and detail["inference_config"] is None
    )
    assert bundle.update_settings({"max_rate": 12})["max_rate"] == 12.0
    assert json.loads((bundle.dir / "settings.json").read_text())["confidence"] == 0.3
    ctx = bundle.context()
    assert ctx.deployment == "street" and ctx.workflow is None
    assert ctx.model_version == 3 and ctx.model_precision == "fp16" and ctx.environment == "local"
    assert "Bundle(" in repr(bundle)


def test_a_workflows_lines_and_zones_are_said_as_its_frames_count_them(home: LocalHome) -> None:
    """The page's Counts: each line and zone by the id its frames' ``measures`` carry, numbered by kind in the
    workflow's order as the cloud numbers them (L1, P1), a zone counting who is inside unless it times them."""
    folder = make_bundle(home, "workflow", "counts")
    spec = json.loads((folder / "spec.json").read_text())
    spec["measures"] = [
        {"id": "m0", "kind": "line", "name": "Gate", "color": "#38bdf8", "polyline": {"path": []}},
        {"id": "m1", "kind": "zone", "name": "Dock", "measure": "dwell", "color": "#a78bfa"},
        {"id": "m2", "kind": "line", "name": ""},
        {"id": "m3", "kind": "zone", "name": "Yard", "measure": "occupancy", "color": 7},
        {"kind": "line", "name": "no id"},
        "not a measure",
    ]
    (folder / "spec.json").write_text(json.dumps(spec))
    said = home.bundle("workflow", "counts").detail()["measures"]
    keys = ("id", "name", "kind", "measure", "label", "color")
    assert [tuple(m[k] for k in keys) for m in said] == [
        ("m0", "Gate", "line", "line_cross", "L1", "#38bdf8"),
        ("m1", "Dock", "zone", "dwell", "P1", "#a78bfa"),
        ("m2", "L2", "line", "line_cross", "L2", None),
        ("m3", "Yard", "zone", "occupancy", "P2", None),
    ]
    make_bundle(home)
    detail = home.bundle("deployment", "street").detail()
    assert (detail["measures"], detail["conditions"], detail["calculated"]) == ([], [], [])


def test_a_workflows_answers_are_said_as_its_bundle_names_them(home: LocalHome) -> None:
    """The page names what the frames say (``conditions``, ``calculated``) as the platform named them at the pull."""
    queue = {
        "name": "queue",
        "node_id": "n1",
        "label": "Condition",
        "cases": [{"handle": "true", "name": "Long"}, {"handle": "false", "name": "False"}],
    }
    fill = {"name": "fill", "node_id": "n2", "label": "Fill", "unit": "%", "decimals": 1}
    folder = make_bundle(home, "workflow", "counts")
    manifest = json.loads((folder / "bundle.json").read_text())
    manifest.update(conditions=[queue, "odd"], calculated=[fill])
    (folder / "bundle.json").write_text(json.dumps(manifest))
    detail = home.bundle("workflow", "counts").detail()
    assert (detail["conditions"], detail["calculated"]) == ([queue], [fill])


def test_a_settings_file_an_editor_left_broken_reads_as_the_defaults_and_a_change_fixes_it(
    home: LocalHome,
) -> None:
    """A trailing comma left by an editor: the bundle still reads (its settings the defaults, and why said), and a
    change - ``update --reset``, the page's Configuration - writes a whole file again (the engine refuses the broken
    one in its own words, and runs nothing on it)."""
    folder = make_bundle(home, name="street")
    (folder / "settings.json").write_text('{"confidence": 0.5, "max_rate": 5,}')
    bundle = home.bundle("deployment", "street")
    assert bundle.settings() == {
        "confidence": None,
        "max_rate": None,
        "source": None,
        "camera_format": None,
        "log_budget_bytes": DEFAULT_LOG_BUDGET,
        "outputs": None,
        "health": None,
        "captures": None,
    }
    assert "settings.json is not JSON" in (bundle.settings_error() or "")
    assert bundle.detail()["settings"]["confidence"] is None
    assert bundle.update_settings({"confidence": None})["confidence"] is None
    assert (
        json.loads((folder / "settings.json").read_text())["log_budget_bytes"] == DEFAULT_LOG_BUDGET
    )
    assert bundle.settings_error() is None
    (folder / "settings.json").write_text("[1, 2]")
    assert (
        "not a JSON object" in (bundle.settings_error() or "")
        and bundle.settings()["max_rate"] is None
    )


def test_a_value_no_engine_takes_is_refused_until_the_change_sets_or_resets_it(
    home: LocalHome, tmp_path: Path
) -> None:
    """``"max_rate": "fast"`` makes the engine refuse the whole file: a change to another key is refused in words (it
    used to be written back beside the bad value, and said the running run took it); a change that sets or resets the
    key is taken."""
    folder = make_bundle(home, name="street", settings={"max_rate": "fast", "confidence": 0.3})
    bundle = home.bundle("deployment", "street")
    assert bundle.settings_error() == (
        f"{folder / 'settings.json'}: max_rate is results per second, more than 0, or null, not 'fast'"
    )
    with pytest.raises(LocalInputError, match=r"settings\.json says max_rate is 'fast'") as refused:
        bundle.update_settings({"confidence": 0.6})
    assert refused.value.code == "invalid_settings"
    assert "--reset max-rate" in (refused.value.fix or "")
    assert json.loads((folder / "settings.json").read_text()) == {
        "max_rate": "fast",
        "confidence": 0.3,
    }
    assert bundle.update_settings({"confidence": 0.6, "max_rate": 5})["max_rate"] == 5.0
    (folder / "settings.json").write_text(json.dumps({"max_rate": "fast"}))
    assert bundle.update_settings({"max_rate": None})["max_rate"] is None  # --reset max-rate
    for bad, key in [
        ({"confidence": 2}, "confidence"),
        ({"confidence": True}, "confidence"),
        ({"max_rate": 0}, "max_rate"),
        ({"max_rate": 20_000}, "max_rate"),
        ({"source": 5}, "source"),
        ({"camera_format": "fast"}, "camera_format"),
        ({"camera_format": 30}, "camera_format"),
        ({"log_budget_bytes": 1.5}, "log_budget_bytes"),
        ({"log_budget_bytes": 0}, "log_budget_bytes"),
        ({"log_budget_bytes": (16 << 20) - 1}, "log_budget_bytes"),
        ({"log_budget_bytes": float("inf")}, "log_budget_bytes"),
    ]:
        (folder / "settings.json").write_text(json.dumps(bad))
        with pytest.raises(LocalInputError, match=f"says {key} is"):
            bundle.update_settings({"source": None} if key != "source" else {"confidence": 0.5})
    # what the engines take is never refused: a whole budget written as a decimal, a source file since moved away
    # (only a change's own source must be there), an empty camera format (the default)
    gone = tmp_path / "moved-away.mp4"
    (folder / "settings.json").write_text(
        json.dumps({"log_budget_bytes": 2e9, "source": str(gone), "camera_format": ""})
    )
    assert bundle.settings_error() is None
    saved = bundle.update_settings({"confidence": 0.4})
    assert saved["source"] == str(gone) and saved["log_budget_bytes"] == 2e9


def test_a_bundle_the_engine_made_reads_with_the_specs_look_and_the_default_settings(
    home: LocalHome,
) -> None:
    folder = home.kind_dir("deployment") / "bench"
    folder.mkdir(parents=True)
    (folder / "bundle.json").write_text(
        json.dumps(
            {
                "version": 1,
                "kind": "deployment",
                "name": "bench",
                "spec": "spec.json",
                "configs": "configs.json",
                "models": [
                    {
                        "name": "m",
                        "coreml": "models/m/model.mlmodelc",
                        "compute_units": "cpuAndNeuralEngine",
                        "precision": "fp16",
                    }
                ],
            }
        )
    )
    (folder / "spec.json").write_text(
        json.dumps(
            {
                "outputs": {
                    "visualization": {
                        "class_colors": {"bus": "#4363d8"},
                        "class_seed": ["bus"],
                        "draw": {},
                        "codec": "h264",
                    }
                }
            }
        )
    )
    (folder / "configs.json").write_text(
        json.dumps(
            [
                {
                    "_pictograph": {
                        "class_names": ["bus", "car"],
                        "model_type": "object_detection",
                        "architecture": "RF-DETR Nano",
                    }
                }
            ]
        )
    )
    bundle = home.bundle("deployment", "bench")
    assert bundle.accelerator == "silicon"
    assert bundle.source == {"type": None, "id": None, "name": None}
    assert bundle.visualization() == {
        "class_colors": {"bus": "#4363d8"},
        "class_seed": ["bus"],
        "draw": {},
    }
    assert bundle.classes() == [{"name": "bus", "color": "#4363d8"}, {"name": "car", "color": None}]
    assert bundle.settings()["log_budget_bytes"] == DEFAULT_LOG_BUDGET
    assert bundle.model_summaries()[0]["architecture"] == "RF-DETR Nano"


def test_a_workflows_names_reach_its_records(home: LocalHome) -> None:
    make_bundle(
        home,
        "workflow",
        "gate",
        extra={
            "events": [
                {
                    "trigger": "crossing-1",
                    "name": "Crossing · Gate",
                    "kind": "crossing",
                    "measure": "m0",
                },
                {"name": "no trigger"},
            ],
            "measures": [{"id": "m0", "name": "Gate"}, {"name": "no id"}],
        },
    )
    ctx = home.bundle("workflow", "gate").context()
    assert ctx.workflow == "gate" and ctx.deployment is None
    assert ctx.event_names == {"crossing-1": {"name": "Crossing · Gate", "kind": "crossing"}}
    assert ctx.measure_names == {"m0": "Gate"} and ctx.own_measure == {"crossing-1": "m0"}
    assert ctx.models == {"street-detector": {"version": 3, "precision": "fp16"}}


def test_the_home_lists_gets_and_deletes(home: LocalHome) -> None:
    make_bundle(home, "deployment", "b")
    make_bundle(home, "deployment", "a")
    make_bundle(home, "workflow", "w")
    (home.kind_dir("deployment") / ".a.pull-1234").mkdir()
    (home.kind_dir("deployment") / "broken").mkdir()
    (home.kind_dir("deployment") / "broken" / "bundle.json").write_text("[]")
    assert [(b.kind, b.name) for b in home.bundles()] == [
        ("deployment", "a"),
        ("deployment", "b"),
        ("workflow", "w"),
    ]
    assert [b.name for b in home.bundles("workflow")] == ["w"]
    with pytest.raises(LocalNotFoundError, match="no local deployment named 'zzz'"):
        home.bundle("deployment", "zzz")
    with pytest.raises(LocalInputError, match="is not a bundle"):
        home.bundle("deployment", "broken")
    write_run(
        home,
        "r1",
        [
            (
                envelope("frames", 1, [{"type": "frame", "ts": "2026-11-29T16:00:00Z"}]),
                "2026-11-29T16:00:01.000Z",
            )
        ],
        name="a",
    )
    assert [r.id for r in home.runs("deployment", "a")] == ["r1"]
    assert home.run("deployment", "a").id == "r1" and home.run("deployment", "a", "r1").id == "r1"
    with pytest.raises(LocalNotFoundError, match="no run 'r9'"):
        home.run("deployment", "a", "r9")
    with pytest.raises(LocalNotFoundError, match="no log yet"):
        home.run("deployment", "b")
    assert home.delete("deployment", "a", logs=False) == {
        "kind": "deployment",
        "name": "a",
        "deleted": True,
        "logs_deleted": False,
    }
    assert home.logs_dir("deployment", "a").is_dir()
    make_bundle(home, "deployment", "a")
    assert home.delete("deployment", "a")["logs_deleted"] is True
    assert not home.logs_dir("deployment", "a").exists()
    assert "LocalHome(" in repr(home)


def test_the_home_is_the_environments_else_the_users(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PICTOGRAPH_LOCAL_HOME", str(tmp_path / "elsewhere"))
    assert home_root() == tmp_path / "elsewhere"
    monkeypatch.delenv("PICTOGRAPH_LOCAL_HOME")
    assert home_root() == Path.home() / ".pictograph" / "local"
    assert isinstance(Bundle, type)


def test_the_mode_is_connected_until_switched_and_kept_in_the_homes_config(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline or connected, one switch for the device: a new home is connected (it pulls first); the switch is kept
    in config.json, written whole, beside whatever else the file holds."""
    from pictograph.local import LocalConflictError

    monkeypatch.delenv("PICTOGRAPH_LOCAL_MODE", raising=False)
    assert home.mode() == "connected" and not home.offline
    home.root.mkdir(parents=True, exist_ok=True)
    home.config_path.write_text(json.dumps({"kept": 1}))
    assert home.set_mode("offline") == "offline" and home.offline
    assert json.loads(home.config_path.read_text()) == {"kept": 1, "mode": "offline"}
    with pytest.raises(LocalConflictError) as refused:
        home.require_connected("Pulling")
    assert refused.value.code == "offline" and "Pulling needs the network" in refused.value.message
    home.set_mode("connected")
    home.require_connected("Pulling")
    with pytest.raises(LocalInputError, match="offline or connected"):
        home.set_mode("airgapped")


def test_an_air_gapped_install_holds_its_mode_and_a_typo_is_refused(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PICTOGRAPH_LOCAL_MODE holds the device whatever the switch says, and the switch cannot move it; a value it
    cannot read is refused, never guessed (a typo must not decide whether an air-gapped device reaches out)."""
    from pictograph.local import LocalConflictError

    home.root.mkdir(parents=True, exist_ok=True)
    home.config_path.write_text(json.dumps({"mode": "connected"}))
    monkeypatch.setenv("PICTOGRAPH_LOCAL_MODE", "Offline")
    assert home.mode() == "offline" and home.mode_lock() == "offline"
    assert home.set_mode("offline") == "offline", "the mode it is held in may be set"
    with pytest.raises(LocalConflictError) as held:
        home.set_mode("connected")
    assert held.value.code == "mode_locked"
    assert json.loads(home.config_path.read_text())["mode"] == "offline"
    monkeypatch.setenv("PICTOGRAPH_LOCAL_MODE", "ofline")
    with pytest.raises(LocalInputError, match="offline or connected, not 'ofline'"):
        home.mode()


@pytest.mark.parametrize(
    "bad",
    [
        "rtsp://cam/live\x00ExecStart=\x00ExecStart=/bin/sh",
        "rtsp://cam/live\nExecStart=/bin/sh",
        "/tmp/street\x1b[2J.mp4",
        "camera:1\x00x",
        "rtsp://cam/\x85x",
        "rtsp:///live",
        "rtsp://cam:port/live",
        "rtsp://cam/my live",
        "rtsp://[::1/live",
    ],
)
def test_a_source_a_unit_could_not_hold_or_naming_no_stream_is_refused(bad: str) -> None:
    """A service's source is written into its unit: a NUL or a line break there would end the line and start a
    directive of its own. A stream's address names a host (and a number for a port), with no space."""
    with pytest.raises(LocalInputError) as refused:
        check_source(bad, must_exist=False)
    assert refused.value.code == "invalid_source"


def test_a_streams_address_with_its_password_is_taken_as_written() -> None:
    url = "rtsp://viewer:p%40ss@10.0.0.20:554/live?channel=1"
    assert check_source(url, must_exist=False) == url
    assert check_source("rtsps://cam.local/stream", must_exist=False) == "rtsps://cam.local/stream"


def test_what_the_home_keeps_is_this_users_alone(tmp_path: Path) -> None:
    """A source's address can carry a camera's password and a run's log says what its camera saw: the home is made
    0700 and what it writes 0600."""
    home = LocalHome(tmp_path / "home")
    logs = home.make(home.logs_dir("deployment", "Street"))
    assert logs.is_dir() and stat.S_IMODE(home.root.stat().st_mode) == 0o700
    write_json(home.root / "settings.json", {"source": "rtsp://viewer:secret@cam/live"})
    assert stat.S_IMODE((home.root / "settings.json").stat().st_mode) == 0o600
    other = LocalHome(tmp_path / "other")
    other.set_mode("offline")
    assert stat.S_IMODE(other.root.stat().st_mode) == 0o700
    assert stat.S_IMODE(other.config_path.stat().st_mode) == 0o600
