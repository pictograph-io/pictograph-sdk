"""What the workflow builder asks of a Linux + CUDA device: its engine's image, run by Docker, compiles a graph and takes a
picture of a source. Docker is a stand-in that refuses what Docker and a container refuse (``fake_docker.py``)."""

from __future__ import annotations

import json
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from pictograph.local import LocalHome, _doctor, _engine, _engine_image, _library, _workflows
from pictograph.local._errors import EngineError
from pictograph.local._frames import frame_of
from tests.unit.local.test_builder import graph, keep

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def ran(
    home: LocalHome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[], list[dict[str, Any]]]:
    """A Linux device with an NVIDIA GPU; answers what Docker was asked to run."""
    docker, seen = tmp_path / "docker", tmp_path / "seen.jsonl"
    docker.write_text(
        f'#!/bin/sh\nPYTHONPATH="{REPO}" exec "{sys.executable}" -m tests.unit.local.fake_docker "$@"\n'
    )
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("FAKE_DOCKER_SEEN", str(seen))
    monkeypatch.setattr(_doctor, "device_accelerator", lambda: "cuda")
    monkeypatch.setattr(_engine, "find_docker", lambda: docker)
    monkeypatch.setattr(_engine, "docker_rootless", lambda _docker: False)
    monkeypatch.setattr(_engine, "TEGRA_RELEASE", tmp_path / "missing")
    monkeypatch.setattr(_engine_image, "runnable_image", lambda _docker: "engine:now")
    return lambda: [json.loads(x) for x in seen.read_text().splitlines()] if seen.exists() else []


def test_a_picture_is_taken_by_the_engines_container(
    home: LocalHome, ran: Callable[[], list[dict[str, Any]]], tmp_path: Path
) -> None:
    clip = tmp_path / "clips" / "street.mp4"
    clip.parent.mkdir()
    clip.write_bytes(b"\0" * 64)
    assert frame_of(home, str(clip)) == b"\xff\xd8a frame of " + str(clip).encode()
    assert frame_of(home, "rtsp://me:hunter2@cam/live").startswith(b"\xff\xd8")
    file, stream = ran()
    assert "hunter2" not in json.dumps(stream["argv"]), (
        "an address is never a word anyone here can read"
    )
    assert "PICTOGRAPH_LOCAL_SOURCE" in stream["env"] and "--source" not in stream["words"]
    assert file["options"]["--gpus"] == ["all"] and "--read-only" in file["options"]
    assert file["options"]["--cap-drop"] == ["ALL"]


def test_a_source_that_gives_no_picture_says_why_and_never_its_password(
    home: LocalHome, ran: Callable[[], list[dict[str, Any]]]
) -> None:
    with pytest.raises(EngineError, match="ended before its first frame") as said:
        frame_of(home, "rtsp://me:hunter2@cam/away")
    assert "hunter2" not in str(said.value) and "cam/away" in str(said.value)


def test_a_workflow_is_compiled_by_the_engines_image_given_nothing_of_the_device(
    home: LocalHome, ran: Callable[[], list[dict[str, Any]]]
) -> None:
    keep(home, accelerator="cuda")
    made = _workflows.create(home, "gate", graph("m-1"))
    assert made["why"] is None
    assert _workflows.create(home, "yard", graph("m-9"))["why"] == "m-9 is not on this device."
    [first, _] = ran()
    options = first["options"]
    assert first["words"] == ["compile"] and first["image"] == "engine:now"
    assert options["--network"] == ["none"] and options["--pull"] == ["never"]
    assert options["--cap-drop"] == ["ALL"] and options["--security-opt"] == ["no-new-privileges"]
    assert "--read-only" in options and "--rm" in options
    assert not {"--mount", "--gpus", "--device", "-e", "-p"} & set(options), (
        "it reads its question alone"
    )
    again = _workflows.get(home, "gate")
    assert again["why"] is None and len(ran()) == 2, "asked the same, it is not asked again"


def test_a_deployment_of_a_model_here_is_compiled_there_too(
    home: LocalHome, ran: Callable[[], list[dict[str, Any]]]
) -> None:
    keep(home, accelerator="cuda")
    home.set_mode("offline")
    made = _library.deploy(home, _library.find(home, "m-1"), "porch")
    assert made.accelerator == "cuda" and made.source["id"] == "m-1"
    assert [r["words"] for r in ran()] == [["compile"]]


def test_a_compiler_that_could_not_answer_is_said_in_its_words(
    home: LocalHome, ran: Callable[[], list[dict[str, Any]]]
) -> None:
    keep(home, accelerator="cuda")
    with pytest.raises(EngineError, match="the compiler could not read this graph"):
        _workflows.create(home, "gate", graph("m-1", broken=True))
