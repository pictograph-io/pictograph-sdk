"""The engine: found through PICTOGRAPH_LOCAL_ENGINE (a companion package's later), asked what it is, run with its
token in its environment - never its arguments - and its stdin held open, so it ends when its caller does. And what
``doctor`` says of this machine."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any

import pytest

from pictograph.local import (
    EngineError,
    EngineNotFoundError,
    EngineProcess,
    LocalHome,
    _doctor as doctor,
    _engine as engine,
)
from pictograph.local._engine import (
    camera_format,
    cameras,
    companion_engine,
    find_engine,
    parse_line,
    query,
    run_args,
    version,
)
from tests.unit.local.helpers import APPLE, REAL_MACHINE


def test_the_engine_is_found_through_the_environment(fake_engine: Path) -> None:
    assert find_engine() == fake_engine
    assert companion_engine() is None  # until P7's platform wheel ships one


def test_without_one_the_engine_is_not_installed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(EngineNotFoundError, match="not installed") as caught:
        find_engine()
    assert "PICTOGRAPH_LOCAL_ENGINE" in (caught.value.fix or "")
    monkeypatch.setenv("PICTOGRAPH_LOCAL_ENGINE", str(tmp_path / "nothing"))
    with pytest.raises(EngineNotFoundError, match="not a file"):
        find_engine()
    plain = tmp_path / "plain"
    plain.write_text("#!/bin/sh\n")
    monkeypatch.setenv("PICTOGRAPH_LOCAL_ENGINE", str(plain))
    with pytest.raises(EngineNotFoundError, match="cannot be run"):
        find_engine()
    monkeypatch.delenv("PICTOGRAPH_LOCAL_ENGINE")
    monkeypatch.setattr(engine, "companion_engine", lambda: plain)
    assert find_engine() == plain


def test_the_engine_says_what_it_is_and_its_cameras_without_opening_one(
    fake_engine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert version(fake_engine) == {
        "type": "version",
        "engine": "pictograph-local-engine",
        "accelerator": "apple",
    }
    monkeypatch.setenv("FAKE_ENGINE_ACCESS", "not_determined")
    said = cameras(fake_engine)
    assert said["access"] == "not_determined" and said["cameras"][0]["name"] == "Fake Camera"
    with pytest.raises(EngineError, match="could not answer `bundle`"):
        query(fake_engine, "bundle")


def test_a_line_is_a_json_object_or_nothing() -> None:
    assert parse_line(b'{"type": "ready"}\n') == {"type": "ready"}
    assert parse_line("2026-11-29 INFO tracking") is None
    assert parse_line("{not json") is None
    assert parse_line("[1]") is None


def test_the_run_words_carry_no_token_and_always_end_with_their_caller(tmp_path: Path) -> None:
    args = run_args(
        tmp_path,
        source="camera:1",
        headless=True,
        frames=True,
        confidence=0.25,
        max_rate=30,
        seconds=2.5,
        port=0,
        allow_origins=["http://127.0.0.1:8370", ""],
        log_dir=tmp_path / "logs",
        log_budget=1 << 30,
        file_rate=1000,
        once=True,
        run_id="r1",
        keep_open=True,
        camera_format="1920x1080@30",
    )
    assert args[:3] == ["run", "--bundle", str(tmp_path)]
    assert args[args.index("--camera-format") + 1] == "1920x1080@30"
    assert "--exit-on-stdin-close" in args
    assert args[args.index("--allow-origin") + 1] == "http://127.0.0.1:8370"
    assert (
        args[args.index("--confidence") + 1] == "0.25"
        and args[args.index("--file-rate") + 1] == "1000"
    )
    assert all("token" not in a.lower() for a in args)
    assert run_args(tmp_path) == ["run", "--bundle", str(tmp_path), "--exit-on-stdin-close"]


def test_a_camera_format_is_read_as_the_engine_reads_it() -> None:
    """LOCKSTEP pictograph-local-engine's ``MacCameraSource.Target`` (its CameraFormatTests hold the same words): a
    format the engine would refuse is refused here first, before any engine starts."""
    from pictograph.local._engine import camera_format

    for words in ("1280x720@30", "1920X1080", "@60", "@29.97", " 640x480@15 "):
        assert camera_format(words) == words.strip()
    for wrong in (
        "720p",
        "1280x",
        "x720",
        "0x720",
        "1280x720@0",
        "1280x720@500",
        "1280x720@fast",
        "1280*720",
        "",
    ):
        with pytest.raises(ValueError, match="WIDTHxHEIGHT@RATE"):
            camera_format(wrong)


def test_an_engine_run_hands_its_token_through_the_environment_and_ends_with_its_stdin(
    fake_engine: Path, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said = tmp_path / "said.json"
    monkeypatch.setenv("FAKE_ENGINE_ARGV", str(said))
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "100000")
    monkeypatch.setenv("FAKE_ENGINE_FPS", "50")
    secret = "s3cret"  # noqa: S105 - a test value: it must never reach the arguments
    process = EngineProcess(
        fake_engine, run_args(bundle, source="clip.mp4", headless=True), token=secret
    )
    got = []
    for line in process.lines():
        got.append(line)
        if line.get("type") == "run_stats":
            process.close_stdin()  # the CLI went away
    assert process.wait_ended(5) and process.returncode == 0
    words = json.loads(said.read_text())
    assert words["token"] is True and "s3cret" not in " ".join(words["argv"])
    kinds = [x["type"] for x in got]
    assert kinds[:2] == ["run", "run"] and kinds[-1] == "run" and got[-1]["state"] == "ended"
    assert "EngineProcess(" in repr(process) and process.pid > 0 and not process.alive
    assert process.end() == 0  # ending an engine that ended is nothing


TEGRA = "# R36 (release), REVISION: 4.0, GCID: 37537400, BOARD: generic, EABI: aarch64, DATE: Fri Sep 13 04:36:44 UTC 2024"


def test_a_jetson_is_known_by_its_l4t_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pictograph.local import _engine

    monkeypatch.setattr(_engine, "TEGRA_RELEASE", tmp_path / "missing")
    assert _engine.jetson_release() is None
    release = tmp_path / "nv_tegra_release"
    release.write_text(TEGRA + "\n")
    monkeypatch.setattr(_engine, "TEGRA_RELEASE", release)
    assert _engine.jetson_release() == "R36.4.0"
    release.write_text("an L4T line of a shape not seen before\n")
    assert _engine.jetson_release() == "an L4T line of a shape not seen before"


def test_a_jetson_runs_the_cuda_engine_with_the_nvidia_runtime_and_its_csi_cameras(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pictograph.local import _engine

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    monkeypatch.setattr(_engine, "TEGRA_RELEASE", tmp_path / "missing")
    discrete = _engine.cuda_words(["run"], bundle_dir=bundle_dir)
    assert discrete[discrete.index("--gpus") + 1] == "all" and "--runtime" not in discrete
    release = tmp_path / "nv_tegra_release"
    release.write_text(TEGRA)
    socket = tmp_path / "argus_socket"
    socket.write_text("")
    monkeypatch.setattr(_engine, "TEGRA_RELEASE", release)
    monkeypatch.setattr(_engine, "ARGUS_SOCKET", socket)
    jetson = _engine.cuda_words(["run"], bundle_dir=bundle_dir)
    assert jetson[jetson.index("--runtime") + 1] == "nvidia" and "--gpus" not in jetson
    assert f"{socket}:{socket}" in jetson  # nvarguscamerasrc reaches the Argus daemon
    service = _engine.cuda_words(["run"], bundle_dir=bundle_dir, container="pictograph-local-x")
    assert service[1:5] == ["--rm", "--name", "pictograph-local-x", "--runtime"]


def test_a_jetson_with_docker_is_a_cuda_machine_without_nvidia_smi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pictograph.local import _doctor, _engine

    release = tmp_path / "nv_tegra_release"
    release.write_text(TEGRA)
    monkeypatch.setattr(_engine, "TEGRA_RELEASE", release)
    monkeypatch.delenv("PICTOGRAPH_LOCAL_DOCKER", raising=False)
    monkeypatch.setattr(
        _doctor.shutil, "which", lambda name: "/usr/bin/docker" if name == "docker" else None
    )
    monkeypatch.setattr(
        _doctor,
        "machine",
        lambda: {
            "system": "Linux",
            "macos": None,
            "arch": "aarch64",
            "chip": None,
            "apple_silicon": False,
            "jetson": "R36.4.0",
        },
    )
    assert _doctor.cuda_present() and _doctor.machine_accelerator() == "cuda"
    monkeypatch.setattr(
        _doctor,
        "_docker_facts",
        lambda: {
            "nvidia_runtime": False,
            "image_here": False,
            "image": "example/pictograph-local-cuda:0.1.0",
        },
    )
    cuda = _doctor.accelerators(engine_found=False)[1]
    assert cuda["available"] is False
    assert cuda["detail"].startswith("A Jetson (L4T R36.4.0) and Docker")
    assert "install the NVIDIA Container Toolkit" in cuda["detail"]
    assert "docker pull example/pictograph-local-cuda:0.1.0" in cuda["detail"]


def test_the_companion_packages_engine_is_found_when_none_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from pictograph.local import _engine

    monkeypatch.delenv("PICTOGRAPH_LOCAL_ENGINE", raising=False)
    monkeypatch.delitem(sys.modules, "pictograph_local_engine", raising=False)
    assert _engine.companion_engine() is None  # not installed
    binary = tmp_path / "bin" / "pictograph-local-engine"
    binary.parent.mkdir()
    binary.write_text("#!/bin/sh\n")
    module = types.ModuleType("pictograph_local_engine")
    module.engine_path = lambda: binary  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pictograph_local_engine", module)
    assert _engine.companion_engine() is None  # not executable: not an engine
    binary.chmod(0o755)
    assert _engine.find_engine() == binary
    monkeypatch.setenv("PICTOGRAPH_LOCAL_ENGINE", str(binary))
    assert _engine.find_engine() == binary  # the variable still wins when set


def test_a_listened_engines_lines_are_not_kept_for_a_reader_that_never_comes(
    fake_engine: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a hub's session listens and never reads lines(): a line kept for it stayed for the session's life (~270 MB a
    # day of run_stats lines, the 2026-11-29 review)
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "40")
    monkeypatch.setenv("FAKE_ENGINE_FPS", "400")
    heard: list[dict[str, Any]] = []
    process = EngineProcess(
        fake_engine, run_args(bundle, source="clip.mp4", headless=True), on_line=heard.append
    )
    assert process.wait_ended(10)  # the run ends after its 40 frames
    assert heard and process._lines.qsize() == 1  # the end alone
    assert list(process.lines()) == []
    kept = EngineProcess(
        fake_engine,
        run_args(bundle, source="clip.mp4", headless=True),
        on_line=lambda _line: None,
        keep_lines=True,
    )
    assert kept.wait_ended(10) and len(list(kept.lines())) == len(heard)


def test_an_engine_that_cannot_start_or_open_says_so(
    fake_engine: Path, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(EngineError, match="could not start"):
        EngineProcess(tmp_path / "nothing", ["version"])
    monkeypatch.setenv("FAKE_ENGINE_FAIL", "open")
    process = EngineProcess(fake_engine, run_args(bundle, source="clip.mp4", headless=True))
    lines = list(process.lines())
    assert lines == [
        {"type": "error", "message": "this bundle's spec holds a stage this engine cannot run yet"}
    ]
    assert process.end() == 1 and "cannot run yet" in process.stderr_tail()


def test_an_engine_that_will_not_end_is_terminated(tmp_path: Path) -> None:
    stubborn = tmp_path / "stubborn"
    stubborn.write_text("#!/bin/sh\ntrap '' TERM\nwhile :; do sleep 0.05; done\n")
    stubborn.chmod(0o755)
    process = EngineProcess(stubborn, [])
    process.subscribe(lambda _line: None)
    assert process.end(grace=0.2) is not None and not process.alive


def test_doctor_says_what_this_machine_can_run(
    fake_engine: Path, home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_ENGINE_VERSION", "0.2.0")
    found = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: True)}
    assert list(found) == ["machine", "engine", "camera", "disk", "mode", "api_key", "cuda"]
    assert found["mode"]["detail"].startswith("connected"), "a new machine is connected"
    assert found["machine"] == {
        "check": "machine",
        "status": "ok",
        "detail": "macOS 27.2, Apple M2 Pro, arm64",
    }
    assert (
        found["engine"]["status"] == "ok"
        and "pictograph-local-engine 0.2.0 (apple)" in found["engine"]["detail"]
    )
    assert found["camera"] == {"check": "camera", "status": "ok", "detail": "allowed; 1 camera"}
    assert (
        found["api_key"]["status"] == "ok"
        and found["cuda"]["detail"] == "Needs an NVIDIA GPU (or a Jetson) and Docker."
    )
    monkeypatch.setenv("FAKE_ENGINE_ACCESS", "denied")
    denied = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: False)}
    assert denied["camera"]["status"] == "warn" and "System Settings" in denied["camera"]["detail"]
    assert denied["api_key"]["status"] == "warn"


def test_doctor_fails_an_engine_without_its_resources(
    fake_engine: Path, home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An engine copied without its resource bundles dies at its first label drawn; the doctor says so first."""
    monkeypatch.setenv("FAKE_ENGINE_MISSING", "DesignSystem_DesignSystem.bundle")
    found = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: True)}
    assert found["engine"]["status"] == "fail"
    assert "without its resources (DesignSystem_DesignSystem.bundle)" in found["engine"]["detail"]


def test_doctor_without_an_engine_or_on_another_machine(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        doctor,
        "machine",
        lambda: {
            **APPLE,
            "system": "Linux",
            "arch": "x86_64",
            "apple_silicon": False,
            "macos": None,
            "chip": None,
        },
    )
    monkeypatch.setattr(doctor, "cuda_present", lambda: False)
    found = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: False)}
    assert found["machine"]["status"] == "fail" and "Linux on x86_64" in found["machine"]["detail"]
    home.set_mode("offline")
    offline = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: False)}
    assert offline["mode"]["detail"].startswith("offline: nothing leaves this machine")
    assert offline["api_key"] == {
        "check": "api_key",
        "status": "info",
        "detail": "not used offline",
    }
    home.set_mode("connected")
    assert "or on an NVIDIA GPU with Docker" in found["machine"]["detail"]
    monkeypatch.setattr(doctor, "cuda_present", lambda: True)
    nvidia = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: False)}
    assert nvidia["machine"] == {
        "check": "machine",
        "status": "ok",
        "detail": "Linux on x86_64, an NVIDIA GPU and Docker (CUDA bundles)",
    }
    monkeypatch.setattr(doctor, "cuda_present", lambda: False)
    assert found["engine"]["status"] == "fail" and found["camera"]["status"] == "info"
    accel = doctor.accelerators(False)
    assert accel[0] == {
        "name": "apple",
        "available": False,
        "detail": "Needs a Mac with Apple silicon.",
    }


def test_the_accelerators_on_a_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    assert doctor.accelerators(True)[0] == {
        "name": "apple",
        "available": True,
        "detail": "Apple M2 Pro, macOS 27.2",
    }
    assert doctor.accelerators(False)[0]["detail"].startswith("The engine is not installed")
    assert doctor.accelerators(True)[1] == {
        "name": "cuda",
        "available": False,
        "detail": "Needs an NVIDIA GPU (or a Jetson) and Docker.",
    }
    monkeypatch.setattr(doctor, "cuda_present", lambda: True)
    monkeypatch.setenv(
        "PICTOGRAPH_LOCAL_CUDA_IMAGE", "registry.example/pictograph-local-cuda:0.1.0"
    )
    cuda = doctor.accelerators(True)[1]
    assert (
        cuda["available"] is True
        and "registry.example/pictograph-local-cuda:0.1.0" in cuda["detail"]
    )


def test_the_real_machine_is_described() -> None:
    """The machine as Python sees it - the module's own function, before any test stood a Mac in for it."""
    found = REAL_MACHINE()
    assert set(found) == {"system", "macos", "arch", "chip", "apple_silicon", "jetson"}
    assert found["jetson"] is None or found["system"] == "Linux"  # an L4T release only on a Jetson
    assert found["arch"] == platform.machine()
    if platform.system() == "Darwin":
        assert found["system"] == "macOS" and found["macos"]
        assert found["apple_silicon"] is (platform.machine() == "arm64")
    else:
        assert found["apple_silicon"] is False and found["chip"] is None


def test_the_cuda_engines_docker_words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The CUDA engine in Docker: the engine's own words unchanged after its image; a file named outside the home
    folder mounted read-only where it is; an Apple bundle's words left alone."""
    from pictograph.local._engine import cuda_words, engine_command

    monkeypatch.delenv("PICTOGRAPH_LOCAL_CUDA_IMAGE", raising=False)
    bundle_dir, logs = tmp_path / "b", tmp_path / "logs"
    args = ["run", "--bundle", str(bundle_dir), "--exit-on-stdin-close"]
    words = cuda_words(args, bundle_dir=bundle_dir, log_dir=logs)
    assert words[-5:] == ["pictograph-local-cuda:local", *args]
    outside = tmp_path / "videos" / "street.mp4"
    outside.parent.mkdir()
    outside.write_bytes(b"x")
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path / "home"))
    named = cuda_words(args, bundle_dir=bundle_dir, source=str(outside))
    mounts = [named[i + 1] for i, w in enumerate(named) if w == "-v"]
    assert f"{outside.parent.resolve()}:{outside.parent.resolve()}:ro" in mounts
    program, same = engine_command(
        Path("/x/engine"), args, accelerator="apple", bundle_dir=bundle_dir, offline=True
    )
    assert (program, same) == (Path("/x/engine"), args), "the Apple engine has no image to pull"
    program, docker = engine_command(
        Path("/usr/bin/docker"), args, accelerator="cuda", bundle_dir=bundle_dir, offline=False
    )
    assert (
        program == Path("/usr/bin/docker") and docker[0] == "run" and docker[-len(args) :] == args
    )
    assert "--pull" not in docker, "connected: Docker may fetch a missing image"
    _, held = engine_command(
        Path("/usr/bin/docker"), args, accelerator="cuda", bundle_dir=bundle_dir, offline=True
    )
    assert held[:3] == ["run", "--pull", "never"], "offline: Docker never fetches the image"
    assert held[-len(args) :] == args


@pytest.mark.parametrize(
    "bad", ["1280x720@30\x00ExecStart=/bin/sh", "1280x720@30\nx", "1280x720@30 x", "x1280x720"]
)
def test_a_camera_format_is_matched_whole(bad: str) -> None:
    with pytest.raises(ValueError, match="is not a camera format"):
        camera_format(bad)
    assert camera_format(" 1280x720@30 ") == "1280x720@30"
