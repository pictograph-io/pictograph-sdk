"""The engine: found through PICTOGRAPH_LOCAL_ENGINE (a companion package's later), asked what it is, run with its
token in its environment - never its arguments - and its stdin held open, so it ends when its caller does. And what
``doctor`` says of this device."""

from __future__ import annotations

import json
import os
import platform
import sys
import threading
import time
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
from tests.unit.local.helpers import MAC, REAL_DEVICE

#: doctor's real NVDEC probe, kept before the autouse fixture below stands it in for every test.
REAL_NVDEC_PRESENT = doctor._nvdec_present


@pytest.fixture(autouse=True)
def _no_host_decoder_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """doctor's NVDEC probe reads the host (ldconfig, /usr/lib): unknown in every test here unless one sets it, so a test
    answers the same on a Mac (no ldconfig) and on Linux CI (no NVIDIA driver)."""
    monkeypatch.setattr(doctor, "_nvdec_present", lambda: None)
    monkeypatch.setattr(doctor, "_nvenc_present", lambda: None)


def test_the_engine_is_found_through_the_environment(fake_engine: Path) -> None:
    assert find_engine() == fake_engine
    assert companion_engine() is None  # until P7's platform wheel ships one


def test_without_one_the_engine_is_not_installed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(EngineNotFoundError, match="not installed") as caught:
        find_engine()
    # a person's fix - the one pip install that brings it - never a developer's variable (Noah's MacBook, 2026-12-01)
    assert "pip install 'pictograph-local-engine==" in (caught.value.fix or "")
    assert "PICTOGRAPH_LOCAL_ENGINE" not in (caught.value.fix or "")
    assert caught.value.docs_url == "https://pictograph.io/docs/pictograph-local#install"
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
        "accelerator": "silicon",
        "prepared": {"engine": "0", "os": "Version 27.2"},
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


@pytest.fixture
def device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A Linux device of the test's own for the CUDA engine's words: its /dev (no camera yet), no Jetson, a fixed free
    port, a home folder of its own."""
    from pictograph.local import _engine

    dev = tmp_path / "dev"
    dev.mkdir()
    monkeypatch.setattr(_engine, "DEV", dev, raising=False)
    monkeypatch.setattr(_engine, "TEGRA_RELEASE", tmp_path / "missing")
    monkeypatch.setattr(_engine, "free_port", lambda: 41234, raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path / "user"))
    monkeypatch.delenv("PICTOGRAPH_LOCAL_CUDA_IMAGE", raising=False)
    # the device's own name and id, as a Linux device has them (a heartbeat names the device by them)
    monkeypatch.setattr(_engine, "container_hostname", lambda: "edge-box")
    device_id = tmp_path / "etc" / "machine-id"
    device_id.parent.mkdir()
    device_id.write_text("0123456789abcdef0123456789abcdef\n")
    monkeypatch.setattr(_engine, "OS_ID_FILE", device_id)
    (tmp_path / "user").mkdir()
    return dev


def _mounts(words: list[str]) -> list[str]:
    return [words[i + 1] for i, w in enumerate(words) if w in ("--mount", "-v")]


def test_the_cuda_engines_container_is_given_only_what_its_run_needs(
    tmp_path: Path, device: Path
) -> None:
    """A page's session of a file - the whole of Docker's words. The calling user (never root),
    no capability, no privilege gained, a read-only root with a tmpfs; Docker's own network with the server's port
    published on the loopback alone (never --network host); the bundle, the log, the user's own plan volume and the
    file's folder - never the home folder, never a camera; the token and the source by name alone."""
    from pictograph.local._engine import SOURCE_ENV, cuda_words, plan_volume

    bundle_dir, logs = tmp_path / "home" / "deployments" / "b", tmp_path / "home" / "logs" / "b"
    video = tmp_path / "videos" / "street.mp4"
    video.parent.mkdir()
    video.write_bytes(b"x")
    (device / "video0").write_text("")  # a camera there is never given to a run of a file
    args = run_args(
        bundle_dir,
        source=str(video),
        keep_open=True,
        port=0,
        allow_origins=["http://127.0.0.1:8370"],
        log_dir=logs,
    )
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "settings.json").write_text(
        "{}"
    )  # a bundle's own folder: its outputs' folder beside it
    words, env = cuda_words(args, bundle_dir=bundle_dir, log_dir=logs, source=str(video))
    folder = video.parent.resolve()
    device_id = tmp_path / "etc" / "machine-id"
    assert words == [
        "run",
        "--rm",
        "-i",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--log-driver",
        "none",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,noexec,mode=1777",
        "--gpus",
        "all",
        "--hostname",
        "edge-box",
        "--mount",
        f"type=bind,src={device_id},dst={device_id},readonly",
        "-p",
        "127.0.0.1:41234:41234",
        "-e",
        "PICTOGRAPH_LOCAL_LISTEN=0.0.0.0",
        "-e",
        "PICTOGRAPH_LOCAL_TOKEN",
        "-e",
        "PICTOGRAPH_LOCAL_MODE=connected",
        "-e",
        "PICTOGRAPH_LOCAL_SOURCE",
        "--mount",
        f"type=bind,src={bundle_dir},dst={bundle_dir},readonly",
        "--mount",
        f"type=bind,src={bundle_dir / 'outputs'},dst={bundle_dir / 'outputs'}",
        "--mount",
        f"type=volume,src={plan_volume()},dst=/var/cache/pictograph-prt",
        "--mount",
        f"type=bind,src={logs},dst={logs}",
        "--mount",
        f"type=bind,src={folder},dst={folder},readonly",
        engine.CUDA_IMAGE_DEFAULT,
        "run",
        "--bundle",
        str(bundle_dir),
        "--log-dir",
        str(logs),
        "--keep-open",
        "--allow-origin",
        "http://127.0.0.1:8370",
        "--exit-on-stdin-close",
        "--port",
        "41234",
    ]
    assert env == {SOURCE_ENV: str(video)}, (
        "the source in Docker's environment, by name in its words"
    )
    assert all(str(video) not in w for w in words), "never an argument: every user can read those"
    assert "--network" not in words and "host" not in words
    assert plan_volume() == f"pictograph-local-plans-{os.getuid()}"
    assert not any(str(Path.home()) in m.split(",")[1] for m in _mounts(words))
    assert "--device" not in words


def test_a_headless_or_service_run_publishes_no_port_and_offline_never_pulls(
    tmp_path: Path, device: Path
) -> None:
    from pictograph.local._engine import cuda_words

    bundle_dir = tmp_path / "b"
    args = run_args(
        bundle_dir, source="rtsp://cam.local/live", headless=True, exit_on_stdin_close=False
    )
    words, env = cuda_words(
        args, bundle_dir=bundle_dir, offline=True, container="pictograph-local-x"
    )
    assert words[:6] == ["run", "--pull", "never", "--rm", "--name", "pictograph-local-x"]
    assert "-i" not in words, "a service's stdin is the service manager's"
    assert "-p" not in words and "PICTOGRAPH_LOCAL_LISTEN=0.0.0.0" not in words, (
        "headless: no server"
    )
    assert env == {"PICTOGRAPH_LOCAL_SOURCE": "rtsp://cam.local/live"}
    assert "--add-host" not in words, "a stream elsewhere needs nothing of this device"
    # a stream on this device's own loopback (a local relay) is reached through Docker's host gateway
    relay, _ = cuda_words(
        run_args(bundle_dir, source="rtsp://127.0.0.1:8554/cam", headless=True),
        bundle_dir=bundle_dir,
    )
    at = relay.index("--add-host")
    assert relay[at : at + 4] == [
        "--add-host",
        "host.docker.internal:host-gateway",
        "-e",
        "PICTOGRAPH_LOCAL_LOOPBACK=host.docker.internal",
    ]
    # prepare: no server, no source
    prepared, none = cuda_words(["prepare", "--bundle", str(bundle_dir)], bundle_dir=bundle_dir)
    assert (
        none == {}
        and "-p" not in prepared
        and prepared[-3:] == ["prepare", "--bundle", str(bundle_dir)]
    )


def test_a_rootless_daemon_runs_it_as_its_own_root_which_is_the_user(
    tmp_path: Path, device: Path
) -> None:
    from pictograph.local._engine import cuda_words

    words, _ = cuda_words(["run", "--headless"], bundle_dir=tmp_path / "b", rootless=True)
    assert words[words.index("--user") + 1] == "0:0" and "--group-add" not in words
    assert "--cap-drop" in words and "--read-only" in words


def test_a_camera_is_given_its_own_device_alone_and_its_stable_names(
    tmp_path: Path, device: Path
) -> None:
    from pictograph.local._engine import cuda_words

    for n in (0, 1, 2):
        (device / f"video{n}").write_text("")
    (device / "v4l" / "by-id").mkdir(parents=True)
    words, env = cuda_words(
        run_args(tmp_path / "b", source="camera:2", headless=True), bundle_dir=tmp_path / "b"
    )
    assert [words[i + 1] for i, w in enumerate(words) if w == "--device"] == [
        str(device / "video2")
    ], "camera:2 is given /dev/video2 and no other camera"
    assert f"type=bind,src={device / 'v4l'},dst={device / 'v4l'},readonly" in _mounts(words)
    assert env == {"PICTOGRAPH_LOCAL_SOURCE": "camera:2"}
    file_words, _ = cuda_words(run_args(tmp_path / "b", headless=True), bundle_dir=tmp_path / "b")
    assert "--device" not in file_words and not any("v4l" in m for m in _mounts(file_words))


def test_a_camera_is_given_by_its_stable_name_so_a_reboot_never_swaps_it(
    tmp_path: Path, device: Path
) -> None:
    """Linux numbers /dev/video* afresh at each boot: a service's unit that froze `--device /dev/video2` at `start`
    would open whichever camera came up second after a reboot. A camera with a stable name in /dev/v4l/by-id is given
    BY that name, mapped to the device its run opens (`--device <by-id>:/dev/video2`): Docker follows the link as each
    container starts, so the unit always reaches the camera it was started on - and a container that cannot find it
    (unplugged) does not start, never opening another. Its metadata node (`video-index1`, another device) is never it;
    a by-path name (whose `:`s Docker's --device words split on) is never used; without a by-id name, /dev/videoN."""
    from pictograph.local._engine import Reach, cuda_words, stable_camera

    for n in (0, 1, 2, 3):
        (device / f"video{n}").write_text("")
    by_id = device / "v4l" / "by-id"
    by_path = device / "v4l" / "by-path"
    by_id.mkdir(parents=True)
    by_path.mkdir(parents=True)
    c920 = by_id / "usb-046d_HD_Pro_Webcam_C920_ABCDEF12-video-index0"
    c920.symlink_to("../../video2")
    (by_id / "usb-046d_HD_Pro_Webcam_C920_ABCDEF12-video-index1").symlink_to("../../video3")
    (by_path / "pci-0000:00:14.0-usb-0:1:1.0-video-index0").symlink_to("../../video1")

    assert stable_camera(device / "video2") == c920
    assert stable_camera(device / "video1") is None, (
        "a by-path name alone is no stable name Docker can take"
    )
    assert stable_camera(device / "video0") is None
    assert Reach.of("camera:2") == Reach(device=device / "video2", device_link=c920)

    words, _ = cuda_words(
        run_args(tmp_path / "b", source="camera:2", headless=True),
        bundle_dir=tmp_path / "b",
        container="pictograph-local-deployment-b-1a2b3c4d",
    )
    devices = [words[i + 1] for i, w in enumerate(words) if w == "--device"]
    assert devices == [f"{c920}:{device / 'video2'}"], (
        "the camera by its stable name, at the path its run opens"
    )
    for n in (0, 1):
        plain, _ = cuda_words(
            run_args(tmp_path / "b", source=f"camera:{n}", headless=True), bundle_dir=tmp_path / "b"
        )
        assert [plain[i + 1] for i, w in enumerate(plain) if w == "--device"] == [
            str(device / f"video{n}")
        ]


def test_the_argus_socket_is_mounted_only_where_lstat_finds_roots_socket(
    tmp_path: Path, device: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Jetson's CSI cameras reach the Argus daemon through its socket, mounted only when lstat finds a socket owned
    by root at its path (the daemon's): never through a link, never a file, never a socket of another owner."""
    import socket as sockets

    from pictograph.local import _engine
    from pictograph.local._engine import cuda_words

    release = tmp_path / "nv_tegra_release"
    release.write_text(TEGRA)
    monkeypatch.setattr(_engine, "TEGRA_RELEASE", release)
    (device / "video0").write_text("")
    monkeypatch.chdir(
        tmp_path
    )  # a socket's path is bound relative: a test folder's is past the 104 bytes macOS allows
    server = sockets.socket(sockets.AF_UNIX, sockets.SOCK_STREAM)
    server.bind("argus")
    try:
        real = tmp_path / "argus"
        args = run_args(tmp_path / "b", source="camera", headless=True)

        def argus_mounts() -> list[str]:
            words, _ = cuda_words(args, bundle_dir=tmp_path / "b")
            assert words[words.index("--runtime") + 1] == "nvidia" and "--gpus" not in words
            return [m for m in _mounts(words) if m.split(",")[2] == f"dst={_engine.ARGUS_SOCKET}"]

        monkeypatch.setattr(_engine, "ARGUS_SOCKET", real)
        assert argus_mounts() == [], (
            "a socket that is not root's (this user's here) is never mounted"
        )
        monkeypatch.setattr(_engine, "ARGUS_OWNER", os.getuid())  # this user stands in for root
        assert argus_mounts() == [f"type=bind,src={real},dst={real}"]
        link = tmp_path / "argus_link"
        link.symlink_to(real)
        monkeypatch.setattr(_engine, "ARGUS_SOCKET", link)
        assert argus_mounts() == [], "never through a link, whatever it points at"
        plain = tmp_path / "argus_file"
        plain.write_text("")
        monkeypatch.setattr(_engine, "ARGUS_SOCKET", plain)
        assert argus_mounts() == [], "never a file"
        monkeypatch.setattr(_engine, "ARGUS_SOCKET", real)
        file_words, _ = cuda_words(
            run_args(tmp_path / "b", headless=True), bundle_dir=tmp_path / "b"
        )
        assert not any(m.split(",")[2] == f"dst={real}" for m in _mounts(file_words)), (
            "a run of no camera reaches no camera daemon"
        )
    finally:
        server.close()


def test_the_container_takes_the_groups_of_its_devices_the_user_is_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pictograph.local._engine import device_groups

    device = tmp_path / "video0"
    device.write_text("")
    gid = device.stat().st_gid
    monkeypatch.setattr(
        os, "getgid", lambda: gid + 1
    )  # the device's group is not the user's own here
    monkeypatch.setattr(os, "getgroups", lambda: [0, gid])
    assert device_groups([device, tmp_path / "missing"]) == [gid]
    monkeypatch.setattr(os, "getgroups", lambda: [0])
    assert device_groups([device]) == [], "a group the user is not in is never given"
    monkeypatch.setattr(os, "getgid", lambda: gid)
    monkeypatch.setattr(os, "getgroups", lambda: [gid])
    assert device_groups([device]) == [], "the user's own group is given by --user already"


def test_a_rootless_daemon_is_known_by_what_docker_info_says(tmp_path: Path) -> None:
    from pictograph.local._engine import docker_rootless

    def docker(answer: str, code: int = 0) -> str:
        path = tmp_path / f"docker-{len(list(tmp_path.iterdir()))}"
        path.write_text(f"#!/bin/sh\necho '{answer}'\nexit {code}\n")
        path.chmod(0o755)
        return str(path)

    docker_rootless.cache_clear()
    try:
        assert docker_rootless(docker('{"SecurityOptions": ["name=seccomp", "name=rootless"]}'))
        assert docker_rootless(docker('{"host": {"security": {"rootless": true}}}')), "Podman's"
        assert not docker_rootless(docker('{"SecurityOptions": ["name=apparmor", "name=seccomp"]}'))
        assert not docker_rootless(docker("Cannot connect to the Docker daemon", code=1))
        assert not docker_rootless(str(tmp_path / "no-docker"))
    finally:
        docker_rootless.cache_clear()


def test_a_container_writes_its_prometheus_file_into_the_textfile_folder_its_settings_name(
    tmp_path: Path, device: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`health.metrics_dir`: the Linux + CUDA container is handed node_exporter's textfile folder, written, at its own
    path (the engine writes its bundle's file there); a folder that is not there is handed nothing (the engine says
    so)."""
    from pictograph.local import _engine
    from pictograph.local._engine import BundleReach, engine_command

    monkeypatch.setattr(_engine, "docker_rootless", lambda _docker: False)
    bundle_dir = tmp_path / "b"
    bundle_dir.mkdir()
    folder = tmp_path / "textfile"
    folder.mkdir()
    (bundle_dir / "settings.json").write_text(json.dumps({"health": {"metrics_dir": str(folder)}}))
    assert BundleReach.of(bundle_dir).metrics == folder
    words = engine_command(
        Path("/usr/bin/docker"),
        ["run", "--bundle", str(bundle_dir)],
        accelerator="cuda",
        bundle_dir=bundle_dir,
        offline=False,
    ).args
    assert f"type=bind,src={folder},dst={folder}" in words, words
    folder.rmdir()
    words = engine_command(
        Path("/usr/bin/docker"),
        ["run", "--bundle", str(bundle_dir)],
        accelerator="cuda",
        bundle_dir=bundle_dir,
        offline=False,
    ).args
    assert not any(str(folder) in w for w in words), "a folder that is not there is never mounted"


def test_what_a_container_reaches_is_its_sources_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pictograph.local._engine import DEV, Reach, on_loopback

    home = tmp_path / "user"
    local = home / ".pictograph" / "local"
    (local / "deployments" / "b").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
    videos = tmp_path / "videos"
    (videos / "more").mkdir(parents=True)
    for path in (videos / "a.mp4", videos / "more" / "b.mp4", home / "c.mp4", local / "d.mp4"):
        path.write_bytes(b"x")
    holds = (local / "deployments" / "b", local / "logs" / "b")
    a = Reach.of(str(videos / "a.mp4"), holds=holds)
    assert a == Reach(mount=videos.resolve())
    assert Reach.of(str(home / "c.mp4"), holds=holds) == Reach(mount=(home / "c.mp4").resolve()), (
        "a file in the home folder is given alone: never the home folder"
    )
    assert Reach.of(str(local / "d.mp4"), holds=holds).mount == (local / "d.mp4").resolve(), (
        "nor a folder holding the local home"
    )
    assert Reach.of("camera:3") == Reach(device=DEV / "video3")
    assert Reach.of("camera") == Reach(device=DEV / "video0")
    assert Reach.of("rtsp://cam.local/live") == Reach()
    assert Reach.of("rtsp://u:p@localhost:8554/x") == Reach(loopback=True)
    assert on_loopback("rtsp://[::1]:8554/x") and on_loopback("rtsps://127.0.0.9/x")
    assert not on_loopback("rtsp://10.0.0.5/x") and not on_loopback("rtsp://cam/x")
    # what a container started for one source opens of another
    assert a.covers(Reach.of(str(videos / "more" / "b.mp4"), holds=holds)), (
        "a file under its folder"
    )
    assert not a.covers(Reach.of(str(home / "c.mp4"), holds=holds))
    assert not a.covers(Reach.of("camera:0")) and a.covers(Reach.of("rtsp://cam.local/live"))
    camera = Reach.of("camera:1")
    assert camera.covers(Reach.of("camera:1")) and not camera.covers(Reach.of("camera:2"))
    assert not Reach().covers(Reach(loopback=True)) and Reach().covers(Reach())
    alone = Reach.of(str(home / "c.mp4"), holds=holds)
    assert alone.covers(Reach.of(str(home / "c.mp4"), holds=holds))
    assert not alone.covers(Reach.of(str(local / "d.mp4"), holds=holds)), (
        "a file alone reaches no other"
    )


def test_a_mounts_words_are_csv_so_a_colon_or_a_comma_in_a_path_is_only_a_character() -> None:
    from pictograph.local._engine import _mount

    assert (
        _mount("bind", "/v/a:b", "/v/a:b", readonly=True)
        == "type=bind,src=/v/a:b,dst=/v/a:b,readonly"
    )
    assert _mount("bind", '/v/a,"b"', "/x") == 'type=bind,"src=/v/a,""b""",dst=/x'


def test_an_engines_source_goes_in_its_environment_never_its_words(
    fake_engine: Path, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source handed through the environment (Docker passes it on by name) reaches the engine and is
    in no process's words; a source this process inherited is never handed on."""
    said = tmp_path / "said.json"
    monkeypatch.setenv("FAKE_ENGINE_ARGV", str(said))
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "1")
    monkeypatch.setenv("PICTOGRAPH_LOCAL_SOURCE", "rtsp://inherited/x")
    EngineProcess(fake_engine, run_args(bundle, source="clip.mp4", headless=True)).end()
    assert json.loads(said.read_text())["source_env"] is None, (
        "a source this process inherited is never handed on"
    )
    monkeypatch.delenv("PICTOGRAPH_LOCAL_SOURCE")
    from pictograph.local._engine import SOURCE_ENV

    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "3")
    secret = "rtsp://admin:s3cret@cam.local/live"  # noqa: S105 - a test address: it must never reach the words
    process = EngineProcess(fake_engine, run_args(bundle, headless=True), env={SOURCE_ENV: secret})
    lines = list(process.lines())
    assert process.end() == 0 and lines[0]["source"] == secret
    words = json.loads(said.read_text())
    assert words["source_env"] == secret and "s3cret" not in " ".join(words["argv"])


def test_an_engine_that_ends_at_once_is_read_to_its_end(
    fake_engine: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It may have ended before its second reader starts (a busy machine): its lines and its end are told all the same."""
    start = threading.Thread.start

    def then_wait(self: threading.Thread) -> None:
        start(self)
        if self.name.startswith("pictograph-local-engine"):
            time.sleep(1.5)  # the engine ends meanwhile

    monkeypatch.setattr(threading.Thread, "start", then_wait)
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "1")
    process = EngineProcess(fake_engine, run_args(bundle, source="clip.mp4", headless=True))
    assert process.wait_ended(5.0), "its end is told"
    assert list(process.lines()) and process.end() == 0


def test_a_jetson_with_docker_is_a_cuda_device_without_nvidia_smi(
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
        "device",
        lambda: {
            "system": "Linux",
            "macos": None,
            "arch": "aarch64",
            "chip": None,
            "apple_silicon": False,
            "jetson": "R36.4.0",
        },
    )
    assert _doctor.cuda_present() and _doctor.device_accelerator() == "cuda"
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
    assert _engine.companion_engine() is None  # not installed (conftest: its import fails)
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


def test_doctor_says_what_this_device_can_run(
    fake_engine: Path, home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_ENGINE_VERSION", "0.2.0")
    found = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: True)}
    assert list(found) == [
        "system",
        "engine",
        "camera",
        "disk",
        "mode",
        "api_key",
        "device",
        "cuda",
    ]
    assert found["mode"]["detail"].startswith("Connected"), "a new device is connected"
    assert found["system"] == {
        "check": "system",
        "status": "ok",
        "detail": "macOS 27.2 on Apple M2 Pro",
    }
    assert found["device"]["status"] == "info", (
        "this device's license: not enrolled, said with what to do"
    )
    assert found["device"]["detail"].startswith(
        "Not enrolled. Outputs and heartbeats need this device's license"
    )
    assert found["engine"] == {
        "check": "engine",
        "status": "ok",
        "detail": "Version 0.2.0",
        "path": str(fake_engine),
    }
    assert found["disk"]["detail"].endswith(" GB free") and found["disk"]["path"] == str(home.root)
    assert found["camera"] == {"check": "camera", "status": "ok", "detail": "Allowed. 1 camera."}
    assert (
        found["api_key"]["status"] == "ok"
        and found["cuda"]["detail"] == "Needs an NVIDIA GPU (or a Jetson) and Docker."
    )
    monkeypatch.setenv("FAKE_ENGINE_ACCESS", "denied")
    denied = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: False)}
    assert denied["camera"]["status"] == "warn"
    assert denied["camera"]["detail"] == (
        "Off for this terminal: allow the camera in System Settings > Privacy & Security > Camera."
    ), "what to do, and no count of cameras nobody may open"
    assert denied["api_key"]["status"] == "warn"


def test_doctor_fails_an_engine_without_its_resources(
    fake_engine: Path, home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An engine copied without its resource bundles dies at its first label drawn; the doctor says so first."""
    monkeypatch.setenv("FAKE_ENGINE_MISSING", "DesignSystem_DesignSystem.bundle")
    found = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: True)}
    assert found["engine"]["status"] == "fail"
    assert "without its resources (DesignSystem_DesignSystem.bundle)" in found["engine"]["detail"]


def test_doctor_without_an_engine_or_on_another_device(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        doctor,
        "device",
        lambda: {
            **MAC,
            "system": "Linux",
            "arch": "x86_64",
            "apple_silicon": False,
            "macos": None,
            "chip": None,
        },
    )
    monkeypatch.setattr(doctor, "cuda_present", lambda: False)
    found = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: False)}
    assert found["system"]["status"] == "fail" and "Linux on x86_64" in found["system"]["detail"]
    home.set_mode("offline")
    offline = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: False)}
    assert offline["mode"]["detail"].startswith("Offline: nothing leaves this device")
    assert offline["api_key"] == {
        "check": "api_key",
        "status": "info",
        "detail": "Not used offline",
    }
    home.set_mode("connected")
    assert "or on an NVIDIA GPU with Docker" in found["system"]["detail"]
    monkeypatch.setattr(doctor, "cuda_present", lambda: True)
    monkeypatch.setattr(
        doctor,
        "_docker_facts",
        lambda: {"nvidia_runtime": True, "image_here": False, "image": "img"},
    )
    monkeypatch.setattr(doctor, "_video_devices", lambda: [])
    nvidia = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: False)}
    assert nvidia["system"] == {
        "check": "system",
        "status": "ok",
        "detail": "Linux on x86_64, with an NVIDIA GPU and Docker",
    }
    monkeypatch.setattr(doctor, "cuda_present", lambda: False)
    assert found["engine"]["status"] == "fail" and found["camera"]["status"] == "info"
    accel = doctor.accelerators(False)
    assert accel[0] == {
        "name": "silicon",
        "available": False,
        "detail": "Needs a Mac with Apple silicon.",
    }


def test_doctor_on_a_linux_nvidia_device_reports_the_engine_image(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Linux the engine is the CUDA image, never the Mac's binary (a real L4 device's doctor said "not installed"):
    Docker's NVIDIA runtime, the image here and what it says it is - or pulled on the first run - and the video
    devices."""
    linux = {
        **MAC,
        "system": "Linux",
        "arch": "x86_64",
        "apple_silicon": False,
        "macos": None,
        "chip": None,
    }
    monkeypatch.setattr(doctor, "device", lambda: linux)
    monkeypatch.setattr(doctor, "cuda_present", lambda: True)
    image = "ghcr.io/pictograph-io/pictograph-local-cuda:0.1.0"
    facts = {"nvidia_runtime": True, "image_here": True, "image": image}
    monkeypatch.setattr(doctor, "_docker_facts", lambda: dict(facts))
    said = {
        "type": "version",
        "engine": "pictograph-local-engine",
        "version": "0.1.0",
        "accelerator": "cuda",
    }
    monkeypatch.setattr(doctor, "_cuda_image_version", lambda _image: said)
    monkeypatch.setattr(doctor, "_video_devices", lambda: ["/dev/video0"])
    found = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: True)}
    assert list(found) == [
        "system",
        "engine",
        "camera",
        "disk",
        "mode",
        "api_key",
        "device",
        "cuda",
    ]
    assert found["engine"] == {
        "check": "engine",
        "status": "ok",
        "detail": "Version 0.1.0",
        "path": image,
    }
    assert found["camera"] == {
        "check": "camera",
        "status": "ok",
        "detail": "1 video device (/dev/video0)",
    }
    facts["image_here"] = False
    monkeypatch.setattr(doctor, "_video_devices", lambda: [])
    pulled = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: True)}
    assert (
        pulled["engine"]["status"] == "info"
        and "pulled on the first run" in pulled["engine"]["detail"]
    )
    assert pulled["camera"]["status"] == "info"
    home.set_mode("offline")
    offline = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: True)}
    assert (
        offline["engine"]["status"] == "warn"
        and f"docker pull {image}" in offline["engine"]["detail"]
    )
    home.set_mode("connected")
    facts["nvidia_runtime"] = False
    bare = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: True)}
    assert (
        bare["engine"]["status"] == "fail"
        and "NVIDIA Container Toolkit" in bare["engine"]["detail"]
    )


def test_the_accelerators_on_a_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    assert doctor.accelerators(True)[0] == {
        "name": "silicon",
        "available": True,
        "detail": "Apple M2 Pro, macOS 27.2",
    }
    missing = doctor.accelerators(False)[0]
    assert missing["detail"] == "Pictograph local's engine is not installed."
    assert missing["fix"].startswith("pip install 'pictograph-local-engine"), (
        "a person's fix, never a variable"
    )
    assert doctor.accelerators(True)[1] == {
        "name": "cuda",
        "available": False,
        "detail": "Needs an NVIDIA GPU (or a Jetson) and Docker.",
    }
    monkeypatch.setattr(doctor, "cuda_present", lambda: True)
    monkeypatch.setenv(
        "PICTOGRAPH_LOCAL_CUDA_IMAGE", "registry.example/pictograph-local-cuda:0.1.0"
    )
    # Docker as a device with the NVIDIA runtime answers (never this device's own Docker: one without it, Docker
    # Desktop's, said "no NVIDIA runtime" and failed this test wherever it ran)
    monkeypatch.setattr(
        doctor,
        "_docker_facts",
        lambda: {"nvidia_runtime": True, "image_here": True, "image": engine.cuda_image()},
    )
    cuda = doctor.accelerators(True)[1]
    assert (
        cuda["available"] is True
        and "registry.example/pictograph-local-cuda:0.1.0" in cuda["detail"]
    )


def test_the_real_device_is_described() -> None:
    """The device as Python sees it - the module's own function, before any test stood a Mac in for it."""
    found = REAL_DEVICE()
    assert set(found) == {
        "system",
        "macos",
        "darwin",
        "arch",
        "chip",
        "apple_silicon",
        "rosetta",
        "jetson",
    }
    assert found["jetson"] is None or found["system"] == "Linux"  # an L4T release only on a Jetson
    assert found["arch"] == platform.machine()
    if platform.system() == "Darwin":
        assert found["system"] == "macOS" and found["macos"]
        assert found["apple_silicon"] is (platform.machine() == "arm64")
        assert found["darwin"] == int(platform.release().split(".")[0])
    else:
        assert found["apple_silicon"] is False and found["chip"] is None
        assert found["darwin"] is None and found["rosetta"] is False


def test_the_engine_command_is_docker_for_cuda_and_the_engine_itself_for_silicon(
    tmp_path: Path, device: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CUDA engine in Docker: the engine's own words after its image, the source moved into Docker's environment;
    the silicon engine's words with its source moved into its environment (engine 0.1.3 reads it there: every user of
    the device reads a running program's words, M4); Docker asked once whether its daemon is rootless."""
    from pictograph.local import _engine
    from pictograph.local._engine import EngineCommand, engine_command

    bundle_dir, logs = tmp_path / "b", tmp_path / "logs"
    args = [
        "run",
        "--bundle",
        str(bundle_dir),
        "--source",
        "camera",
        "--exit-on-stdin-close",
        "--headless",
    ]
    silicon = engine_command(
        Path("/x/engine"), args, accelerator="silicon", bundle_dir=bundle_dir, offline=True
    )
    without_source = [w for w in args if w not in ("--source", "camera")]
    assert silicon == EngineCommand(
        Path("/x/engine"),
        without_source,
        {"PICTOGRAPH_LOCAL_MODE": "offline", "PICTOGRAPH_LOCAL_SOURCE": "camera"},
    ), (
        "the silicon engine has no image to pull: its words with no source, the source and the device's mode in its "
        "environment (it checks its outputs' destinations against the mode)"
    )
    connected = engine_command(
        Path("/x/engine"), args, accelerator="silicon", bundle_dir=bundle_dir, offline=False
    )
    assert connected.env == {
        "PICTOGRAPH_LOCAL_MODE": "connected",
        "PICTOGRAPH_LOCAL_SOURCE": "camera",
    }
    no_source = engine_command(
        Path("/x/engine"),
        without_source,
        accelerator="silicon",
        bundle_dir=bundle_dir,
        offline=False,
    )
    assert no_source.env == {"PICTOGRAPH_LOCAL_MODE": "connected"}, "none named: none handed"
    asked: list[str] = []
    monkeypatch.setattr(_engine, "docker_rootless", lambda docker: asked.append(docker) or False)
    cuda = engine_command(
        Path("/usr/bin/docker"),
        args,
        accelerator="cuda",
        bundle_dir=bundle_dir,
        log_dir=logs,
        offline=False,
    )
    assert cuda.program == Path("/usr/bin/docker") and cuda.args[0] == "run"
    assert cuda.args[-5:] == [
        "run",
        "--bundle",
        str(bundle_dir),
        "--exit-on-stdin-close",
        "--headless",
    ]
    assert cuda.env == {"PICTOGRAPH_LOCAL_SOURCE": "camera"} and asked == ["/usr/bin/docker"]
    assert cuda.argv == ["/usr/bin/docker", *cuda.args]
    assert "--pull" not in cuda.args, "connected: Docker may fetch a missing image"
    held = engine_command(
        Path("/usr/bin/docker"),
        args,
        accelerator="cuda",
        bundle_dir=bundle_dir,
        offline=True,
        rootless=False,
    )
    assert held.args[:3] == ["run", "--pull", "never"], "offline: Docker never fetches the image"


@pytest.mark.parametrize(
    "bad", ["1280x720@30\x00ExecStart=/bin/sh", "1280x720@30\nx", "1280x720@30 x", "x1280x720"]
)
def test_a_camera_format_is_matched_whole(bad: str) -> None:
    with pytest.raises(ValueError, match="is not a camera format"):
        camera_format(bad)
    assert camera_format(" 1280x720@30 ") == "1280x720@30"


def test_doctor_names_a_missing_nvdec_library_and_its_fix(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A discrete GPU's host driver without libnvcuvid plays no video in the image with no software decoder (PRT only says GStreamer
    "is missing a plug-in"): doctor fails a `decoder` row with the package to install, says ok when it is there, and has
    no such row on a Jetson (V4L2 decoding) or where the device cannot say."""
    linux = {
        **MAC,
        "system": "Linux",
        "arch": "x86_64",
        "apple_silicon": False,
        "macos": None,
        "chip": None,
    }
    monkeypatch.setattr(doctor, "device", lambda: linux)
    monkeypatch.setattr(doctor, "cuda_present", lambda: True)
    image = "ghcr.io/pictograph-io/pictograph-local-cuda:0.1.1"
    monkeypatch.setattr(
        doctor,
        "_docker_facts",
        lambda: {"nvidia_runtime": True, "image_here": False, "image": image},
    )
    monkeypatch.setattr(doctor, "_video_devices", lambda: [])
    monkeypatch.setattr(engine, "jetson_release", lambda: None)

    def rows() -> dict[str, dict[str, Any]]:
        return {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: True)}

    monkeypatch.setattr(doctor, "_nvdec_present", lambda: False)
    monkeypatch.setattr(doctor, "_nvenc_present", lambda: False)
    missing = rows()
    assert list(missing)[:4] == ["system", "engine", "decoder", "encoder"]
    assert (
        missing["encoder"]["status"] == "warn"
    )  # headless runs encode nothing; the live view needs it
    assert (
        "libnvidia-encode.so.1" in missing["encoder"]["detail"]
        and "headless runs work" in missing["encoder"]["detail"]
    )
    assert missing["decoder"]["status"] == "fail"
    assert (
        "libnvcuvid.so.1" in missing["decoder"]["detail"]
        and "libnvidia-decode" in missing["decoder"]["detail"]
    )
    monkeypatch.setattr(doctor, "_nvdec_present", lambda: True)
    monkeypatch.setattr(doctor, "_nvenc_present", lambda: True)
    present = rows()
    assert present["decoder"]["status"] == "ok" and present["encoder"]["status"] == "ok"
    monkeypatch.setattr(doctor, "_nvdec_present", lambda: None)
    assert "decoder" not in rows()
    monkeypatch.setattr(doctor, "_nvdec_present", lambda: False)
    monkeypatch.setattr(engine, "jetson_release", lambda: "R36")
    jetson = rows()
    assert "decoder" not in jetson and "encoder" not in jetson


#: NVIDIA's list of what Docker gives a container (a CDI spec), cut to what names a library.
CDI_LIST = """---
cdiVersion: 0.5.0
kind: nvidia.com/gpu
containerEdits:
    mounts:
        - hostPath: /usr/lib/x86_64-linux-gnu/libcuda.so.580.196.07
          containerPath: /usr/lib/x86_64-linux-gnu/libcuda.so.580.196.07
"""
CDI_VIDEO = """        - hostPath: /usr/lib/x86_64-linux-gnu/libnvcuvid.so.580.196.07
          containerPath: /usr/lib/x86_64-linux-gnu/libnvcuvid.so.580.196.07
        - hostPath: /usr/lib/x86_64-linux-gnu/libnvidia-encode.so.580.196.07
          containerPath: /usr/lib/x86_64-linux-gnu/libnvidia-encode.so.580.196.07
"""


def test_doctor_says_when_docker_gives_a_container_no_decoder(
    home: LocalHome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Docker's --gpus gives a container the files on NVIDIA's list, written as the device boots: a decoder installed
    since is on the device and in no container. doctor read the device alone and said ok, and every run failed (an L4,
    2026-12-22). It reads the list Docker reads, and says the one command that writes it again."""
    monkeypatch.setattr(
        doctor,
        "device",
        lambda: {**MAC, "system": "Linux", "arch": "x86_64", "apple_silicon": False},
    )
    monkeypatch.setattr(doctor, "cuda_present", lambda: True)
    monkeypatch.setattr(doctor, "_video_devices", lambda: [])
    monkeypatch.setattr(engine, "jetson_release", lambda: None)
    monkeypatch.setattr(doctor, "_nvdec_present", lambda: True)
    monkeypatch.setattr(doctor, "_nvenc_present", lambda: True)
    static, made = tmp_path / "etc-cdi", tmp_path / "run-cdi"
    facts: dict[str, Any] = {
        "nvidia_runtime": True,
        "image_here": False,
        "image": "img",
        "version": "29.10.2",
        "cdi_dirs": [str(static), str(made)],
    }
    monkeypatch.setattr(doctor, "_docker_facts", lambda: dict(facts))

    def video() -> tuple[str, str, str]:
        found = {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: True)}
        return found["decoder"]["status"], found["encoder"]["status"], found["decoder"]["detail"]

    assert video()[:2] == ("ok", "ok"), "no list: Docker gives what is there"
    made.mkdir()
    (made / "nvidia.yaml").write_text(CDI_LIST)
    decoder, encoder, words = video()
    assert (decoder, encoder) == ("fail", "warn")
    assert f"`sudo nvidia-ctk cdi generate --output={made / 'nvidia.yaml'}`" in words
    facts["version"] = "28.5.1"
    assert video()[:2] == ("ok", "ok"), "Docker before 29.2 reads no list for --gpus"
    facts["version"], facts["cdi_dirs"] = "29.10.2", []
    assert video()[:2] == ("ok", "ok"), "its lists turned off"
    facts["cdi_dirs"] = [str(static), str(made)]
    static.mkdir()
    (static / "nvidia.yaml").write_text(CDI_LIST + CDI_VIDEO)
    assert video()[0] == "fail", "the later folder's list is the one Docker takes"
    (made / "nvidia.yaml").write_text(CDI_LIST + CDI_VIDEO)
    assert video()[:2] == ("ok", "ok")
    (made / "nvidia.yaml").write_text("kind: vendor.example/net\n")
    assert video()[:2] == ("ok", "ok"), "another vendor's list says nothing of the GPU"
    (static / "nvidia.yaml").write_text(CDI_LIST)
    assert f"--output={static / 'nvidia.yaml'}`" in video()[2], (
        "the list to write is the one there is"
    )


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        (
            {
                "Runtimes": {"nvidia": {}, "runc": {}},
                "ServerVersion": "29.10.2",
                "CDISpecDirs": ["/etc/cdi", "/var/run/cdi"],
            },
            (True, "29.10.2", ["/etc/cdi", "/var/run/cdi"]),
        ),
        ({"Runtimes": {"runc": {}}, "ServerVersion": "24.0.7"}, (False, "24.0.7", [])),
        (
            {"host": {"arch": "amd64"}},
            (None, None, []),
        ),  # Podman's `docker`: none of Docker's words
    ],
)
def test_docker_is_asked_once_for_its_runtime_its_version_and_its_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: dict[str, Any], expected: tuple[Any, ...]
) -> None:
    asked = tmp_path / "asked"
    docker = tmp_path / "docker"
    docker.write_text(
        f'#!/bin/sh\necho "$@" >> {asked}\n'
        f"case \"$1\" in info) cat <<'SAID'\n{json.dumps(said)}\nSAID\n;; *) exit 1;; esac\n"
    )
    docker.chmod(0o755)
    monkeypatch.setenv(engine.DOCKER_ENV, str(docker))
    facts = doctor._docker_facts()
    assert (facts["nvidia_runtime"], facts["version"], facts["cdi_dirs"]) == expected
    assert sum(line.startswith("info") for line in asked.read_text().splitlines()) == 1


def test_the_nvdec_probe_reads_the_library_or_the_linker_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()
    monkeypatch.setattr(doctor, "_LIBRARY_DIRS", (str(lib),))
    monkeypatch.setattr(doctor.shutil, "which", lambda name: f"/sbin/{name}")
    real = REAL_NVDEC_PRESENT

    def _no_ldconfig(*_a: object, **_k: object) -> None:
        raise OSError("no ldconfig")

    class Listed:
        def __init__(self, out: str) -> None:
            self.stdout = out

    monkeypatch.setattr(
        doctor.subprocess,
        "run",
        lambda *_a, **_k: Listed("libc.so.6 (libc6,x86-64) => /lib/libc.so.6\n"),
    )
    assert real() is False
    monkeypatch.setattr(
        doctor.subprocess,
        "run",
        lambda *_a, **_k: Listed("libnvcuvid.so.1 (libc6,x86-64) => /usr/lib/libnvcuvid.so.1\n"),
    )
    assert real() is True
    (lib / "libnvcuvid.so.1").write_bytes(b"")
    monkeypatch.setattr(doctor.subprocess, "run", _no_ldconfig)
    assert real() is True
    (lib / "libnvcuvid.so.1").unlink()
    assert real() is None
