"""A file a page hands Pictograph local to run - dropped on THE Run view or picked with Choose a file, as on
app.pictograph.io - kept on this device for the bundle's engine to open by its path (a browser hands a page bytes, never
a path): what each engine opens, refused in words before a byte is kept; streamed, hashed, 0600 in a 0700 folder, the
same bytes kept once; let go oldest first, never one in use. And the engine's own state, as the page reads it."""

from __future__ import annotations

import os
import socket
import stat
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pictograph.local import Hub, LocalHome, _doctor as doctor, _engine, _hub as hub_module, _media
from pictograph.local._errors import LocalConflictError, LocalInputError
from tests.unit.local.helpers import MAC, make_bundle
from tests.unit.local.test_hub import call
from tests.unit.local.test_install import SEQUOIA

JPEG = b"\xff\xd8\xff\xe0" + b"pictograph" * 200 + b"\xff\xd9"
CLIP = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 40


@pytest.fixture
def hub(home: LocalHome) -> Any:
    make_bundle(home)  # a silicon bundle, "street"
    make_bundle(home, name="gpu", accelerator="cuda")
    with Hub(home, port=0) as started:
        yield started


def media(hub: Hub, bundle: str, name: str, data: bytes, **kw: Any) -> Any:
    headers = {
        "Content-Type": "application/octet-stream",
        "X-Pictograph-Local-Name": name,
        **kw.pop("headers", {}),
    }
    return call(
        hub,
        "POST",
        f"/api/local/bundles/deployment/{bundle}/media",
        raw=data,
        headers=headers,
        **kw,
    )


def kept(home: LocalHome) -> list[Path]:
    root = home.root / "media"
    return sorted(p for p in root.rglob("*") if p.is_file()) if root.exists() else []


# ---------------------------------------------------------------------------------------------- the rules alone


@pytest.mark.parametrize(
    ("given", "made"),
    [
        ("street.mp4", "street.mp4"),
        ("../../etc/passwd.jpg", "passwd.jpg"),
        ("C:\\Users\\noah\\Desktop\\clip.MOV", "clip.MOV"),
        ("bad\x00na\nme.png", "badname.png"),
        (".hidden.mp4", "hidden.mp4"),
        ("caf\u0065\u0301.jpg", "caf\u00e9.jpg"),  # one form of each name: NFC
    ],
)
def test_a_files_own_name_is_kept_safe(given: str, made: str) -> None:
    assert _media.clean_name(given) == made


def test_a_name_with_nothing_left_or_too_long() -> None:
    for empty in ("", "   ", "../", "\x01\x02"):
        with pytest.raises(LocalInputError, match="Name the file"):
            _media.clean_name(empty)
    long = _media.clean_name("x" * 400 + ".mp4")
    assert len(long) == 160 and long.endswith(".mp4")


def test_what_each_engine_opens_is_what_it_takes() -> None:
    assert _media.media_kind("street.MP4", "silicon") == "video"
    assert _media.media_kind("IMG_0001.HEIC", "silicon") == "image"
    assert _media.media_kind("scan.tiff", None) == "image", (
        "a bundle that names none is the silicon engine's"
    )
    with pytest.raises(LocalInputError) as webm:
        _media.media_kind("clip.webm", "silicon")
    assert webm.value.code == "unsupported_media"
    assert "A Mac's engine runs videos (M4V, MOV, MP4) and images (" in webm.value.message
    assert _media.media_kind("clip.webm", "cuda") == "video"
    with pytest.raises(LocalInputError) as photo:
        _media.media_kind("photo.jpg", "cuda")
    assert (
        photo.value.message
        == "An NVIDIA engine runs videos (AVI, M4V, MKV, MOV, MP4, MTS, TS, WEBM): photo.jpg is neither."
    )
    with pytest.raises(LocalInputError):
        _media.media_kind("no-extension", "silicon")


class Chunks:
    """A body read a little at a time, as a socket gives it, that may end early."""

    def __init__(self, data: bytes, *, cut: int | None = None) -> None:
        self.data = data if cut is None else data[:cut]
        self.at = 0

    def read(self, size: int, /) -> bytes:
        chunk = self.data[self.at : self.at + min(size, 777)]
        self.at += len(chunk)
        return chunk


def test_a_file_is_streamed_kept_private_and_kept_once(tmp_path: Path) -> None:
    home = tmp_path / "home"
    first = _media.store(home, Chunks(CLIP), len(CLIP), "street.mp4", kind="video")
    path = Path(first["path"])
    assert (
        path.read_bytes() == CLIP
        and path.name == "street.mp4"
        and path.parent.parent == home / "media"
    )
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert (
        stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        and stat.S_IMODE((home / "media").stat().st_mode) == 0o700
    )
    assert first["reused"] is False and first["bytes"] == len(CLIP) and len(first["sha256"]) == 64
    again = _media.store(home, Chunks(CLIP), len(CLIP), "renamed.mp4", kind="video")
    assert again["path"] == first["path"] and again["reused"] is True, (
        "the same bytes are the file already kept"
    )
    assert [p.name for p in (home / "media").rglob("*") if p.is_file()] == ["street.mp4"]


def test_a_file_that_does_not_arrive_whole_leaves_nothing(tmp_path: Path) -> None:
    home = tmp_path / "home"
    with pytest.raises(LocalInputError) as caught:
        _media.store(home, Chunks(CLIP, cut=100), len(CLIP), "street.mp4", kind="video")
    assert caught.value.code == "incomplete_body" and "100 of" in caught.value.message
    assert list((home / "media").iterdir()) == []


def test_a_file_the_disk_has_no_room_for_is_refused_before_a_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setattr(
        _media.shutil, "disk_usage", lambda _p: SimpleNamespace(free=_media.FREE_AFTER + 10)
    )
    read: list[int] = []

    class Watched(Chunks):
        def read(self, size: int, /) -> bytes:
            read.append(size)
            return super().read(size)

    with pytest.raises(LocalConflictError) as caught:
        _media.store(home, Watched(CLIP), len(CLIP), "street.mp4", kind="video")
    assert caught.value.code == "disk_full" and "make room first" in caught.value.message
    assert read == [] and list((home / "media").iterdir()) == []


def test_the_least_recently_used_go_first_never_one_in_use(tmp_path: Path) -> None:
    root = tmp_path / "media"
    root.mkdir()
    now = time.time()
    folders = []
    for n in range(6):
        folder = root / f"{n:024x}"
        folder.mkdir()
        (folder / f"clip{n}.mp4").write_bytes(b"x" * 1000)
        os.utime(folder, (now - 600 + n * 60, now - 600 + n * 60))  # clip5 the newest
        folders.append(folder)
    old_incoming = root / ".incoming-old"
    old_incoming.write_bytes(b"y")
    os.utime(old_incoming, (now - 7200, now - 7200))
    new_incoming = root / ".incoming-new"
    new_incoming.write_bytes(b"y")  # a page writing it now
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "keep.mp4").write_bytes(b"z")
    (root / "linked").symlink_to(outside)
    gone = _media.prune(root, keep_paths={str(folders[0] / "clip0.mp4")}, keep=2, budget=10_000)
    assert sorted(p.name for p in gone) == sorted(f.name for f in folders[1:4]), (
        "past the newest two, oldest first"
    )
    assert folders[0].exists(), "the oldest, but a bundle runs it: kept"
    assert folders[4].exists() and folders[5].exists()
    assert not old_incoming.exists() and new_incoming.exists()
    assert (outside / "keep.mp4").exists() and (root / "linked").is_symlink(), (
        "a link is never followed"
    )
    # a budget lets go past it, newest first kept
    gone = _media.prune(root, keep_paths=set(), keep=10, budget=1500)
    assert [p.name for p in gone] == [folders[4].name, folders[0].name]


# ---------------------------------------------------------------------------------------------- the hub's route


def test_a_dropped_image_is_kept_and_its_path_is_the_source_to_run(
    hub: Hub, home: LocalHome
) -> None:
    answer = media(hub, "street", "IMG_0042.jpg", JPEG)
    assert answer.status == 201, answer.body
    said = answer.json()
    path = Path(said["path"])
    assert said["kind"] == "image" and said["name"] == "IMG_0042.jpg" and said["bytes"] == len(JPEG)
    assert path.read_bytes() == JPEG and path.is_relative_to(home.root / "media")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    again = media(hub, "street", "same-bytes.jpg", JPEG)
    assert (
        again.status == 201
        and again.json()["path"] == said["path"]
        and again.json()["reused"] is True
    )
    # the path is a source the session takes as it takes any file
    assert hub_module.check_source(said["path"]) == said["path"]


def test_each_bundle_takes_what_its_engine_opens(hub: Hub, home: LocalHome) -> None:
    refused = media(hub, "street", "clip.webm", CLIP)
    assert refused.status == 400 and refused.json()["code"] == "unsupported_media"
    assert "A Mac's engine runs videos" in refused.json()["detail"]
    assert refused.headers.get("connection") == "close", (
        "its body was never read: the connection is not reused"
    )
    assert kept(home) == []
    assert media(hub, "gpu", "clip.webm", CLIP).status == 201, "an NVIDIA engine plays WebM"
    photo = media(hub, "gpu", "photo.jpg", JPEG)
    assert photo.status == 400 and "photo.jpg is neither" in photo.json()["detail"]
    assert media(hub, "street", "street.mp4", CLIP).json()["kind"] == "video"


def test_only_this_devices_page_hands_it_a_file(hub: Hub, home: LocalHome) -> None:
    assert media(hub, "street", "a.jpg", JPEG, token=None).status == 401
    assert (
        media(hub, "street", "a.jpg", JPEG, headers={"Origin": "https://evil.example"}).status
        == 403
    )
    assert media(hub, "street", "a.jpg", JPEG, host="evil.example:80").status == 403
    assert call(hub, "GET", "/api/local/bundles/deployment/street/media").status == 405
    assert media(hub, "nothing", "a.jpg", JPEG).status == 404
    assert kept(home) == []


def test_a_file_without_its_name_empty_or_too_large_is_refused_before_a_byte(
    hub: Hub, home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    nameless = call(
        hub,
        "POST",
        "/api/local/bundles/deployment/street/media",
        raw=JPEG,
        headers={"Content-Type": "image/jpeg"},
    )
    assert nameless.status == 400 and nameless.json()["code"] == "invalid_media"
    empty = media(hub, "street", "a.jpg", b"")
    assert empty.status == 400 and "a.jpg is empty" in empty.json()["detail"]
    monkeypatch.setattr(hub_module._media, "MAX_MEDIA", 1024)
    large = media(hub, "street", "big.mp4", b"", length=4096)  # announced, never sent
    assert large.status == 413 and large.json()["code"] == "payload_too_large"
    assert kept(home) == []


def test_a_file_the_disk_has_no_room_for_is_refused_and_its_connection_closed(
    hub: Hub, home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        _media.shutil, "disk_usage", lambda _p: SimpleNamespace(free=_media.FREE_AFTER + 10)
    )
    full = media(hub, "street", "street.mp4", CLIP)
    assert full.status == 409 and full.json()["code"] == "disk_full"
    # its body was never read: the connection is closed, never read on as the next request
    assert full.headers.get("connection") == "close"
    assert kept(home) == []


def test_a_page_that_goes_away_mid_file_leaves_nothing(hub: Hub, home: LocalHome) -> None:
    with socket.create_connection(("127.0.0.1", hub.port), timeout=10) as conn:
        head = (
            f"POST /api/local/bundles/deployment/street/media HTTP/1.1\r\nHost: 127.0.0.1:{hub.port}\r\n"
            f"X-Pictograph-Local: {hub.token}\r\nX-Pictograph-Local-Name: street.mp4\r\nContent-Length: 100000\r\n\r\n"
        )
        conn.sendall(head.encode() + CLIP[:300])
    deadline = time.time() + 10
    while time.time() < deadline and any((home.root / "media").glob(".incoming-*")):
        time.sleep(0.05)
    assert kept(home) == [], "nothing kept, the half-written file removed"


# ---------------------------------------------------------------------------------------------- the engine's state


def test_the_status_says_the_engines_state_and_the_fix(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch, fake_engine: Path, tmp_path: Path
) -> None:
    with Hub(home, port=0) as hub:
        engine = call(hub, "GET", "/api/local/status").json()["engine"]
        assert engine["state"] == "ready" and engine["path"] == str(fake_engine)
    broken = tmp_path / "broken-engine"
    broken.write_text("#!/bin/sh\necho 'dyld: Library not loaded' >&2\nexit 134\n")
    broken.chmod(0o755)
    monkeypatch.setenv("PICTOGRAPH_LOCAL_ENGINE", str(broken))
    with Hub(home, port=0) as hub:
        engine = call(hub, "GET", "/api/local/status").json()["engine"]
        assert engine["state"] == "failed" and "Library not loaded" in engine["detail"]
        assert engine["fix"].startswith("pip install --force-reinstall 'pictograph-local-engine")
    monkeypatch.delenv("PICTOGRAPH_LOCAL_ENGINE")
    monkeypatch.setattr(_engine, "companion_engine", lambda: None)
    with Hub(home, port=0) as hub:
        status = call(hub, "GET", "/api/local/status").json()
        assert status["engine"]["state"] == "missing"
        assert status["engine"]["fix"] == f"pip install '{_engine.engine_requirement()}'", (
            "the command alone, to copy"
        )
        assert status["engine"]["docs_url"] == "https://pictograph.io/docs/pictograph-local#install"
        silicon = next(a for a in status["accelerators"] if a["name"] == "silicon")
        assert (
            silicon["available"] is False
            and "PICTOGRAPH_LOCAL_ENGINE" not in silicon["detail"] + silicon["fix"]
        )
        # a camera list the engine could not give is a refusal saying why, never an empty list
        cameras = call(hub, "GET", "/api/local/cameras")
        assert cameras.status == 409 and cameras.json()["code"] == "engine_not_installed"
        assert "pip install 'pictograph-local-engine" in cameras.json()["detail"]
    monkeypatch.setattr(doctor, "device", lambda: dict(SEQUOIA))
    with Hub(home, port=0) as hub:
        engine = call(hub, "GET", "/api/local/status").json()["engine"]
        assert engine["state"] == "unsupported" and "needs macOS 26" in engine["detail"]
        cameras = call(hub, "GET", "/api/local/cameras")
        assert cameras.status == 409 and cameras.json()["code"] == "engine_unsupported"
    monkeypatch.setattr(
        doctor, "device", lambda: {**MAC, "system": "Linux", "apple_silicon": False}
    )
    with Hub(home, port=0) as hub:
        assert call(hub, "GET", "/api/local/status").json()["engine"] == {"state": "none"}


def test_the_camera_list_on_linux_is_this_devices_v4l2_cameras(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As the CLI's `cameras` says them: a Linux + CUDA device's engine opens /dev/videoN, so its list is the V4L2 devices -
    never the Mac engine asked on Linux (it was, and failed: the page read the failure as "no camera")."""
    monkeypatch.setattr(
        doctor, "device", lambda: {**MAC, "system": "Linux", "apple_silicon": False}
    )
    monkeypatch.setattr(
        _engine,
        "v4l2_cameras",
        lambda: {
            "type": "cameras",
            "access": "authorized",
            "cameras": [{"index": 0, "id": "usb-046d", "name": "C920"}],
        },
    )

    def no_mac_engine() -> Path:
        raise AssertionError("the Mac engine was asked on Linux")

    monkeypatch.setattr(_engine, "find_engine", no_mac_engine)
    with Hub(home, port=0) as hub:
        answer = call(hub, "GET", "/api/local/cameras")
        assert answer.status == 200, answer.body
        assert answer.json() == {
            "access": "authorized",
            "cameras": [{"index": 0, "id": "usb-046d", "name": "C920"}],
        }
