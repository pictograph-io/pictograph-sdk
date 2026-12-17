"""A bundle carried to a machine with no network (pictograph.local._transfer): one archive, its manifest first with
every file's SHA-256, the SDK's version and what its engine needs; an import that checks every file before it keeps
anything, sends nothing anywhere, and keeps it as a pull does (a new version, its settings kept). And the Linux + CUDA
engine's image (pictograph.local._engine_image): exported only as the pinned image, imported only when it is.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest
from pytest_httpx import HTTPXMock
from typer.testing import CliRunner

from pictograph.cli._app import app
from pictograph.cli._errors import ExitCode
from pictograph.local import LocalConflictError, LocalHome, LocalInputError
from pictograph.local._secrets import set_secret
from pictograph.local._transfer import MANIFEST, export_bundle, import_bundle
from pictograph.local._versions import Versions
from tests.unit.local.helpers import make_bundle
from tests.unit.local.test_versions import _pull


def _members(archive: Path) -> list[tarfile.TarInfo]:
    with tarfile.open(archive) as tar:
        return tar.getmembers()


def _head(archive: Path) -> dict[str, Any]:
    with tarfile.open(archive) as tar:
        raw = tar.extractfile(MANIFEST)
        assert raw is not None
        found: dict[str, Any] = json.loads(raw.read())
        return found


def _rewrite(archive: Path, out: Path, change: Any) -> None:
    """``archive`` copied to ``out`` member by member, ``change(name, data) -> (name, data) | None`` on each."""
    with tarfile.open(archive) as src, tarfile.open(out, "w", format=tarfile.PAX_FORMAT) as dst:
        for member in src.getmembers():
            raw = src.extractfile(member)
            data = raw.read() if raw is not None else b""
            changed = change(member.name, data)
            if changed is None:
                continue
            name, data = changed
            info = tarfile.TarInfo(name)
            info.size = len(data)
            dst.addfile(info, io.BytesIO(data))


@pytest.fixture
def other(tmp_path: Path) -> LocalHome:
    """The machine across the air gap: a home of its own, offline."""
    home = LocalHome(tmp_path / "air-gapped")
    home.make(home.root)
    home.set_mode("offline")
    return home


def test_an_export_carries_the_version_as_pulled_with_every_files_sha256(
    home: LocalHome, tmp_path: Path
) -> None:
    bundle = _pull(home, b"1" * 64, spec="carried")
    version = Path(bundle.dir) / "versions" / str(bundle.local_version)
    compiled = version / "models" / "Street detector" / "model.mlmodelc"
    compiled.mkdir()
    (compiled / "coremldata.bin").write_bytes(b"made here")
    (version / "models" / "Street detector" / "proof.json").write_text("{}")
    set_secret(bundle, "HOOK_SECRET", "never-carried")
    bundle.update_settings({"source": "camera:1"})
    archive = tmp_path / "street.tar"
    done = export_bundle(home, "deployment", "street", archive)
    assert done["version"] == bundle.local_version and done["output"] == str(archive)
    assert stat.S_IMODE(archive.stat().st_mode) == 0o600
    members = _members(archive)
    assert members[0].name == MANIFEST, (
        "its manifest first: an import reads it before anything else"
    )
    names = [m.name for m in members[1:]]
    assert "bundle/bundle.json" in names and "bundle/spec.json" in names
    assert not any("model.mlmodelc" in n or n.endswith("proof.json") for n in names), (
        "what an engine makes where it runs is made again where it lands"
    )
    assert not any(n.endswith(("settings.json", "secrets.env")) for n in names)
    head = _head(archive)
    assert head["sdk"]["version"] and head["engine"]["platform"] == "macOS + Apple silicon"
    assert head["engine"]["package"].startswith("pictograph-local-engine")
    with tarfile.open(archive) as tar:
        for f in head["files"]:
            raw = tar.extractfile(f"bundle/{f['path']}")
            assert raw is not None
            data = raw.read()
            assert (len(data), hashlib.sha256(data).hexdigest()) == (f["bytes"], f["sha256"])
    with tarfile.open(archive) as tar:
        raw = tar.extractfile("bundle/bundle.json")
        assert raw is not None
        assert "local_version" not in json.loads(raw.read()), (
            "a bundle on its own: its paths its own"
        )


def test_an_import_across_the_gap_sends_nothing_and_keeps_it_whole(
    home: LocalHome, other: LocalHome, tmp_path: Path, httpx_mock: HTTPXMock
) -> None:
    original = _pull(home, b"1" * 64, spec="carried")
    archive = tmp_path / "street.tar"
    export_bundle(home, "deployment", "street", archive)
    prepared: list[Path] = []
    bundle, head = import_bundle(
        other, archive, kind="deployment", prepare=lambda v: prepared.append(Path(v.dir))
    )
    assert httpx_mock.get_requests() == [], (
        "an air-gapped machine imports offline: nothing is sent anywhere"
    )
    assert bundle.name == "street" and bundle.spec() == {"version": 1, "name": "carried"}
    assert head["version"] == original.local_version
    assert prepared == [Path(bundle.dir) / "versions" / str(bundle.local_version)]
    a = Path(original.dir) / "versions" / str(original.local_version) / "models" / "Street detector"
    b = Path(bundle.dir) / "versions" / str(bundle.local_version) / "models" / "Street detector"
    assert sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file()) == sorted(
        p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file()
    )
    assert bundle.manifest["imported_at"]
    assert other.bundle("deployment", "street").settings()["source"] is None, (
        "its settings are the machine's own"
    )


def test_an_import_beside_a_bundle_of_it_adds_a_version_and_keeps_its_settings(
    home: LocalHome, other: LocalHome, tmp_path: Path
) -> None:
    _pull(home, b"1" * 64, spec="one")
    first = tmp_path / "one.tar"
    export_bundle(home, "deployment", "street", first)
    _pull(home, b"2" * 64, spec="two")
    second = tmp_path / "two.tar"
    export_bundle(home, "deployment", "street", second)
    kept, _ = import_bundle(other, first, kind="deployment")
    kept.update_settings({"confidence": 0.7})
    again, _ = import_bundle(other, second, kind="deployment")
    assert again.spec()["name"] == "two" and again.settings()["confidence"] == 0.7
    assert len(Versions(Path(again.dir), "deployment").state()["versions"]) == 2, (
        "the one before kept"
    )
    named, _ = import_bundle(other, first, kind="deployment", name="street-2")
    assert named.name == "street-2" and named.manifest["name"] == "street-2"


def test_a_bundle_from_before_versions_exports_too(home: LocalHome, tmp_path: Path) -> None:
    make_bundle(home)
    archive = tmp_path / "flat.tar"
    done = export_bundle(home, "deployment", "street", archive)
    names = [m.name for m in _members(archive)]
    assert "bundle/models/street-detector/model.mlpackage" not in names, "a folder is no file"
    assert {
        "bundle/bundle.json",
        "bundle/spec.json",
        "bundle/configs.json",
        "bundle/visualization.json",
    } <= set(names)
    assert done["files"] == len(names) - 1


@pytest.mark.parametrize(
    ("key", "named"),
    [("spec", "../outside.json"), ("spec", "/etc/hosts"), ("model", "../outside-models")],
)
def test_a_bundle_naming_a_file_outside_its_folder_is_never_exported(
    home: LocalHome, tmp_path: Path, key: str, named: str
) -> None:
    """A bundle from before versions exports the files its manifest names: one carried in from elsewhere could name any
    file of this machine (the review's I7). A name outside the bundle's folder refuses the export, and nothing is
    written."""
    folder = make_bundle(home)
    (folder.parent / "outside.json").write_text('{"private": true}')
    (folder.parent / "outside-models").mkdir()
    (folder.parent / "outside-models" / "weights.bin").write_bytes(b"private")
    manifest = json.loads((folder / "bundle.json").read_text())
    if key == "spec":
        manifest["spec"] = named
    else:
        manifest["models"][0]["dir"] = named
    (folder / "bundle.json").write_text(json.dumps(manifest))
    archive = tmp_path / "out.tar"
    with pytest.raises(LocalInputError, match="not inside its folder"):
        export_bundle(home, "deployment", "street", archive)
    assert not archive.exists()


@pytest.mark.parametrize(
    ("why", "change", "words"),
    [
        (
            "a byte changed",
            lambda n, d: (
                (n, d.replace(b'"carried"', b'"CARRIED"')) if n == "bundle/spec.json" else (n, d)
            ),
            "did not arrive whole",
        ),
        ("a file missing", lambda n, d: None if n == "bundle/configs.json" else (n, d), "lacks"),
        ("a file added", lambda n, d: (n, d), "which its manifest does not name"),
        ("its manifest not first", None, "first file"),
        (
            "a path out of its folder",
            lambda n, d: (
                (n, d.replace(b'"spec.json"', b'"../spec.json"')) if n == MANIFEST else (n, d)
            ),
            "out of its folder",
        ),
    ],
)
def test_an_archive_that_is_not_whole_installs_nothing(
    home: LocalHome, other: LocalHome, tmp_path: Path, why: str, change: Any, words: str
) -> None:
    _pull(home, b"1" * 64, spec="carried")
    archive = tmp_path / "street.tar"
    export_bundle(home, "deployment", "street", archive)
    broken = tmp_path / "broken.tar"
    if why == "its manifest not first":
        with tarfile.open(archive) as src, tarfile.open(broken, "w") as dst:
            members = src.getmembers()
            for member in [*members[1:], members[0]]:
                dst.addfile(member, src.extractfile(member))
    else:
        _rewrite(archive, broken, change)
        if why == "a file added":
            with tarfile.open(broken, "a") as tar:
                info = tarfile.TarInfo("bundle/extra.bin")
                info.size = 3
                tar.addfile(info, io.BytesIO(b"xyz"))
    with pytest.raises(LocalInputError, match=words) as caught:
        import_bundle(other, broken, kind="deployment")
    assert "Nothing was installed" in caught.value.message
    kind_dir = other.kind_dir("deployment")
    assert (
        not kind_dir.exists()
        or [p.name for p in kind_dir.iterdir() if not p.name.endswith(".lock")] == []
    )


def test_a_link_in_an_archive_refuses_it_whole(
    home: LocalHome, other: LocalHome, tmp_path: Path
) -> None:
    _pull(home, b"1" * 64)
    archive = tmp_path / "street.tar"
    export_bundle(home, "deployment", "street", archive)
    with tarfile.open(archive, "a") as tar:
        link = tarfile.TarInfo("bundle/spec-link.json")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        tar.addfile(link)
    with pytest.raises(LocalInputError, match="link or a special file"):
        import_bundle(other, archive, kind="deployment")


def test_an_archive_of_the_other_kind_or_a_name_taken_is_refused_in_words(
    home: LocalHome, other: LocalHome, tmp_path: Path
) -> None:
    _pull(home, b"1" * 64)
    archive = tmp_path / "street.tar"
    export_bundle(home, "deployment", "street", archive)
    with pytest.raises(LocalInputError, match="local deployments import") as kind:
        import_bundle(other, archive, kind="workflow")
    assert kind.value.code == "bundle_kind"
    make_bundle(
        other, extra={"source": {"type": "deployment", "id": "someone-else", "name": "Other"}}
    )
    with pytest.raises(LocalConflictError, match="is here already"):
        import_bundle(other, archive, kind="deployment")


def test_export_and_import_from_the_cli(
    home: LocalHome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pull(home, b"1" * 64, spec="cli")
    archive = tmp_path / "street.tar"
    runner = CliRunner()
    monkeypatch.setenv("COLUMNS", "200")
    out = runner.invoke(
        app, ["local", "deployments", "export", "street", "--output", str(archive), "--json"]
    )
    assert out.exit_code == 0, out.output
    assert json.loads(out.stdout)["output"] == str(archive)
    there = tmp_path / "there"
    monkeypatch.setenv("PICTOGRAPH_LOCAL_HOME", str(there))
    monkeypatch.setenv("PICTOGRAPH_LOCAL_MODE", "offline")
    back = runner.invoke(app, ["local", "deployments", "import", str(archive), "--json"])
    assert back.exit_code == 0, back.output
    assert json.loads(back.stdout)["archive"]["version"] and LocalHome(there).bundle(
        "deployment", "street"
    )
    refused = runner.invoke(app, ["local", "workflows", "import", str(archive)])
    assert refused.exit_code == int(ExitCode.INVALID)


# ------------------------------------------------------------------------------------------------------- the engine


def _docker_archive(path: Path, *, tag: str, layers: list[bytes], tamper: bool = False) -> str:
    """A ``docker save`` archive of one image: its config's digest."""
    diff_ids = [f"sha256:{hashlib.sha256(layer).hexdigest()}" for layer in layers]
    config = json.dumps(
        {"architecture": "amd64", "os": "linux", "rootfs": {"type": "layers", "diff_ids": diff_ids}}
    )
    raw = config.encode()
    digest = hashlib.sha256(raw).hexdigest()
    if tamper:
        raw = raw.replace(b"amd64", b"arm64")
    with tarfile.open(path, "w") as tar:
        entries = [
            {
                "Config": f"blobs/sha256/{digest}",
                "RepoTags": [tag],
                "Layers": [f"blobs/sha256/{d[7:]}" for d in diff_ids],
            }
        ]
        for name, data in [
            ("manifest.json", json.dumps(entries).encode()),
            (f"blobs/sha256/{digest}", raw),
            *[(f"blobs/sha256/{d[7:]}", layer) for d, layer in zip(diff_ids, layers, strict=True)],
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return f"sha256:{digest}"


@pytest.fixture
def docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Docker as a script: `image inspect` answered from a state file, `save` writing the archive the state names,
    `load` marking the image loaded (a classic store: no digest kept), each call recorded."""
    state = tmp_path / "docker-state.json"
    script = tmp_path / "bin" / "docker"
    script.parent.mkdir()
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, shutil, sys\n"
        f"state_path = {str(state)!r}\n"
        "state = json.load(open(state_path))\n"
        "state.setdefault('calls', []).append(sys.argv[1:])\n"
        "args = sys.argv[1:]\n"
        "code = 0\n"
        "if args[:2] == ['image', 'inspect']:\n"
        "    found = state['images'].get(args[-1])\n"
        "    if found is None:\n"
        "        code = 1\n"
        "    else:\n"
        "        print(json.dumps(found))\n"
        "elif args[0] == 'save':\n"
        "    shutil.copyfile(state['archive'], args[2])\n"
        "elif args[0] == 'load':\n"
        "    state['images'].update(state.get('after_load', {}))\n"
        "json.dump(state, open(state_path, 'w'))\n"
        "sys.exit(code)\n"
    )
    script.chmod(0o755)
    monkeypatch.setenv("PICTOGRAPH_LOCAL_DOCKER", str(script))
    return state


def _state(path: Path, **values: Any) -> None:
    path.write_text(json.dumps({"images": {}, **values}))


def test_the_engine_is_exported_only_as_the_pinned_image(
    docker: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pictograph.local import _engine_image
    from pictograph.local._errors import EngineNotFoundError

    archive = tmp_path / "saved.tar"
    layers = [b"layer-1", b"layer-2"]
    ref = "registry.example/engine:1.0@sha256:" + "a" * 64
    config = _docker_archive(archive, tag="registry.example/engine:1.0", layers=layers)
    diff_ids = [f"sha256:{hashlib.sha256(x).hexdigest()}" for x in layers]
    image = {"Id": "sha256:" + "b" * 64, "RootFS": {"Layers": diff_ids}}
    monkeypatch.setenv("PICTOGRAPH_LOCAL_CUDA_IMAGE", ref)
    monkeypatch.setenv("PICTOGRAPH_LOCAL_CUDA_IMAGE_CONFIG", config)
    _state(docker, archive=str(archive))
    with pytest.raises(EngineNotFoundError, match="not on this machine"):
        _engine_image.export_engine(tmp_path / "engine.tar")
    _state(docker, archive=str(archive), images={ref: image, "registry.example/engine:1.0": image})
    done = _engine_image.export_engine(tmp_path / "engine.tar")
    assert done["config"] == config and (tmp_path / "engine.tar").is_file()
    saves = [c for c in json.loads(docker.read_text())["calls"] if c[0] == "save"]
    assert saves[0][-1] == "registry.example/engine:1.0", "saved by its tag: the archive carries it"
    monkeypatch.setenv("PICTOGRAPH_LOCAL_CUDA_IMAGE_CONFIG", "sha256:" + "c" * 64)
    with pytest.raises(LocalInputError, match="another engine image"):
        _engine_image.export_engine(tmp_path / "other.tar")
    assert not (tmp_path / "other.tar").exists() and not (tmp_path / ".other.tar.part").exists()


def test_the_engine_is_imported_only_when_it_is_the_pinned_image_and_found_by_its_id_where_no_digest_is_kept(
    docker: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pictograph.local import _engine_image

    home = LocalHome(tmp_path / "home")
    archive = tmp_path / "engine.tar"
    layers = [b"layer-1"]
    ref = "registry.example/engine:1.0@sha256:" + "a" * 64
    config = _docker_archive(archive, tag="registry.example/engine:1.0", layers=layers)
    diff_ids = [f"sha256:{hashlib.sha256(x).hexdigest()}" for x in layers]
    loaded = {"Id": "sha256:" + "d" * 64, "RootFS": {"Layers": diff_ids}}
    monkeypatch.setenv("PICTOGRAPH_LOCAL_CUDA_IMAGE", ref)
    monkeypatch.setenv("PICTOGRAPH_LOCAL_CUDA_IMAGE_CONFIG", "sha256:" + "e" * 64)
    _state(docker, after_load={"registry.example/engine:1.0": loaded, loaded["Id"]: loaded})
    with pytest.raises(LocalInputError, match="another engine image"):
        _engine_image.import_engine(home, archive)
    assert not [c for c in json.loads(docker.read_text()).get("calls", []) if c[0] == "load"], (
        "refused before loading"
    )
    monkeypatch.setenv("PICTOGRAPH_LOCAL_CUDA_IMAGE_CONFIG", config)
    done = _engine_image.import_engine(home, archive)
    assert done["runs_by"] == loaded["Id"], (
        "a classic store kept no digest: the verified image by its id"
    )
    record = json.loads((home.root / "engine.json").read_text())
    assert record["image"] == ref and record["config"] == config and record["diff_ids"] == diff_ids
    tampered = tmp_path / "tampered.tar"
    _docker_archive(tampered, tag="registry.example/engine:1.0", layers=layers, tamper=True)
    with pytest.raises(LocalInputError, match="did not arrive whole"):
        _engine_image.import_engine(home, tampered)
    # a run of the pinned image takes the one the import verified (a developer's own image is always as named)
    monkeypatch.delenv("PICTOGRAPH_LOCAL_CUDA_IMAGE")
    monkeypatch.setattr(_engine_image._engine, "CUDA_IMAGE_DEFAULT", ref)
    assert (
        _engine_image.runnable_image(os.environ["PICTOGRAPH_LOCAL_DOCKER"], home.root)
        == loaded["Id"]
    )
    state = json.loads(docker.read_text())
    state["images"][loaded["Id"]] = {
        "Id": loaded["Id"],
        "RootFS": {"Layers": ["sha256:" + "f" * 64]},
    }
    docker.write_text(json.dumps(state))
    assert _engine_image.runnable_image(os.environ["PICTOGRAPH_LOCAL_DOCKER"], home.root) == ref, (
        "an image whose layers are not the ones verified is never run in the pin's place"
    )
