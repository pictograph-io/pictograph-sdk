"""A local bundle's versions (pictograph.local._versions): a pull or a refresh never removes or rewrites a file a running
engine may hold, the version before stays on disk, a rollback switches back at once (its service started again on it),
``--keep N`` removes only what no engine can be running, and a bundle from before versions keeps working.

The engine's side of it, held here: it is handed the bundle's folder (never replaced: a CUDA container's bind mount
pins it), reads the bundle's own manifest once as a session opens, and every file that manifest names lies in ONE
version's folder - so a run holds one complete, unchanging bundle whatever comes after it.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from pictograph.local import LocalConflictError, LocalHome, LocalNotFoundError, _service
from pictograph.local._bundle import Bundle, inside
from pictograph.local._errors import EngineError
from pictograph.local._pull import install
from pictograph.local._service import Services, start_service
from pictograph.local._versions import Versions, rollback
from pictograph.models.local import LocalBundle
from tests.unit.local.helpers import make_bundle
from tests.unit.local.test_service import ENDED_PRINT, FakeSystem

ARTIFACT_URL = "https://files.test/local/street-ane.tar?Expires=1&Signature=s"


def _tar(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _program(weights: bytes) -> bytes:
    return _tar(
        {
            "manifest.json": b'{"variant": "ios18-ane"}',
            "model.mlpackage/Manifest.json": b"{}",
            "model.mlpackage/Data/weights.bin": weights,
        }
    )


def _answer(weights: bytes = b"w" * 64, *, version: int = 3, spec: str = "v3") -> LocalBundle:
    program = _program(weights)
    return LocalBundle.model_validate(
        {
            "version": 1,
            "kind": "deployment",
            "name": "street",
            "accelerator": "silicon",
            "source": {"type": "deployment", "id": "dep-1", "name": "street"},
            "spec": {"version": 1, "name": spec},
            "models": [
                {
                    "id": "model",
                    "model_id": "m-1",
                    "name": "Street detector",
                    "version_id": f"v-{version}",
                    "version": version,
                    "precision": "fp16",
                    "config": {"_pictograph": {"class_names": ["car"]}},
                    "artifact": {
                        "url": ARTIFACT_URL,
                        "bytes": len(program),
                        "sha256": hashlib.sha256(program).hexdigest(),
                        "compute_units": "cpuAndNeuralEngine",
                    },
                }
            ],
            "visualization": {"class_seed": ["car"], "class_colors": {"car": "#ed3e49"}},
            "made_at": "2026-12-04T10:00:00Z",
        }
    )


class _Downloads:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def __call__(self, _url: str, path: Path, **options: Any) -> Path:
        path.write_bytes(self.data)
        if options.get("check") is not None:
            options["check"](path)
        return path


def _pull(home: LocalHome, weights: bytes = b"w" * 64, **kw: Any) -> Bundle:
    answer = _answer(weights, spec=kw.pop("spec", "v"))
    return install(home, answer, kind="deployment", download=_Downloads(_program(weights)), **kw)


def _ids(home: LocalHome) -> list[str]:
    return [
        v["id"]
        for v in Versions(home.kind_dir("deployment") / "street", "deployment").state()["versions"]
    ]


def _files(folder: Path) -> dict[str, tuple[int, bytes]]:
    """Every file under ``folder``: its inode and its bytes."""
    out = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            out[str(path.relative_to(folder))] = (path.stat().st_ino, path.read_bytes())
    return out


# ------------------------------------------------------------------------------------------------------- a pull


def test_a_pull_never_touches_the_version_a_run_holds_and_keeps_the_folder_it_was_handed(
    home: LocalHome,
) -> None:
    first = _pull(home, spec="first")
    held = Path(first.dir) / "versions" / str(first.local_version)
    before = _files(held)
    folder = Path(first.dir).stat().st_ino
    # an engine opened it: its manifest read once, a model file held open
    opened = Bundle.load(first.dir, "deployment")
    handle = (
        held / "models" / "Street detector" / "model.mlpackage" / "Data" / "weights.bin"
    ).open("rb")
    try:
        second = _pull(home, b"x" * 64, spec="second")
        assert second.local_version != first.local_version
        assert _files(held) == before, (
            "every file of the version before: the same file, the same bytes"
        )
        assert handle.read() == b"w" * 64
    finally:
        handle.close()
    assert Path(second.dir).stat().st_ino == folder, (
        "the folder an engine (or a container's bind mount) was handed"
    )
    assert opened.spec() == {"version": 1, "name": "first"}, (
        "a run's manifest names the version it opened"
    )
    assert Bundle.load(second.dir, "deployment").spec() == {"version": 1, "name": "second"}
    for key in ("spec", "configs", "visualization"):
        assert str(second.manifest[key]).startswith(f"versions/{second.local_version}/")
        inside(
            second.dir, str(second.manifest[key])
        )  # every path resolves inside the bundle's folder
    assert str(second.models[0]["coreml"]).startswith(f"versions/{second.local_version}/models/")


def test_prepare_is_handed_the_new_version_where_it_stays_before_the_switch(
    home: LocalHome,
) -> None:
    first = _pull(home)
    seen: list[tuple[Path, str | None]] = []

    def prepare(version: Bundle) -> None:
        seen.append((Path(version.dir), Bundle.load(first.dir, "deployment").local_version))

    second = _pull(home, b"x" * 64, prepare=prepare)
    [(where, running)] = seen
    assert where == Path(second.dir) / "versions" / str(second.local_version), (
        "Core ML makes the Neural Engine's program for the path it loads from: the version's own, for good"
    )
    assert running == first.local_version, "prepared while the bundle still runs the version before"


def test_keep_removes_the_oldest_but_never_the_one_it_runs(home: LocalHome) -> None:
    v1 = _pull(home, b"1" * 64).local_version
    v2 = _pull(home, b"2" * 64).local_version
    assert _ids(home) == [v1, v2]
    v3 = _pull(home, b"3" * 64).local_version
    assert _ids(home) == [v2, v3], "two by default: the one it runs and the one before it"
    folder = home.kind_dir("deployment") / "street" / "versions"
    assert sorted(p.name for p in folder.iterdir()) == sorted([v2, v3])
    v4 = _pull(home, b"4" * 64, keep=3).local_version
    v5 = _pull(home, b"5" * 64).local_version
    assert _ids(home) == [v3, v4, v5], "--keep is the bundle's from then on"
    v6 = _pull(home, b"6" * 64, keep=1).local_version
    assert _ids(home) == [v6]
    assert all(v is not None for v in (v1, v2, v3, v4, v5, v6))


def test_a_version_a_live_run_may_hold_is_never_removed(home: LocalHome) -> None:
    v1 = _pull(home, b"1" * 64).local_version
    bundle = home.bundle("deployment", "street")
    versions = Versions(bundle.dir, "deployment")
    lease = versions.take_lease(what="a run")
    v2 = _pull(home, b"2" * 64, keep=1).local_version
    v3 = _pull(home, b"3" * 64, keep=1).local_version
    assert _ids(home) == [v1, v2, v3], (
        "a run opened on v1, and may open again on any version current since (a session's next run): all kept"
    )
    Versions.release(lease)
    v4 = _pull(home, b"4" * 64, keep=1).local_version
    assert _ids(home) == [v4]
    # a lease whose process is gone holds nothing (a run killed outright)
    dead = versions.leases_dir / "999999999-dead.json"
    dead.write_text(json.dumps({"pid": 999_999_999, "generation": 0, "holds": [str(v4)]}))
    v5 = _pull(home, b"5" * 64, keep=1).local_version
    assert _ids(home) == [v5] and not dead.exists()


def test_a_run_nobody_accounts_for_defers_every_removal(home: LocalHome) -> None:
    """A run started by an older pictograph (no lease) writing its log now: no version is removed until it ends."""
    v1 = _pull(home, b"1" * 64).local_version
    run = home.logs_dir("deployment", "street") / "20261204-100000-abcd"
    run.mkdir(parents=True)
    (run / "batches.jsonl").write_text("")
    v2 = _pull(home, b"2" * 64, keep=1).local_version
    assert _ids(home) == [v1, v2]
    os.utime(run / "batches.jsonl", (1, 1))
    os.utime(run, (1, 1))
    v3 = _pull(home, b"3" * 64, keep=1).local_version
    assert _ids(home) == [v3]


# ------------------------------------------------------------------------------------------------------- rollback


def test_a_rollback_switches_back_at_once_and_again_undoes_it(home: LocalHome) -> None:
    v1 = str(_pull(home, b"1" * 64, spec="one").local_version)
    v2 = str(_pull(home, b"2" * 64, spec="two").local_version)
    done = rollback(home, "deployment", "street")
    assert (done.version, done.previous) == (v1, v2)
    assert home.bundle("deployment", "street").spec() == {"version": 1, "name": "one"}
    assert _ids(home) == [v1, v2], "nothing removed"
    again = rollback(home, "deployment", "street")
    assert (again.version, again.previous) == (v2, v1), "the version it ran before"
    assert home.bundle("deployment", "street").spec() == {"version": 1, "name": "two"}
    named = rollback(home, "deployment", "street", version=v1)
    assert named.version == v1
    with pytest.raises(LocalConflictError, match="already") as current:
        rollback(home, "deployment", "street", version=v1)
    assert current.value.code == "already_current"
    with pytest.raises(LocalNotFoundError, match="keeps no version"):
        rollback(home, "deployment", "street", version="20200101T000000Z")


def test_a_bundle_with_one_version_has_nothing_to_roll_back_to(home: LocalHome) -> None:
    _pull(home)
    with pytest.raises(LocalConflictError, match="keeps no other version") as caught:
        rollback(home, "deployment", "street")
    assert caught.value.code == "no_previous_version"


def test_the_bundle_manifest_is_swapped_whole(home: LocalHome) -> None:
    """The switch renames a whole manifest over the old one: an engine reads one version's or the other's."""
    _pull(home, b"1" * 64)
    _pull(home, b"2" * 64)
    root = home.kind_dir("deployment") / "street"
    before = (root / "bundle.json").stat().st_ino
    rollback(home, "deployment", "street")
    assert (root / "bundle.json").stat().st_ino != before, (
        "a new file renamed over it, never one written in place"
    )
    assert not list(root.glob(".bundle.json.*.tmp"))


# ------------------------------------------------------------------------------------------------------- before versions


def test_a_bundle_from_before_versions_runs_as_it_is_and_its_next_pull_adds_one_beside_it(
    home: LocalHome,
) -> None:
    flat = make_bundle(home, settings={"confidence": 0.6})
    legacy = home.bundle("deployment", "street")
    assert legacy.local_version is None and legacy.visualization() is not None
    files = _files(flat / "models")
    spec = (flat / "spec.json").read_bytes()
    pulled = _pull(home, b"9" * 64, spec="new")
    assert pulled.local_version and (flat / "versions" / pulled.local_version).is_dir()
    assert (flat / "spec.json").read_bytes() == spec and _files(flat / "models") == files, (
        "a run of it may be going: its files are never moved"
    )
    assert pulled.settings()["confidence"] == 0.6, "its settings are the bundle's"
    state = Versions(flat, "deployment").state()
    legacy_id = state["versions"][0]["id"]
    assert state["versions"][0]["folder"] == "."
    back = rollback(home, "deployment", "street")
    assert back.version == legacy_id
    again = home.bundle("deployment", "street")
    assert again.spec() == json.loads(spec) and again.models[0]["coreml"] == (
        "models/street-detector/model.mlpackage"
    ), "rolled back to it, its manifest names its own files where they always were"
    rollback(home, "deployment", "street")
    _pull(home, b"8" * 64, keep=1)
    assert not (flat / "spec.json").exists() and not (flat / "models").exists(), (
        "removed at last: the files its manifest named"
    )
    assert (flat / "settings.json").is_file(), "never the bundle's own settings"


# ------------------------------------------------------------------------------------------------------- its service


class _Launchd(FakeSystem):
    """launchd as FakeSystem plays it, the Nth start of a job ending at once (an engine that cannot run its bundle)."""

    def __init__(self, *, failing_starts: Sequence[int] = ()) -> None:
        super().__init__()
        self.failing = set(failing_starts)
        self.starts = 0
        self.ended: set[str] = set()

    def __call__(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        argv = list(argv)
        if argv[:2] == ["launchctl", "bootstrap"]:
            self.starts += 1
            label = Path(argv[3]).stem
            (self.ended.add if self.starts in self.failing else self.ended.discard)(label)
        if argv[:2] == ["launchctl", "print"]:
            label = argv[2].split("/", 2)[2]
            if label in self.loaded and label in self.ended:
                self.calls.append(argv)
                return subprocess.CompletedProcess(argv, 0, ENDED_PRINT, "")
        return super().__call__(argv)


@pytest.fixture
def service_home(
    home: LocalHome, fake_engine: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> LocalHome:
    monkeypatch.setattr(_service, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    monkeypatch.setattr(_service, "SETTLE_S", 0.3)
    return home


def test_a_switch_starts_its_service_again_on_the_new_version(
    service_home: LocalHome, fake_engine: Path
) -> None:
    home = service_home
    system = _Launchd()
    services = Services(home, manager_name="launchd", runner=system)
    _pull(home, b"1" * 64)
    start_service(
        home,
        home.bundle("deployment", "street"),
        fake_engine,
        source="camera",
        services=services,
        confidence=0.4,
    )
    started = system.starts
    second = _pull(home, b"2" * 64, services=services)
    assert system.starts == started + 1, (
        "started again: it reads the manifest of the version it runs now"
    )
    record = services.record("deployment", "street")
    assert record is not None and record["flags"] == {"confidence": 0.4}, (
        "with the flags it was started with"
    )
    done = rollback(home, "deployment", "street", services=services)
    assert done.service is not None and system.starts == started + 2
    assert done.previous == second.local_version


def test_a_service_that_will_not_start_on_the_new_version_runs_the_one_before_again(
    service_home: LocalHome, fake_engine: Path
) -> None:
    home = service_home
    system = _Launchd(failing_starts=[2])
    services = Services(home, manager_name="launchd", runner=system)
    first = _pull(home, b"1" * 64)
    start_service(
        home, home.bundle("deployment", "street"), fake_engine, source="camera", services=services
    )
    with pytest.raises(EngineError, match="did not start on version") as caught:
        _pull(home, b"2" * 64, services=services)
    words = caught.value.message
    assert f"Its service runs version {first.local_version} again." in words
    assert "rollback street --version" in words
    assert home.bundle("deployment", "street").local_version == first.local_version, (
        "the switch undone"
    )
    assert services.record("deployment", "street") is not None, "its service is back"
    assert len(_ids(home)) == 2, "the new version is kept, to try again"
