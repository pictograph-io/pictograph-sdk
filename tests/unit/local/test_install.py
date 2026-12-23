"""Pictograph local comes with the SDK, and every surface a person meets says what this device can run - never an engine
quietly missing, a developer's variable as the fix, or a camera said to be absent (Noah's MacBook, 2026-12-01: "The
engine wasn't installed with the pictograph pip package ... the help link it gave me directed to the docs but didn't give
me info on installing the engine, which should've been installed anyway with the package")."""

from __future__ import annotations

import re
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
from packaging.markers import Marker
from pytest_httpx import HTTPXMock
from typer.testing import CliRunner

from pictograph.cli._app import app
from pictograph.cli._errors import ExitCode
from pictograph.exceptions import ConfigurationError
from pictograph.local import LocalHome, _doctor as doctor, _engine
from pictograph.local._errors import INSTALL_DOCS, EngineNotFoundError, EngineUnsupportedError
from pictograph.local._prepare import prepare_bundle
from tests.unit.local.helpers import MAC, make_bundle
from tests.unit.local.test_local_cli import BASE
from tests.unit.local.test_pull import ARTIFACT_URL, PROGRAM, _answer


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> CliRunner:
    """The CLI as the local CLI's tests run it: a home of its own, the platform at a test address, no retries."""
    fake_home = tmp_path / "user"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr("pictograph.cli._config.CONFIG_DIR", fake_home / ".pictograph")
    monkeypatch.setattr(
        "pictograph.cli._config.CONFIG_PATH", fake_home / ".pictograph" / "config.toml"
    )
    monkeypatch.setenv("PICTOGRAPH_API_KEY", "pk_live_test")
    monkeypatch.setenv("PICTOGRAPH_BASE_URL", BASE)
    monkeypatch.setenv("PICTOGRAPH_MAX_RETRIES", "0")
    monkeypatch.setenv("COLUMNS", "200")
    return CliRunner()


def mac(**facts: Any) -> dict[str, Any]:
    """A Mac with Apple silicon on macOS 27 (Darwin 26), with ``facts`` changed."""
    return {**MAC, "darwin": 26, "rosetta": False, "jetson": None, **facts}


SEQUOIA = mac(macos="15.6.1", darwin=24, chip="Apple M1 Pro")
ROSETTA = mac(arch="x86_64", apple_silicon=False, rosetta=True, chip="Apple M1")
INTEL = mac(
    arch="x86_64", apple_silicon=False, chip="Intel(R) Core(TM) i7-8559U", macos="15.6", darwin=24
)
LINUX = {
    "system": "Linux",
    "macos": None,
    "darwin": None,
    "arch": "x86_64",
    "chip": None,
    "apple_silicon": False,
    "rosetta": False,
    "jetson": None,
}


@pytest.fixture
def no_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """No engine installed: none named, none the SDK brought."""
    monkeypatch.delenv("PICTOGRAPH_LOCAL_ENGINE", raising=False)
    monkeypatch.setattr(_engine, "companion_engine", lambda: None)


def on(monkeypatch: pytest.MonkeyPatch, facts: dict[str, Any]) -> None:
    monkeypatch.setattr(doctor, "device", lambda: dict(facts))


def by_check(home: LocalHome) -> dict[str, dict[str, Any]]:
    return {c["check"]: c for c in doctor.checks(home.root, api_key=lambda: True)}


# ---------------------------------------------------------------------------------------------- what pip installs


def engine_line() -> str:
    lines = [
        r for r in metadata.requires("pictograph") or [] if r.startswith("pictograph-local-engine")
    ]
    assert len(lines) == 1, metadata.requires("pictograph")
    return lines[0]


def test_the_engine_comes_with_the_sdk_on_a_mac_with_apple_silicon_alone() -> None:
    spec, _, marker = engine_line().partition(";")
    assert re.fullmatch(r"pictograph-local-engine==\d+\.\d+\.\d+", spec.strip()), "pinned exactly"
    assert "extra" not in marker, (
        "a dependency of the package itself, never an extra a person must know to ask for"
    )
    where = Marker(marker)
    base = {"sys_platform": "darwin", "platform_machine": "arm64", "extra": ""}
    assert where.evaluate(base)
    assert not where.evaluate({**base, "platform_machine": "x86_64"}), (
        "an Intel Mac or Python: nothing to install"
    )
    assert not where.evaluate({**base, "sys_platform": "linux", "platform_machine": "x86_64"})
    assert not where.evaluate({**base, "sys_platform": "linux", "platform_machine": "aarch64"})
    assert "local" not in (metadata.metadata("pictograph").get_all("Provides-Extra") or []), (
        "the old extra is gone"
    )


def test_the_fix_names_the_sdks_own_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _engine.engine_requirement() == engine_line().partition(";")[0].strip()

    def gone(_name: str) -> list[str]:
        raise metadata.PackageNotFoundError("pictograph")

    monkeypatch.setattr(metadata, "requires", gone)
    assert _engine.engine_requirement() == "pictograph-local-engine"


# ---------------------------------------------------------------------------------------------- who can run it


@pytest.mark.parametrize(
    ("facts", "reason", "fix"),
    [
        (mac(), None, None),
        (mac(darwin=25, macos="26.0"), None, None),
        (mac(darwin=None), None, None),  # a kernel that says nothing never blocks a run
        (
            SEQUOIA,
            "Pictograph local needs macOS 26 or later; this Mac runs macOS 15.6.1.",
            "Update macOS: System Settings > General > Software Update.",
        ),
        (
            mac(darwin=24, macos=None),
            "Pictograph local needs macOS 26 or later; this Mac runs an earlier macOS.",
            None,
        ),
        (ROSETTA, "arm64 Python", 'pip install "pictograph[cli]"'),
        (INTEL, "this Mac has an Intel processor", None),
        (LINUX, None, None),
    ],
)
def test_what_this_device_cannot_run_is_said(
    monkeypatch: pytest.MonkeyPatch, facts: dict[str, Any], reason: str | None, fix: str | None
) -> None:
    on(monkeypatch, facts)
    found = _engine.silicon_problem()
    if reason is None:
        assert found is None
        return
    assert found is not None and reason in found[0]
    if fix is not None:
        assert found[1] is not None and fix in found[1]


def test_a_mac_too_old_for_it_is_told_why_on_every_surface(
    monkeypatch: pytest.MonkeyPatch, home: LocalHome, no_engine: None
) -> None:
    on(monkeypatch, SEQUOIA)
    with pytest.raises(EngineUnsupportedError) as caught:
        _engine.find_engine()
    error = caught.value
    assert isinstance(error, EngineNotFoundError) and isinstance(error, ConfigurationError)
    assert error.docs_url == INSTALL_DOCS == "https://pictograph.io/docs/pictograph-local#install"
    shown = str(error)
    assert "needs macOS 26 or later; this Mac runs macOS 15.6.1" in shown
    assert "Fix: Update macOS: System Settings > General > Software Update." in shown
    assert f"Docs: {INSTALL_DOCS}" in shown
    found = by_check(home)
    assert found["system"] == {
        "check": "system",
        "status": "fail",
        "detail": "macOS 15.6.1 on Apple M1 Pro: Pictograph local needs macOS 26 or later; this Mac runs macOS "
        "15.6.1. Update macOS: System Settings > General > Software Update.",
    }
    assert found["engine"]["status"] == "info" and "cannot run it" in found["engine"]["detail"]
    silicon = doctor.accelerators(False)[0]
    assert silicon["available"] is False and "needs macOS 26" in silicon["detail"]
    assert silicon["fix"] == "Update macOS: System Settings > General > Software Update."
    prepared = prepare_bundle(home.bundle("deployment", make_bundle(home).name), offline=False)
    assert (
        prepared.state == "skipped"
        and prepared.error is not None
        and "needs macOS 26" in prepared.error
    )
    assert prepared.docs_url == INSTALL_DOCS


def test_a_developers_own_engine_is_never_second_guessed(
    monkeypatch: pytest.MonkeyPatch, fake_engine: Any
) -> None:
    on(monkeypatch, SEQUOIA)
    assert _engine.find_engine() == fake_engine  # PICTOGRAPH_LOCAL_ENGINE names it: it is run


def test_a_missing_engine_names_the_one_pip_install_that_brings_it(
    monkeypatch: pytest.MonkeyPatch, home: LocalHome, no_engine: None
) -> None:
    on(monkeypatch, mac())
    pin = _engine.engine_requirement()
    with pytest.raises(EngineNotFoundError, match="not installed") as caught:
        _engine.find_engine()
    assert not isinstance(caught.value, EngineUnsupportedError)
    assert (
        caught.value.fix
        == f"pip install '{pin}' (pictograph brings it on a Mac with Apple silicon)."
    )
    assert caught.value.docs_url == INSTALL_DOCS
    engine = by_check(home)["engine"]
    assert engine["status"] == "fail" and f"pip install '{pin}'" in engine["detail"]
    assert "PICTOGRAPH_LOCAL_ENGINE" not in engine["detail"]
    silicon = doctor.accelerators(False)[0]
    assert silicon == {
        "name": "silicon",
        "available": False,
        "detail": "Pictograph local's engine is not installed.",
        "fix": f"pip install '{pin}'",
    }
    prepared = prepare_bundle(home.bundle("deployment", make_bundle(home).name), offline=False)
    assert prepared.state == "skipped" and prepared.docs_url == INSTALL_DOCS
    assert (
        prepared.error
        == f"Pictograph local's engine is not installed. pip install '{pin}' (pictograph brings it on a Mac with Apple silicon)."
    )


def test_an_intel_python_on_apple_silicon_is_told_to_use_an_arm64_one(
    monkeypatch: pytest.MonkeyPatch, home: LocalHome, no_engine: None
) -> None:
    on(monkeypatch, ROSETTA)
    with pytest.raises(EngineUnsupportedError, match="arm64 Python"):
        _engine.find_engine()
    system = by_check(home)["system"]
    assert system["status"] == "fail" and "under Rosetta" in system["detail"]
    assert 'pip install "pictograph[cli]"' in system["detail"]


def test_linux_is_pointed_at_its_own_engine(
    monkeypatch: pytest.MonkeyPatch, no_engine: None
) -> None:
    on(monkeypatch, LINUX)
    with pytest.raises(EngineNotFoundError) as caught:
        _engine.find_engine()
    assert not isinstance(caught.value, EngineUnsupportedError)
    assert "runs on a Mac with Apple silicon" in caught.value.message
    assert "NVIDIA GPU" in (caught.value.fix or "")


def test_a_bundle_for_another_device_is_skipped_quietly(
    monkeypatch: pytest.MonkeyPatch, home: LocalHome, no_engine: None
) -> None:
    on(monkeypatch, mac())
    cuda = home.bundle("deployment", make_bundle(home, name="gpu", accelerator="cuda").name)
    prepared = prepare_bundle(cuda, offline=False)
    assert prepared.state == "skipped" and prepared.error is None, (
        "pulled for a Linux + CUDA device: nothing to say"
    )


# ---------------------------------------------------------------------------------------------- the CLI says it


def test_a_pull_on_a_mac_without_the_engine_says_it_was_not_prepared_and_why(
    runner: CliRunner,
    home: LocalHome,
    httpx_mock: HTTPXMock,
    no_engine: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on(monkeypatch, mac())
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/deployments/Swift%20Falcon/local",
        json=_answer(),
    )
    httpx_mock.add_response(method="GET", url=ARTIFACT_URL, content=PROGRAM)
    result = runner.invoke(app, ["local", "deployments", "pull", "Swift Falcon"])
    assert result.exit_code == 0, result.output  # the bundle is kept: its first run prepares it
    assert "Pulled Swift Falcon" in result.stdout
    said = " ".join(result.stderr.split())
    assert "Not prepared: Pictograph local's engine is not installed." in said
    assert f"pip install '{_engine.engine_requirement()}'" in said
    assert f"Docs: {INSTALL_DOCS}" in said


def test_cameras_on_a_mac_that_cannot_run_the_engine_says_why_never_an_empty_list(
    runner: CliRunner, no_engine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    on(monkeypatch, ROSETTA)  # it read Linux's camera list on a Mac: none found
    result = runner.invoke(app, ["local", "cameras"])
    assert result.exit_code == ExitCode.INVALID, result.output  # a device that cannot: exit 6
    said = " ".join(result.output.split())
    assert "arm64 Python" in said and f"Docs: {INSTALL_DOCS}" in said
    assert "Cameras (0)" not in said


@pytest.mark.skipif(sys.platform != "darwin", reason="reads this Mac's own kernel and sw_vers")
def test_this_macs_own_facts_are_read_from_the_system() -> None:
    from tests.unit.local.helpers import REAL_DEVICE

    facts = REAL_DEVICE()
    assert isinstance(facts["darwin"], int) and facts["darwin"] >= 20
    assert facts["macos"] and not facts["macos"].startswith(("10.16", "16.")), (
        "the real version, never the compat one"
    )
    assert facts["rosetta"] is (facts["arch"] == "x86_64" and doctor._arm64_hardware())
