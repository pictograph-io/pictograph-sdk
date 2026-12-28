"""A bundle's ``outputs`` and ``health`` (pictograph.local._outputs), secrets (``_secrets``), and what they ask of a run:
checked as the engines check them, offline only on this device's own network and never the platform, written whole,
handed to the Linux + CUDA container (its outputs' folder, a broker's config, the host gateway, the device's mode and
name), a service's ``--watchdog``, and a pull that keeps every one of them.
"""

from __future__ import annotations

import importlib
import json
import plistlib
import socket
import stat
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from typer.testing import CliRunner

from pictograph.cli._app import app
from pictograph.cli._errors import ExitCode
from pictograph.local import LocalConflictError, LocalHome, LocalInputError, _engine, _service
from pictograph.local._bundle import MIN_LOG_BUDGET, SETTINGS_KEYS, settings_problem
from pictograph.local._outputs import (
    check_health,
    check_outputs,
    destination_problem,
)
from pictograph.local._secrets import names, set_secret, unset_secret, values
from tests.unit.local.helpers import make_bundle
from tests.unit.local.outputs_cases import HEALTH, HOOK, OFFLINE, OUTPUTS

RESOLVES = {host: addresses for host, addresses, _takes in OFFLINE if addresses}


def _resolve(host: str) -> list[str]:
    return list(RESOLVES.get(host, []))


# ------------------------------------------------------------------------------------------------------- the rules


@pytest.mark.parametrize(("name", "outputs", "takes"), OUTPUTS, ids=[c[0] for c in OUTPUTS])
def test_outputs_are_taken_and_refused_as_the_engines_take_and_refuse_them(
    name: str, outputs: Any, takes: bool
) -> None:
    if takes:
        check_outputs(outputs, accelerator="cuda")
    else:
        with pytest.raises(LocalInputError):
            check_outputs(outputs, accelerator="cuda")


@pytest.mark.parametrize(("name", "health", "takes"), HEALTH, ids=[c[0] for c in HEALTH])
def test_health_is_taken_and_refused_as_the_engines_take_and_refuse_it(
    name: str, health: Any, takes: bool
) -> None:
    if takes:
        check_health(health)
    else:
        with pytest.raises(LocalInputError):
            check_health(health)


@pytest.mark.parametrize(("host", "addresses", "takes"), OFFLINE, ids=[c[0] for c in OFFLINE])
def test_offline_a_destination_is_on_this_devices_own_network(
    host: str, addresses: list[str], takes: bool
) -> None:
    problem = destination_problem(host, offline=True, resolve=_resolve)
    assert (problem is None) is takes, problem
    assert destination_problem(host, offline=False, resolve=_resolve) is None, "connected: any"


def test_what_is_kept_is_what_the_engines_read() -> None:
    assert check_outputs([], accelerator="cuda") is None, "an empty list is none"
    assert check_health({}) is None and check_health({"no_frames_exit_s": None}) is None
    assert check_health({"no_frames_exit_s": 0}) == {"no_frames_exit_s": 0}, (
        "off, kept as 0: a service's start passes no --watchdog over it"
    )
    assert check_health({"heartbeat": {"url": HOOK, "interval_s": 30.0}}) == {
        "heartbeat": {"url": HOOK, "interval_s": 30}
    }
    [sink] = check_outputs(
        [{"type": "webhook", "url": HOOK, "secret_env": None, "max_queue": 2048.0}],
        accelerator="cuda",
    ) or [{}]
    assert sink == {"type": "webhook", "url": HOOK, "max_queue": 2048}


def test_health_takes_node_exporters_textfile_folder_absolute_as_the_engines_take_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`health.metrics_dir`: the folder each engine writes its bundle's Prometheus file in (LOCKSTEP the engines'
    metrics); `~` is this user's home, and what is kept is absolute, as the engines read it."""
    monkeypatch.setenv("HOME", str(tmp_path))
    assert check_health({"metrics_dir": "/var/lib/node_exporter/textfile"}) == {
        "metrics_dir": "/var/lib/node_exporter/textfile"
    }
    assert check_health({"metrics_dir": "~/textfile"}) == {
        "metrics_dir": str(tmp_path / "textfile")
    }
    assert check_health({"metrics_dir": None}) is None
    for bad in ("relative/folder", "", 3, ["/a"], "/a\x00b"):
        with pytest.raises(LocalInputError, match=r"health\.metrics_dir is an absolute folder"):
            check_health({"metrics_dir": bad})
    with pytest.raises(LocalInputError, match="no_frames_exit_s, heartbeat and metrics_dir"):
        check_health({"metrics": "/x"})


def test_the_macos_engine_sends_no_kafka_redis_or_amqp_and_says_so_by_platform() -> None:
    for kind, sink in (
        ("kafka", {"type": "kafka", "brokers": "k:9092", "topic": "t"}),
        ("redis", {"type": "redis", "host": "10.0.0.3", "port": 6379, "topic": "t"}),
        ("amqp", {"type": "amqp", "host": "10.0.0.3", "port": 5672, "topic": "t"}),
    ):
        with pytest.raises(LocalInputError) as caught:
            check_outputs([sink], accelerator="silicon")
        words = caught.value.message
        assert f"{kind} outputs run on Linux + CUDA" in words
        assert "macOS + Apple silicon" in words and "webhook, mqtt, tcp, udp and file" in words
        check_outputs([sink], accelerator="cuda")
    with pytest.raises(LocalInputError, match="never an output"):
        check_outputs([{"type": "websocket", "port": 1}], accelerator="silicon")


def test_the_file_takes_outputs_health_and_captures_after_the_five_lockstep_the_engines() -> None:
    assert SETTINGS_KEYS == (
        "confidence",
        "max_rate",
        "source",
        "camera_format",
        "log_budget_bytes",
        "outputs",
        "health",
        "captures",
    )


# ------------------------------------------------------------------------------------------------------- LOCKSTEP


def _cuda_settings() -> ModuleType | None:
    """The Linux + CUDA engine's own settings parser, read from the tree as the module of its package that it is (it, and
    the log store it reads a budget by, need nothing but the standard library); None before it reads outputs and
    health."""
    package = "pictograph_local_cuda"
    folder = Path(__file__).resolve().parents[4] / "pictograph-local/cuda"
    if not (folder / package / "settings.py").is_file():
        return None
    sys.path.insert(0, str(folder))
    try:
        module = importlib.import_module(f"{package}.settings")
    finally:
        sys.path.remove(str(folder))
        for name in [n for n in sys.modules if n.partition(".")[0] == package]:
            del sys.modules[name]
    return module if hasattr(module, "_outputs") and hasattr(module, "check_own_network") else None


def test_one_table_reads_the_same_through_the_sdk_and_the_linux_cuda_engine() -> None:
    """LOCKSTEP: every case of ``outputs_cases``, and a log's budget, is taken by the SDK exactly when the Linux + CUDA
    engine takes it."""
    engine = _cuda_settings()
    if engine is None:
        pytest.skip(
            "the Linux + CUDA engine's settings.py does not read outputs and health in this tree yet"
        )
    differ: list[str] = []
    for name, outputs, _expected in OUTPUTS:
        sdk = _accepts(lambda o=outputs: check_outputs(o, accelerator="cuda"))
        theirs = _accepts(lambda o=outputs: engine._outputs(o))
        if sdk != theirs:
            differ.append(f"outputs {name}: sdk {sdk}, engine {theirs}")
    for name, health, _expected in HEALTH:
        sdk = _accepts(lambda h=health: check_health(h))
        theirs = _accepts(lambda h=health: engine._health(h))
        if sdk != theirs:
            differ.append(f"health {name}: sdk {sdk}, engine {theirs}")
    for budget in (0, MIN_LOG_BUDGET - 1, MIN_LOG_BUDGET, MIN_LOG_BUDGET + 0.5, 10 << 30, None):
        saved = {"log_budget_bytes": budget}
        sdk = settings_problem(saved, accelerator="cuda") is None
        theirs = _accepts(lambda kept=saved: engine.parse(json.dumps(kept).encode()))
        if sdk != theirs:
            differ.append(f"log budget {budget}: sdk {sdk}, engine {theirs}")

    def getaddrinfo(name: str, *_: Any) -> list[tuple[Any, ...]]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, 0)) for a in _resolve(name)]

    for host, _addresses, _expected in OFFLINE:
        sdk = destination_problem(host, offline=True, resolve=_resolve) is None
        theirs = _accepts(lambda h=host: engine.check_own_network("x", h, getaddrinfo))
        if sdk != theirs:
            differ.append(f"offline {host}: sdk {sdk}, engine {theirs}")
    assert differ == []


def _accepts(read: Any) -> bool:
    try:
        read()
    except (LocalInputError, ValueError):
        return False
    return True


# ------------------------------------------------------------------------------------------------------- update


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> CliRunner:
    fake = tmp_path / "user"
    fake.mkdir()
    monkeypatch.setenv("HOME", str(fake))
    monkeypatch.delenv("PICTOGRAPH_LOCAL_MODE", raising=False)
    monkeypatch.setenv("COLUMNS", "200")
    return CliRunner()


def test_update_writes_outputs_and_health_whole_from_json_or_a_file(
    runner: CliRunner, home: LocalHome, tmp_path: Path
) -> None:
    folder = make_bundle(home, settings={"confidence": 0.5})
    sinks = [
        {"type": "webhook", "url": HOOK, "secret_env": "HOOK_SECRET"},
        {"type": "file", "path": "events.jsonl"},
    ]
    before = (folder / "settings.json").stat().st_ino
    done = runner.invoke(
        app, ["local", "deployments", "update", "street", "--outputs", json.dumps(sinks), "--json"]
    )
    assert done.exit_code == 0, done.output
    saved = json.loads((folder / "settings.json").read_text())
    assert saved["outputs"] == sinks and saved["confidence"] == 0.5, "only what was named changes"
    assert (folder / "settings.json").stat().st_ino != before, (
        "written whole: a new file renamed over it"
    )
    assert (folder / "outputs").is_dir() and stat.S_IMODE(
        (folder / "outputs").stat().st_mode
    ) == 0o700
    health = tmp_path / "health.json"
    health.write_text(
        json.dumps({"no_frames_exit_s": 120, "heartbeat": {"url": HOOK, "interval_s": 30}})
    )
    assert (
        runner.invoke(
            app, ["local", "deployments", "update", "street", "--health", f"@{health}"]
        ).exit_code
        == 0
    )
    assert json.loads((folder / "settings.json").read_text())["health"]["no_frames_exit_s"] == 120
    refused = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "update",
            "street",
            "--outputs",
            '[{"type": "kafka", "brokers": "k:9092", "topic": "t"}]',
        ],
    )
    assert refused.exit_code == int(ExitCode.INVALID) and "Linux + CUDA" in refused.output
    assert json.loads((folder / "settings.json").read_text())["outputs"] == sinks, (
        "a refusal changes nothing"
    )
    reset = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "update",
            "street",
            "--reset",
            "outputs",
            "--reset",
            "health",
            "--json",
        ],
    )
    assert reset.exit_code == 0 and json.loads(reset.stdout)["settings"]["outputs"] is None
    bad = runner.invoke(app, ["local", "deployments", "update", "street", "--outputs", "[not json"])
    assert bad.exit_code == int(ExitCode.INVALID)


def test_offline_an_update_sends_only_to_this_devices_network(
    runner: CliRunner, home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = make_bundle(home)
    home.set_mode("offline")
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *_a, **_k: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, 0)) for a in _resolve(host)
        ],
    )
    public = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "update",
            "street",
            "--outputs",
            f'[{{"type": "webhook", "url": "{HOOK}"}}]',
        ],
    )
    assert public.exit_code == int(ExitCode.INVALID), public.output
    assert "offline" in public.output and "pictograph local mode connected" in public.output
    lan = runner.invoke(
        app,
        [
            "local",
            "deployments",
            "update",
            "street",
            "--outputs",
            '[{"type": "mqtt", "host": "plant-broker", "port": 1883, "topic": "line-1"}]',
            "--health",
            '{"heartbeat": {"url": "http://192.168.1.20/beat"}}',
        ],
    )
    assert lan.exit_code == 0, lan.output
    assert (
        json.loads((folder / "settings.json").read_text())["outputs"][0]["host"] == "plant-broker"
    )


def test_the_switch_to_offline_waits_for_every_destination_to_be_on_this_devices_network(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PICTOGRAPH_LOCAL_MODE", raising=False)
    bundle = home.bundle("deployment", make_bundle(home).name)
    bundle.update_settings({"outputs": [{"type": "webhook", "url": "https://93.184.216.34/in"}]})
    with pytest.raises(LocalConflictError, match="reach beyond it") as caught:
        home.set_mode("offline")
    assert caught.value.code == "offline_destinations" and home.mode() == "connected"
    bundle.update_settings({"outputs": [{"type": "udp", "host": "10.0.0.2", "port": 9000}]})
    assert home.set_mode("offline") == "offline"


def test_a_mode_switch_starts_every_service_again_to_learn_it(
    runner: CliRunner, home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[str] = []
    monkeypatch.setattr(
        _service,
        "restart_services",
        lambda h, **_kw: (
            started.append(h.mode())
            or [{"kind": "deployment", "name": "street", "state": "restarted", "error": None}]
        ),
    )
    went = runner.invoke(app, ["local", "mode", "offline"])
    assert went.exit_code == 0 and started == ["offline"]
    assert "street's service was started again offline" in went.stderr
    same = runner.invoke(app, ["local", "mode", "offline"])
    assert same.exit_code == 0 and started == ["offline"], "no switch, no restart"


# ------------------------------------------------------------------------------------------------------- secrets


def test_a_secret_is_set_from_stdin_never_said_and_kept_for_this_user_alone(
    runner: CliRunner, home: LocalHome
) -> None:
    folder = make_bundle(home)
    done = runner.invoke(
        app,
        ["local", "deployments", "secret", "set", "street", "HOOK_SECRET"],
        input="s3cr3t-value\n",
    )
    assert done.exit_code == 0, done.output
    assert "s3cr3t-value" not in done.output
    secrets_file = folder / "secrets.env"
    assert secrets_file.read_text() == "HOOK_SECRET=s3cr3t-value\n"
    assert stat.S_IMODE(secrets_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    listed = runner.invoke(app, ["local", "deployments", "secret", "list", "street", "--json"])
    assert json.loads(listed.stdout)["secrets"] == ["HOOK_SECRET"] and "s3cr3t" not in listed.stdout
    again = runner.invoke(
        app, ["local", "deployments", "secret", "set", "street", "HOOK_SECRET"], input="changed\n"
    )
    assert again.exit_code == 0 and secrets_file.read_text() == "HOOK_SECRET=changed\n"
    two_lines = runner.invoke(
        app, ["local", "deployments", "secret", "set", "street", "OTHER"], input="a\nb\n"
    )
    assert two_lines.exit_code == int(ExitCode.INVALID)
    bad_name = runner.invoke(
        app, ["local", "deployments", "secret", "set", "street", "lower"], input="x"
    )
    assert bad_name.exit_code == int(ExitCode.INVALID)
    gone = runner.invoke(app, ["local", "deployments", "secret", "unset", "street", "HOOK_SECRET"])
    assert gone.exit_code == 0 and secrets_file.read_text() == ""
    missing = runner.invoke(
        app, ["local", "deployments", "secret", "unset", "street", "HOOK_SECRET"]
    )
    assert missing.exit_code == int(ExitCode.NOT_FOUND)


def test_the_secrets_file_keeps_an_editors_own_lines(home: LocalHome) -> None:
    folder = make_bundle(home)
    (folder / "secrets.env").write_text("# the plant's webhook\nA=1\nnot a pair\nB=two=parts\n")
    bundle = home.bundle("deployment", "street")
    assert names(bundle) == ["A", "B"] and values(bundle) == {"A": "1", "B": "two=parts"}
    set_secret(bundle, "A", "one")
    unset_secret(bundle, "B")
    assert (folder / "secrets.env").read_text() == "# the plant's webhook\nA=one\nnot a pair\n"


# ------------------------------------------------------------------------------------------------------- the engines


def test_the_linux_cuda_container_reaches_what_the_bundles_settings_ask_for(
    home: LocalHome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev = tmp_path / "dev"
    dev.mkdir()
    monkeypatch.setattr(_engine, "DEV", dev)
    monkeypatch.setattr(_engine, "TEGRA_RELEASE", tmp_path / "missing")
    monkeypatch.setattr(_engine, "container_hostname", lambda: "edge-box")
    device_id = tmp_path / "machine-id"
    device_id.write_text("abc\n")
    monkeypatch.setattr(_engine, "OS_ID_FILE", device_id)
    folder = make_bundle(home, name="street-cuda", accelerator="cuda")
    config = tmp_path / "etc" / "kafka.conf"
    config.parent.mkdir()
    config.write_text("security.protocol=SSL\n")
    bundle = home.bundle("deployment", "street-cuda")
    bundle.update_settings(
        {
            "outputs": [
                {"type": "kafka", "brokers": "k1:9092", "topic": "t", "config": str(config)},
                {
                    "type": "mqtt",
                    "host": "127.0.0.1",
                    "port": 1883,
                    "topic": "line",
                    "config": "mqtt.conf",
                },
                {"type": "file", "path": "events.jsonl"},
            ]
        }
    )
    words, _env = _engine.cuda_words(
        _engine.run_args(folder, source="rtsp://cam.local/live", headless=True),
        bundle_dir=folder,
        offline=True,
        container="pictograph-local-x",
    )
    mounts = [words[i + 1] for i, w in enumerate(words) if w == "--mount"]
    assert f"type=bind,src={folder},dst={folder},readonly" in mounts, (
        "the bundle (its secrets.env) read-only"
    )
    assert f"type=bind,src={folder / 'outputs'},dst={folder / 'outputs'}" in mounts, (
        "its outputs written"
    )
    assert f"type=bind,src={config.resolve()},dst={config.resolve()},readonly" in mounts, (
        "an absolute config"
    )
    assert f"type=bind,src={device_id},dst={device_id},readonly" in mounts
    assert words[words.index("--hostname") + 1] == "edge-box"
    assert "PICTOGRAPH_LOCAL_MODE=offline" in words
    assert words[words.index("--add-host") + 1] == "host.docker.internal:host-gateway", (
        "an output on this device's loopback through the host gateway, though the source is a stream elsewhere"
    )


def test_a_service_is_started_with_a_watchdog_unless_its_settings_name_their_own(
    home: LocalHome, fake_engine: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.local.test_service import FakeSystem

    monkeypatch.setattr(_service, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    monkeypatch.setattr(_service, "SETTLE_S", 0.3)
    make_bundle(home)
    services = _service.Services(home, manager_name="launchd", runner=FakeSystem())
    bundle = home.bundle("deployment", "street")
    got = _service.start_service(home, bundle, fake_engine, source="camera", services=services)
    argv: Sequence[str] = got["argv"]
    assert argv[argv.index("--watchdog") + 1] == "300"
    plist = plistlib.loads(Path(got["unit"]).read_bytes())
    assert plist["EnvironmentVariables"]["PICTOGRAPH_LOCAL_MODE"] == "connected", (
        "the macOS engine run as a service learns the device's mode from its unit"
    )
    for named in (0, 120):
        bundle.update_settings({"health": {"no_frames_exit_s": named}})
        again = _service.start_service(
            home, bundle, fake_engine, source="camera", services=services
        )
        assert "--watchdog" not in again["argv"], f"its own {named} is the engine's to read"


def test_a_pull_keeps_secrets_outputs_and_a_persons_own_files(home: LocalHome) -> None:
    from tests.unit.local.test_versions import _pull

    first = _pull(home, b"1" * 64)
    set_secret(first, "HOOK_SECRET", "kept")
    (Path(first.dir) / "outputs").mkdir()
    (Path(first.dir) / "outputs" / "events.jsonl").write_text('{"frame": 1}\n')
    (Path(first.dir) / "mqtt.conf").write_text("tls=on\n")
    first.update_settings({"outputs": [{"type": "file", "path": "events.jsonl"}]})
    second = _pull(home, b"2" * 64)
    assert values(second) == {"HOOK_SECRET": "kept"}
    assert (Path(second.dir) / "outputs" / "events.jsonl").read_text() == '{"frame": 1}\n'
    assert (Path(second.dir) / "mqtt.conf").read_text() == "tls=on\n"
    assert second.settings()["outputs"] == [{"type": "file", "path": "events.jsonl"}]
