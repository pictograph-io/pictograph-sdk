"""Pictograph local against the REAL engine (pictograph-local-engine), on a video file - never a camera (macOS would
put a permission dialog on the screen).

Runs only when ``PICTOGRAPH_LOCAL_ENGINE`` names the engine as the suite starts, and the iPhone bench's prepared Street
detector and its street video are on this device (``~/.cache/prt-ios-bench``)::

    PICTOGRAPH_LOCAL_ENGINE=/path/to/pictograph-local-engine pytest tests/unit/local/test_real_engine.py -v

It proves the whole loop: a headless run relays the engine's stats and ends with its summary; the hub starts a session
and a WebSocket client is sent its frames, looks and pictures; the run's log pages back in the app's Run log page and in
the cloud log's ONE record shape; ``local logs`` prints it; a bench prints a rate.
"""

from __future__ import annotations

import json
import os
import queue
import select
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from pictograph.cli._app import app
from pictograph.local import Hub, LocalHome, _doctor
from pictograph.local._records import query_of, read_page
from pictograph.local._runlog import run_log_page
from pictograph.models.live_log import LogRecord
from pictograph.models.workflow import RunLogPage, RunLogSummary
from tests.unit.local.helpers import REAL_DEVICE

ENGINE = os.environ.get("PICTOGRAPH_LOCAL_ENGINE", "").strip() or None
BENCH = Path("~/.cache/prt-ios-bench").expanduser()
#: The bench's Street detector (an RF-DETR Nano), by either name its sets have had: it became det-rfdetr-n on 2026-12-27, and
#: every test here skipped without a word until the release of the 28th.
MODEL = next(
    (m for m in (BENCH / "models" / n for n in ("det-street-n", "det-rfdetr-n")) if m.is_dir()),
    BENCH / "models" / "det-street-n",
)
VIDEO = BENCH / "media" / "street.mp4"

pytestmark = pytest.mark.skipif(
    ENGINE is None or not MODEL.is_dir() or not VIDEO.is_file(),
    reason="the real engine (PICTOGRAPH_LOCAL_ENGINE) and the bench's Street detector + street.mp4 are needed",
)


@pytest.fixture(scope="module")
def real_home(tmp_path_factory: pytest.TempPathFactory) -> LocalHome:
    root = tmp_path_factory.mktemp("real-local") / "home"
    out = root / "deployments" / "street"
    made = subprocess.run(
        [str(ENGINE), "bundle", "--from-bench", str(MODEL), "--out", str(out)],
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert made.returncode == 0, made.stderr.decode()
    return LocalHome(root)


@pytest.fixture
def real(real_home: LocalHome, monkeypatch: pytest.MonkeyPatch) -> LocalHome:
    """This device as it is (no Mac stood in for it), the real engine, the module's home."""
    monkeypatch.setattr(_doctor, "device", REAL_DEVICE)
    monkeypatch.setenv("PICTOGRAPH_LOCAL_ENGINE", str(ENGINE))
    monkeypatch.setenv("PICTOGRAPH_LOCAL_HOME", str(real_home.root))
    monkeypatch.setenv("COLUMNS", "200")
    return real_home


def _lines(text: str) -> list[dict[str, Any]]:
    return [json.loads(x) for x in text.splitlines() if x.startswith("{")]


def test_a_headless_run_relays_the_engines_stats(real: LocalHome) -> None:
    result = CliRunner().invoke(
        app,
        [
            "local",
            "deployments",
            "run",
            "street",
            "--source",
            str(VIDEO),
            "--headless",
            "--seconds",
            "3",
        ],
    )
    assert result.exit_code == 0, result.output
    lines = _lines(result.stdout)
    stats = [x for x in lines if x["type"] == "run_stats"]
    ended = [x for x in lines if x["type"] == "run" and x.get("state") == "ended"]
    assert stats and stats[-1]["results_per_second"] > 0 and stats[-1]["latency_ms"]["p50"] > 0
    assert ended and ended[0]["summary"]["frames"] > 10
    print("\nheadless:", json.dumps(stats[-1]), "\nended:", json.dumps(ended[0]["summary"])[:400])
    run = real.run("deployment", "street")
    assert run.ended and run.batches()


def test_the_hub_starts_a_session_a_page_gets_frames_and_the_log_pages_back(
    real: LocalHome,
) -> None:
    from websockets.sync.client import connect

    with Hub(real, port=0) as hub:
        session = hub.sessions.start("deployment", "street", source=str(VIDEO))
        described = session.describe()
        assert (
            described["session"]["engine"] == "pictograph-prt"
            and described["session"]["accelerator"] == "silicon"
        )
        sock = socket.create_connection(("127.0.0.1", int(session.port or 0)))
        kinds: dict[str, int] = {}
        pictures = 0
        with connect(
            described["ws"], sock=sock, origin=hub.origins()[0], max_size=None, open_timeout=10
        ) as ws:
            deadline = time.time() + 4
            while time.time() < deadline:
                message = ws.recv(timeout=10)
                if isinstance(message, bytes):
                    pictures += 1
                    assert (
                        len(message) > 16 and message[16:18] == b"\xff\xd8"
                    )  # its 16 bytes, then a JPEG
                else:
                    kind = json.loads(message).get("type")
                    kinds[kind] = kinds.get(kind, 0) + 1
            ws.send(json.dumps({"type": "stop"}))
        print("\nwebsocket:", kinds, "pictures:", pictures)
        assert (
            kinds.get("session") == 1 and kinds.get("frame", 0) > 20 and kinds.get("look", 0) > 20
        )
        assert pictures > 5
        deadline = time.time() + 60
        while time.time() < deadline and not (
            session.run and session.run.get("state") in ("ended", "idle")
        ):
            time.sleep(0.1)
        run = real.run("deployment", "street")
        assert run.ended
        folder = hub.folder("deployment", "street", run.id)
        page = run_log_page(folder, stream="frames", limit=5, order="desc", full=True)
        RunLogPage.model_validate(page)
        assert len(page["records"]) == 5 and page["records"][0]["pictograph"]["annotations"]
        records = read_page(
            folder,
            query_of(kinds=["frame", "stats"], limit=10),
            real.bundle("deployment", "street").context(),
        )
        parsed = [LogRecord.model_validate(r) for r in records["records"]]
        assert (
            parsed[0].source is not None
            and parsed[0].source.device == "local"
            and parsed[0].annotations
        )
        summary = hub.summary(folder)
        RunLogSummary.model_validate(summary)
        assert summary["streams"]["frames"]["count"] > 20 and summary["latency"]["frames"] > 20
        print("summary:", json.dumps(summary))
        # The idle session asked for a source again - as the page would - begins a new run.
        idle_run = session.run
        assert hub.sessions.start("deployment", "street", source=str(VIDEO)) is session
        deadline = time.time() + 60
        while time.time() < deadline:
            line = session.run or {}
            if (
                line.get("state") == "running"
                and line is not idle_run
                and line.get("run") != run.id
            ):
                break
            time.sleep(0.1)
        else:
            pytest.fail(f"the open session did not take its new source: {session.run}")
        assert hub.sessions.end("deployment", "street") is True


@pytest.mark.parametrize(
    "signal_number", [signal.SIGTERM, signal.SIGINT], ids=["SIGTERM", "SIGINT"]
)
def test_a_signal_ends_the_run_whole(real: LocalHome, tmp_path: Path, signal_number: int) -> None:
    """SIGTERM (the hub's second ask, after closing stdin) and SIGINT (a terminal's Ctrl-C) end a run as its own end
    does: its summary said, its log sealed, run.json written, exit 0. Both ABORTED the engine (2026-11-29): the handler
    inherited the session task's actor and Swift's isolation check stopped the process before the run could end."""
    logs = tmp_path / "logs"
    proc = subprocess.Popen(
        [
            str(ENGINE),
            "run",
            "--bundle",
            str(real.root / "deployments" / "street"),
            "--source",
            str(VIDEO),
            "--headless",
            "--log-dir",
            str(logs),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    said: list[str] = []
    deadline = time.monotonic() + 60
    while not any('"state":"running"' in line for line in said):
        assert time.monotonic() < deadline, "the run never started"
        ready, _, _ = select.select([proc.stdout], [], [], 1.0)
        if ready:
            line = proc.stdout.readline()
            assert line, "the engine ended before its run started"
            said.append(line)
    time.sleep(1.5)  # frames into the run, and its first stats
    proc.send_signal(signal_number)
    out, err = proc.communicate(timeout=30)
    said += out.splitlines()
    assert proc.returncode == 0, err[-1500:]
    ended = [json.loads(x) for x in said if x.startswith("{") and '"state":"ended"' in x]
    assert ended and ended[-1]["summary"]["frames"] > 0, "the run's summary is said"
    (folder,) = [p for p in logs.iterdir() if p.is_dir()]
    assert json.loads((folder / "run.json").read_text())["frames"] > 0, (
        "the run's record is written"
    )


def test_an_engine_without_its_resources_refuses_at_launch(real: LocalHome, tmp_path: Path) -> None:
    """The engine's resource bundles go with it (`Bundle.module` ends the process when one is missing, at the first
    label drawn: a copied engine died a minute into its run). Alone it says so - `version` names the bundle, `run`
    refuses at once with exit 1 - and beside its bundles it runs."""
    import shutil

    engine = Path(str(ENGINE))
    alone = tmp_path / "alone" / engine.name
    alone.parent.mkdir()
    shutil.copy2(engine, alone)
    said = json.loads(
        subprocess.run([str(alone), "version"], capture_output=True, text=True, timeout=60).stdout
    )
    assert said["missing"] == ["DesignSystem_DesignSystem.bundle"]
    refused = subprocess.run(
        [
            str(alone),
            "run",
            "--bundle",
            str(real.root / "deployments" / "street"),
            "--source",
            str(VIDEO),
            "--headless",
            "--seconds",
            "1",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (
        refused.returncode == 1 and "resources are not beside it" in refused.stdout + refused.stderr
    )
    shutil.copytree(
        engine.parent / "DesignSystem_DesignSystem.bundle",
        alone.parent / "DesignSystem_DesignSystem.bundle",
    )
    said = json.loads(
        subprocess.run([str(alone), "version"], capture_output=True, text=True, timeout=60).stdout
    )
    assert "missing" not in said


class _Lines:
    """An engine's JSON lines as they come, read on a thread of their own; `close` ends it with the engine."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self.proc = proc
        self.q: queue.Queue[dict[str, Any]] = queue.Queue()
        assert proc.stdout is not None
        out = proc.stdout
        self.thread = threading.Thread(
            target=lambda: [self.q.put(json.loads(x)) for x in out if x.startswith("{")],
            daemon=True,
        )
        self.thread.start()

    def until(self, ok: Any, timeout: float = 30) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        deadline, seen = time.monotonic() + timeout, []
        while time.monotonic() < deadline:
            try:
                m = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            seen.append(m)
            if ok(m):
                return m, seen
        raise AssertionError(
            f"not said in {timeout} s; said: {[x.get('type') for x in seen][-20:]}"
        )

    def close(self) -> None:
        self.proc.terminate()
        self.proc.wait(timeout=30)
        self.thread.join(timeout=10)
        assert self.proc.stdout is not None
        self.proc.stdout.close()


def _detections(lines: list[dict[str, Any]]) -> float:
    counts = [m["pictograph"]["annotation_count"] for m in lines if m.get("type") == "frame"]
    assert counts, "frames were said"
    return sum(counts) / len(counts)


def test_a_running_engine_applies_its_saved_settings_as_they_change(
    real: LocalHome, tmp_path: Path
) -> None:
    """The bundle's settings.json changed under a headless engine (`pictograph local deployments update`, the local
    UI's Configuration or an editor; Noah, 2026-11-29: "make the config passable / updatable via headless or in the
    local ui"): the confidence applied at once, the most results a second by starting the run again - each said as a
    `settings` line."""
    from pictograph.local._bundle import write_json

    bundle = real.root / "deployments" / "street"
    settings = bundle / "settings.json"
    settings.unlink(missing_ok=True)
    proc = subprocess.Popen(
        [
            str(ENGINE),
            "run",
            "--bundle",
            str(bundle),
            "--source",
            str(VIDEO),
            "--headless",
            "--frames",
            "--file-rate",
            "30",
            "--log-dir",
            str(tmp_path / "logs"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    lines = _Lines(proc)
    try:
        _, before = lines.until(lambda m: m.get("type") == "run_stats")
        write_json(settings, {"confidence": 0.95})
        said, _ = lines.until(lambda m: m.get("type") == "settings")
        assert said["applied"] == ["confidence"] and said["restarted"] is False, said
        assert said["settings"]["confidence"] == 0.95
        lines.until(
            lambda m: m.get("type") == "run_stats"
        )  # frames from before the change, gone by
        _, after = lines.until(lambda m: m.get("type") == "run_stats")
        assert _detections(after) < _detections(before), (
            "fewer detections, at once, in the same run"
        )
        write_json(settings, {"confidence": 0.95, "max_rate": 5})
        said, _ = lines.until(lambda m: m.get("type") == "settings")
        assert said["applied"] == ["max_rate"] and said["restarted"] is True, said
        lines.until(lambda m: m.get("type") == "run" and m.get("state") == "running")
        lines.until(lambda m: m.get("type") == "run_stats")
        stats, _ = lines.until(lambda m: m.get("type") == "run_stats")
        assert stats["results_per_second"] <= 6, stats
        write_json(settings, {"confidence": 7})
        said, _ = lines.until(lambda m: m.get("type") == "settings")
        assert "confidence is between 0 and 1" in said["error"], (
            "a value it cannot take is said, never applied"
        )
    finally:
        settings.unlink(missing_ok=True)
        lines.close()


def test_a_bundles_saved_source_runs_when_none_is_named(real: LocalHome, tmp_path: Path) -> None:
    from pictograph.local._bundle import write_json

    bundle = real.root / "deployments" / "street"
    settings = bundle / "settings.json"
    write_json(settings, {"source": str(VIDEO)})
    try:
        ran = subprocess.run(
            [
                str(ENGINE),
                "run",
                "--bundle",
                str(bundle),
                "--headless",
                "--seconds",
                "1",
                "--log-dir",
                str(tmp_path / "logs"),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert ran.returncode == 0, ran.stderr[-800:]
        running = [json.loads(x) for x in ran.stdout.splitlines() if '"state":"running"' in x]
        assert running and running[0]["source"] == str(VIDEO)
    finally:
        settings.unlink(missing_ok=True)


def test_local_logs_prints_the_run(real: LocalHome) -> None:
    """`local logs` reads the newest run: one this test makes, so what it reads never hangs on the order or the speed
    of the module's other tests (it read the hub test's last run, ended a seventh of a second in with 4 frames and 1
    stats line: five records exactly, four under load, and none when this test ran alone)."""
    made = CliRunner().invoke(
        app,
        [
            "local",
            "deployments",
            "run",
            "street",
            "--source",
            str(VIDEO),
            "--headless",
            "--seconds",
            "2",
        ],
    )
    assert made.exit_code == 0, made.output
    (ended,) = [x for x in _lines(made.stdout) if x["type"] == "run" and x.get("state") == "ended"]
    assert ended["summary"]["frames"] > 10
    result = CliRunner().invoke(
        app, ["local", "deployments", "logs", "street", "--json", "--limit", "5"]
    )
    assert result.exit_code == 0, result.output
    records = [LogRecord.model_validate(x) for x in _lines(result.stdout)]
    assert len(records) == 5 and all(r.kind in ("frame", "stats") for r in records)
    assert {r.run for r in records} == {ended["run"]}, "the newest run: the one just made"


def test_bench_prints_a_rate(real: LocalHome) -> None:
    result = CliRunner().invoke(
        app,
        [
            "local",
            "deployments",
            "bench",
            "street",
            "--source",
            str(VIDEO),
            "--seconds",
            "3",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    measured = json.loads(result.stdout)
    print(
        "\nbench:",
        json.dumps(
            {k: measured[k] for k in ("frames", "seconds", "results_per_second", "latency_ms")}
        ),
    )
    assert measured["results_per_second"] > 10 and measured["frames"] > 30


def test_doctor_on_this_device(real: LocalHome) -> None:
    result = CliRunner().invoke(app, ["local", "doctor", "--json"])
    report = json.loads(result.stdout)
    checks = {c["check"]: c for c in report["checks"]}
    # (its `device` row is this device's license: "info" where none is enrolled)
    assert checks["engine"]["status"] == "ok" and checks["system"]["status"] == "ok"
    print("\ndoctor:", json.dumps(report["checks"]))
