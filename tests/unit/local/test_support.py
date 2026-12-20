"""``pictograph local doctor --bundle FILE`` (pictograph.local._support): what a site sends support - doctor's checks,
versions, each service, each bundle's settings, its runs and the tail of its log - and never an API key, a token or a
secret's value, wherever this machine holds one.
"""

# ruff: noqa: S105 - every secret here is a planted fake: the test proves none reaches a support bundle

from __future__ import annotations

import json
import stat
import tarfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pictograph.cli._app import app
from pictograph.local import LocalHome, _service
from pictograph.local._secrets import set_secret
from pictograph.local._service import Services
from pictograph.local._support import _linux_release, destination, redact_text
from tests.unit.local.helpers import frame_record, make_bundle, write_run
from tests.unit.local.logwriter import envelope
from tests.unit.local.test_service import FakeSystem

# a key's shape the redaction must catch whole; its underscores keep the public mirror's leak guard (16 letters or
# digits in a row after pk_live_) for real keys alone
API_KEY = "pk_live_PLANTED_apikey_PLANTED_apikey_PLANTED12"
SECRET = "planted-secret-value-7f3a9"
SECRET_2 = "another-planted-secret-c41d"
RTSP_PASS = "planted-rtsp-pass-9q"
PATH_SECRET = "plantedPathSecretT0B0"
QUERY_SECRET = "planted-query-secret-k2"
BEAT_PASS = "planted-beat-pass-x8"
HUB_TOKEN = "planted-hub-token-0123456789abcdef"
PLANTED = (API_KEY, SECRET, SECRET_2, RTSP_PASS, PATH_SECRET, QUERY_SECRET, BEAT_PASS, HUB_TOKEN)


def _everything(archive: Path) -> dict[str, str]:
    out = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            raw = tar.extractfile(member)
            out[member.name] = raw.read().decode("utf-8") if raw is not None else ""
    return out


def test_a_support_bundle_holds_what_support_needs_and_no_secret_this_machine_holds(
    home: LocalHome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PICTOGRAPH_API_KEY", API_KEY)
    monkeypatch.setenv(
        "PICTOGRAPH_LOCAL_TOKEN", HUB_TOKEN
    )  # an engine's token in the environment: never said
    monkeypatch.setattr(_service, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    monkeypatch.setattr(_service, "SETTLE_S", 0.3)
    # the doctor reads the services of the Mac they were installed on, whatever machine runs this test: on Linux it
    # asked systemd's journal for the errors, which held none
    system = FakeSystem()
    monkeypatch.setattr(_service, "manager", lambda: "launchd")
    monkeypatch.setattr(_service, "_run", system)
    folder = make_bundle(home)
    bundle = home.bundle("deployment", "street")
    source = f"rtsp://admin:{RTSP_PASS}@cam.local/live"
    bundle.update_settings(
        {
            "source": source,
            "outputs": [
                {
                    "type": "webhook",
                    "url": f"https://hooks.example.com/services/{PATH_SECRET}?token={QUERY_SECRET}",
                    "secret_env": "HOOK_SECRET",
                },
                {"type": "udp", "host": "10.0.0.2", "port": 9000},
            ],
            "health": {"heartbeat": {"url": f"https://ops:{BEAT_PASS}@beat.example.com/beat"}},
        }
    )
    set_secret(bundle, "HOOK_SECRET", SECRET)
    set_secret(bundle, "BEAT_SECRET", SECRET_2)
    # a service whose words hold the source, and whose last errors leaked a key and a secret
    services = Services(home, manager_name="launchd", runner=system)
    services.install(
        "deployment", "street", argv=["/e", "run", "--source", source], source=source, settle_s=0.3
    )
    sid = str((services.record("deployment", "street") or {})["id"])
    services.error_path(sid).write_text(
        f"engine: webhook refused: Authorization: Bearer {API_KEY}\nengine: signing with {SECRET}\n"
    )
    # a run whose summary and records name the source, the key and a secret
    records = [
        frame_record(
            i,
            f"2026-12-04T10:00:{i % 60:02d}.5Z",
            source_url=source,
            note=f"key {API_KEY} {SECRET}",
        )
        for i in range(500)
    ]
    write_run(
        home,
        "20261204-100000-abcd",
        [
            (envelope("frames", n, records[n * 50 : (n + 1) * 50]), "2026-12-04T10:01:00Z")
            for n in range(10)
        ],
        summary={
            "source": source,
            "error": f"webhook https://x:{RTSP_PASS}@h/p?token={QUERY_SECRET}",
        },
    )
    out = tmp_path / "support.tar.gz"
    runner = CliRunner()
    done = runner.invoke(app, ["local", "doctor", "--bundle", str(out), "--json"])
    assert done.exit_code == 0, done.output
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    files = _everything(out)
    every = "\n".join([*files, *files.values(), done.stdout, done.stderr])
    leaked = [p for p in PLANTED if p in every]
    assert leaked == [], f"a secret reached the support bundle: {leaked}"
    root = "pictograph-local-support"
    assert json.loads(files[f"{root}/doctor.json"])["checks"]
    versions = json.loads(files[f"{root}/versions.json"])
    assert versions["pictograph"] and versions["python"] and versions["system"]["system"] == "macOS"
    settings = json.loads(files[f"{root}/bundles/deployment/street/settings.json"])
    assert settings["source"] == "rtsp://admin:***@cam.local/live"
    assert settings["outputs"][0]["url"] == "https://hooks.example.com/***", (
        "its host kept, its path never"
    )
    assert (
        settings["outputs"][0]["secret_env"] == "HOOK_SECRET"
        and settings["outputs"][1]["host"] == "10.0.0.2"
    )
    assert settings["health"]["heartbeat"]["url"] == "https://beat.example.com/***"
    assert json.loads(files[f"{root}/bundles/deployment/street/secrets.json"]) == {
        "names": ["HOOK_SECRET", "BEAT_SECRET"]
    }
    tail = files[f"{root}/bundles/deployment/street/log-tail.jsonl"].splitlines()
    assert 0 < len(tail) <= 200, "a bounded tail of its log"
    assert json.loads(tail[-1])["record"]["frame"] == 499, "the last of it, newest last"
    services_said = json.loads(files[f"{root}/services.json"])
    assert services_said[0]["source"] == "rtsp://admin:***@cam.local/live"
    assert "Bearer ***" in services_said[0]["errors"]
    runs = json.loads(files[f"{root}/bundles/deployment/street/runs.json"])
    assert runs[0]["summary"]["source"] == "rtsp://admin:***@cam.local/live"
    assert (folder / "secrets.env").read_text().count("=") == 2, "the bundle's own file untouched"


def test_the_systems_name_is_read_from_its_file_and_the_file_closed(tmp_path: Path) -> None:
    release = tmp_path / "os-release"
    release.write_text(
        'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.3 LTS"\nID=ubuntu\n', encoding="utf-8"
    )
    # a file left open fails this test where it is collected (filterwarnings: error)
    assert _linux_release(str(release)) == "Ubuntu 24.04.3 LTS"
    assert _linux_release(str(tmp_path / "none")) is None


def test_every_word_is_redacted_the_same_way() -> None:
    assert redact_text(f"rtsp://u:{RTSP_PASS}@h/x") == "rtsp://u:***@h/x"
    assert redact_text(f"X-API-Key: {API_KEY}") == "X-API-Key: pk_***"
    assert redact_text("Authorization: Bearer abc.def-ghi") == "Authorization: Bearer ***"
    assert (
        redact_text(f"https://h/p?a=1&token={QUERY_SECRET}#code=xyz")
        == "https://h/p?a=1&token=***#code=***"
    )
    assert (
        destination(f"https://h.example:8443/services/{PATH_SECRET}?k=v")
        == "https://h.example:8443/***"
    )
    assert destination("not a url") == "***"
