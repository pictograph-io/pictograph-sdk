"""The CLI's hub: 127.0.0.1 alone, its own name in Host, its token on every API call, no CORS; the UI's files with the
token in ``index.html`` and never a file outside their folder; every route of the local UI's API; engine sessions (the
fake engine's) started, shared, switched and ended."""

from __future__ import annotations

import http.client
import json
import os
import socket
import time
from pathlib import Path
from typing import Any

import pytest
from pytest_httpx import HTTPXMock

from pictograph.local import Hub, LocalConflictError, LocalHome, _hub as hub_module
from pictograph.models.workflow import RunLogPage, RunLogSummary
from tests.unit.local.helpers import frame_record, make_bundle, write_run
from tests.unit.local.logwriter import envelope


class Answer:
    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.status, self.headers, self.body = status, headers, body

    def json(self) -> Any:
        return json.loads(self.body)


def call(
    hub: Hub,
    method: str,
    path: str,
    *,
    body: Any = None,
    raw: bytes | None = None,
    token: str | None = "",
    host: str | None = "",
    headers: dict[str, str] | None = None,
    length: int | None = None,
) -> Answer:
    """One request, its every header as given (``length``: a Content-Length announced, its body never sent)."""
    conn = http.client.HTTPConnection("127.0.0.1", hub.port, timeout=60)
    sent: dict[str, str] = dict(headers or {})
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    if data is not None:
        sent.setdefault("Content-Type", "application/json")
    if token is not None:
        sent["X-Pictograph-Local"] = token or hub.token
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    if host is not None:
        conn.putheader("Host", host or f"127.0.0.1:{hub.port}")
    for k, v in sent.items():
        conn.putheader(k, v)
    if length is not None:
        conn.putheader("Content-Length", str(length))
    elif data is not None:
        conn.putheader("Content-Length", str(len(data)))
    conn.endheaders(data)
    response = conn.getresponse()
    answer = Answer(
        response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
    )
    conn.close()
    return answer


@pytest.fixture
def hub(home: LocalHome) -> Hub:
    with Hub(home, port=0) as started:
        yield started


@pytest.fixture
def ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "ui"
    (folder / "assets").mkdir(parents=True)
    (folder / "index.html").write_text(
        "<!doctype html><html><head><title>x</title></head><body></body></html>"
    )
    (folder / "assets" / "app-1a2b.js").write_text("console.log('local')")
    (folder / "logo.svg").write_text("<svg/>")
    (tmp_path / "secret.txt").write_text("outside")
    (folder / "escape.txt").symlink_to(tmp_path / "secret.txt")
    monkeypatch.setenv("PICTOGRAPH_LOCAL_UI", str(folder))
    return folder


# ------------------------------------------------------------------------------------------------------- who may talk


def _closed(sock: socket.socket, within: float) -> bool:
    """Whether the hub closed ``sock`` (an end of stream, or a reset) within ``within`` seconds."""
    sock.settimeout(within)
    try:
        return sock.recv(1) == b""
    except ConnectionResetError:
        return True
    except TimeoutError:
        return False


def _still_open(sock: socket.socket) -> bool:
    sock.setblocking(False)
    try:
        return sock.recv(1) != b""
    except BlockingIOError:
        return True  # nothing to read, and not closed
    except ConnectionResetError:
        return False
    finally:
        sock.setblocking(True)


def test_a_connection_that_says_nothing_is_closed(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L5: an idle connection (a keep-alive left open, a client that never finishes its request) is closed after the
    idle timeout - no thread is held by one forever. Without it this waits out the 10 s and fails."""
    assert (
        hub_module._Handler.timeout == hub_module.IDLE_TIMEOUT_S
        and 0 < hub_module.IDLE_TIMEOUT_S <= 120
    )
    monkeypatch.setattr(hub_module._Handler, "timeout", 0.5)
    with Hub(home, port=0) as started:
        idle = socket.create_connection(("127.0.0.1", started.port), timeout=5)
        try:
            assert _closed(idle, within=10)
        finally:
            idle.close()
        assert call(started, "GET", "/api/local/status").status == 200


def test_a_connection_past_the_cap_is_turned_away_and_its_slot_comes_back(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L5: past MAX_CONNECTIONS a connection is closed as it arrives - while the ones holding the slots are still open
    (a state, never a clock) - and a slot freed is a call that goes through."""
    monkeypatch.setattr(hub_module, "MAX_CONNECTIONS", 2)
    monkeypatch.setattr(hub_module._Handler, "timeout", 30.0)
    with Hub(home, port=0) as started:
        held = [socket.create_connection(("127.0.0.1", started.port), timeout=5) for _ in range(2)]
        time.sleep(0.2)  # both accepted, each holding a slot
        flood = socket.create_connection(("127.0.0.1", started.port), timeout=5)
        try:
            assert _closed(flood, within=10), "the third connection is turned away"
            assert all(_still_open(s) for s in held), "while the two holding the slots are open"
        finally:
            flood.close()
            for s in held:
                s.close()
        for _ in range(50):  # the slots come back as their threads see the ends
            try:
                if call(started, "GET", "/api/local/status").status == 200:
                    break
            except (http.client.RemoteDisconnected, ConnectionError):
                pass  # turned away while a thread was still ending: ask again
            time.sleep(0.1)
        else:
            pytest.fail("no slot came back")


def test_only_its_own_name_in_host(hub: Hub) -> None:
    for host in ("evil.example:80", f"evil.example:{hub.port}", "127.0.0.1:1", None):
        assert call(hub, "GET", "/api/local/status", host=host).status == 403
        assert call(hub, "GET", "/", host=host, token=None).status == 403
    for host in (f"127.0.0.1:{hub.port}", f"localhost:{hub.port}", f"LOCALHOST:{hub.port}"):
        assert call(hub, "GET", "/api/local/status", host=host).status == 200


def test_every_api_call_carries_the_token(hub: Hub) -> None:
    missing = call(hub, "GET", "/api/local/status", token=None)
    assert missing.status == 401 and missing.json()["code"] == "token_required"
    assert call(hub, "GET", "/api/local/status", token="wrong").status == 401  # noqa: S106
    assert call(hub, "GET", "/api/local/status").status == 200
    assert (
        call(hub, "GET", "/", token=None).status == 200
    )  # the page itself is how the token arrives


def test_no_other_origin_and_no_cors(hub: Hub) -> None:
    refused = call(hub, "GET", "/api/local/status", headers={"Origin": "https://evil.example"})
    assert refused.status == 403 and refused.json()["code"] == "forbidden_origin"
    own = call(hub, "GET", "/api/local/status", headers={"Origin": f"http://127.0.0.1:{hub.port}"})
    assert own.status == 200
    preflight = call(
        hub,
        "OPTIONS",
        "/api/local/bundles",
        token=None,
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert preflight.status in (401, 403)
    for answer in (own, refused, preflight):
        assert not any(k.startswith("access-control-") for k in answer.headers)
        assert (
            answer.headers["x-content-type-options"] == "nosniff"
            and answer.headers["x-frame-options"] == "DENY"
        )


def test_an_unknown_parameter_or_route_is_refused(hub: Hub) -> None:
    unknown = call(hub, "GET", "/api/local/status?fields=all")
    assert unknown.status == 400 and unknown.json()["code"] == "unknown_parameter"
    assert call(hub, "GET", "/api/local/status?organization_id=org").status == 200
    assert call(hub, "GET", "/api/local/nothing").status == 404
    assert call(hub, "POST", "/api/local/status").status == 405
    assert call(hub, "GET", "/api/other").status == 404
    assert call(hub, "POST", "/index.html", token=None).status == 405
    assert call(hub, "GET", "/api/local/bundles?limit=0").status == 400
    assert call(hub, "GET", "/api/local/bundles?limit=two").status == 400
    assert call(hub, "GET", "/api/local/bundles?kind=model").status == 400


# ------------------------------------------------------------------------------------------------------- the UI's files


def test_no_page_carries_the_token_and_every_app_route_is_the_page(hub: Hub, ui: Path) -> None:
    # the token reaches the page only in the link the CLI opens (2026-11-29 review: any program or user of the device
    # could read it from the page and steer runs, read the camera, or pull with the owner's key)
    index = call(hub, "GET", "/", token=None)
    assert index.status == 200 and index.headers["content-type"].startswith("text/html")
    assert (
        hub.token not in index.body.decode() and "pictograph-local-token" not in index.body.decode()
    )
    assert index.headers["cache-control"] == "no-store"
    policy = index.headers["content-security-policy"]
    assert (
        "script-src 'self'" in policy
        and "connect-src 'self' ws://127.0.0.1:* ws://localhost:*" in policy
    )
    assert "frame-ancestors 'none'" in policy
    for route in ("/deployments/street", "/workflows/gate/run", "/index.html"):
        page = call(hub, "GET", route, token=None)
        assert page.status == 200 and hub.token not in page.body.decode()
        assert page.body == index.body  # a route of the app is the page
    asset = call(hub, "GET", "/assets/app-1a2b.js", token=None)
    assert asset.status == 200 and asset.headers["content-type"].startswith("text/javascript")
    assert "immutable" in asset.headers["cache-control"]
    assert call(hub, "GET", "/logo.svg", token=None).headers["cache-control"] == "no-cache"
    head = call(hub, "HEAD", "/assets/app-1a2b.js", token=None)
    assert head.status == 200 and head.body == b""


@pytest.mark.parametrize(
    "path",
    [
        "/missing.js",
        "/escape.txt",
        "/..%2Fsecret.txt",
        "/assets/..%2F..%2Fsecret.txt",
        "/.env",
        "/a%00b",
    ],
)
def test_never_a_file_outside_the_ui_folder(hub: Hub, ui: Path, path: str) -> None:
    answer = call(hub, "GET", path, token=None)
    assert answer.status == 404 and b"outside" not in answer.body


def test_without_a_bundled_ui_a_page_says_so(hub: Hub) -> None:
    page = call(hub, "GET", "/deployments/street", token=None)
    assert page.status == 200 and b"has no local UI" in page.body and b"/api/local/" in page.body
    assert (
        hub.token.encode() not in page.body
    )  # the API is the hub's, UI or none: its token only in the CLI's link
    status = call(hub, "GET", "/api/local/status", token=hub.token)
    assert status.status == 200 and status.json()["engine"]["state"] == "missing"


def test_the_clis_link_carries_the_token_in_its_fragment(hub: Hub) -> None:
    from urllib.parse import quote, urlsplit

    for link in (hub.link, hub.page_url("deployment", "Swift Falcon", "logs")):
        parts = urlsplit(link)
        assert (
            parts.hostname == "127.0.0.1" and parts.fragment == f"token={quote(hub.token, safe='')}"
        )
        assert hub.token not in parts.query  # never in what a browser sends
    assert (
        urlsplit(hub.page_url("deployment", "Swift Falcon")).query
        == "bundle=deployment/Swift%20Falcon&view=run"
    )


def test_a_browser_the_cli_opens_gets_a_one_time_code_the_page_exchanges_for_the_token(
    hub: Hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A browser's command line is every user's to read, so the CLI opens it at a one-time code, never
    the token. The page exchanges it (POST /api/local/token, the one call made without the token, its Host and Origin
    checked as every call's) once, within 60 s; a code used, expired or never minted is refused."""
    from urllib.parse import unquote, urlsplit

    own = {"Origin": f"http://127.0.0.1:{hub.port}"}
    opened = hub.open_url("deployment", "Swift Falcon", "logs")
    parts = urlsplit(opened)
    assert parts.query == "bundle=deployment/Swift%20Falcon&view=logs" and hub.token not in opened
    assert parts.fragment.startswith("code=")
    code = unquote(parts.fragment[len("code=") :])
    route = "/api/local/token"
    foreign = call(
        hub,
        "POST",
        route,
        body={"code": code},
        token=None,
        headers={"Origin": "https://evil.example"},
    )
    assert foreign.status == 403 and foreign.json()["code"] == "forbidden_origin"
    assert (
        call(hub, "POST", route, body={"code": code}, token=None, host="evil.example:80").status
        == 403
    )
    taken = call(hub, "POST", route, body={"code": code}, token=None, headers=own)
    assert taken.status == 200 and taken.json() == {"token": hub.token}
    assert taken.headers["cache-control"] == "no-store"
    reused = call(hub, "POST", route, body={"code": code}, token=None, headers=own)
    assert reused.status == 401 and reused.json()["code"] == "code_refused", "a code is taken once"
    assert urlsplit(hub.open_url()).path == "/" and urlsplit(hub.open_url()).query == ""
    monkeypatch.setattr(hub_module, "CODE_TTL_S", -1.0)  # minted already past its minute
    late = unquote(urlsplit(hub.open_url()).fragment[len("code=") :])
    assert call(hub, "POST", route, body={"code": late}, token=None).status == 401, (
        "an expired code"
    )
    assert call(hub, "POST", route, body={"code": "never-minted"}, token=None).status == 401
    for body in ({"code": 1}, {}, {"code": code, "token": "x"}):
        assert call(hub, "POST", route, body=body, token=None).status == 400, body
    assert call(hub, "GET", route, token=None).status == 405
    assert call(hub, "GET", "/api/local/status", token=None).status == 401, (
        "every other call still needs it"
    )


def test_the_hubs_rows_never_show_a_cameras_password(
    hub: Hub, home: LocalHome, fake_engine: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A run's row, a service's, and an error the hub answers hide an address's password; the saved
    setting the page's Configuration edits keeps it whole."""
    from pictograph.local import _hub as hub_module, _service
    from tests.unit.local.test_service import FakeSystem

    address = "rtsp://admin:s3cret@cam.local/live"
    make_bundle(home, settings={"source": address})
    write_run(
        home,
        "1795968000-aaaaaaaa",
        [
            (
                envelope(
                    "frames",
                    1,
                    [frame_record(1, "2026-11-29T16:00:01Z")],
                    run="1795968000-aaaaaaaa",
                ),
                "2026-11-29T16:00:02.000Z",
            )
        ],
        summary={
            "run": "1795968000-aaaaaaaa",
            "source": address,
            "error": f"could not open {address}",
            "started_at": "2026-11-29T16:00:00Z",
        },
    )
    rows = call(hub, "GET", "/api/local/bundles/deployment/street/runs").json()["data"]
    assert rows[0]["source"] == "rtsp://admin:***@cam.local/live"
    assert rows[0]["error"] == "could not open rtsp://admin:***@cam.local/live"
    detail = call(hub, "GET", "/api/local/bundles/deployment/street").json()
    assert detail["settings"]["source"] == address, (
        "the saved setting, whole: the page's Configuration edits it"
    )
    refused = call(
        hub,
        "PATCH",
        "/api/local/bundles/deployment/street",
        body={"settings": {"source": "rtsp://admin:s3cret@cam.local:port/live"}},
    )
    assert refused.status == 400 and "s3cret" not in refused.body.decode()
    system = FakeSystem()
    monkeypatch.setattr(_service, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    monkeypatch.setattr(_service, "SETTLE_S", 0.3)
    monkeypatch.setattr(
        hub_module,
        "Services",
        lambda h: _service.Services(h, manager_name="launchd", runner=system),
    )
    started = call(hub, "POST", "/api/local/bundles/deployment/street/service")
    assert started.status == 201, started.body
    listed = call(hub, "GET", "/api/local/bundles").json()["data"]
    for shown_service in (started.json(), listed[0]["service"]):
        assert shown_service["source"] == "rtsp://admin:***@cam.local/live"
        assert "s3cret" not in json.dumps(shown_service)
    kept = json.loads(next((home.root / "services").glob("*.json")).read_text())
    assert kept["source"] == address


# ------------------------------------------------------------------------------------------------------- status, cameras, bundles


def test_the_page_reads_and_moves_the_mode(
    hub: Hub, home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The local UI's switch: the status says the mode (and whether the device is held in it); PUT moves it, into the
    home's config.json - the switch the CLI's `mode` reads; a held device and a body it cannot read are refused."""
    monkeypatch.delenv("PICTOGRAPH_LOCAL_MODE", raising=False)
    status = call(hub, "GET", "/api/local/status").json()
    assert (status["mode"], status["mode_locked"]) == ("connected", False)
    went = call(hub, "PUT", "/api/local/mode", body={"mode": "offline"})
    assert went.status == 200 and went.json()["mode"] == "offline"
    assert home.offline, "the same switch the CLI reads"
    assert call(hub, "PUT", "/api/local/mode", body={"mode": "elsewhere"}).status == 400
    assert call(hub, "PUT", "/api/local/mode", body={"mode": "offline", "x": 1}).status == 400
    assert call(hub, "POST", "/api/local/mode", body={"mode": "offline"}).status == 405
    monkeypatch.setenv("PICTOGRAPH_LOCAL_MODE", "offline")
    held = call(hub, "PUT", "/api/local/mode", body={"mode": "connected"})
    assert held.status == 409 and held.json()["code"] == "mode_locked"
    assert call(hub, "GET", "/api/local/status").json()["mode_locked"] is True


def test_status_and_cameras(hub: Hub, fake_engine: Path, home: LocalHome) -> None:
    status = call(hub, "GET", "/api/local/status").json()
    assert status["home"] == str(home.root) and status["version"]
    assert status["engine"] == {
        "state": "ready",
        "path": str(fake_engine),
        "version": None,
        "engine": "pictograph-local-engine",
        "accelerator": "silicon",
    }
    assert [a["name"] for a in status["accelerators"]] == ["silicon", "cuda"]
    assert status["accelerators"][0]["available"] is True
    assert call(hub, "GET", "/api/local/cameras").json() == {
        "access": "authorized",
        "cameras": [{"index": 0, "id": "fake-0", "name": "Fake Camera"}],
    }


def test_without_an_engine(hub: Hub, bundle: Path) -> None:
    status = call(hub, "GET", "/api/local/status").json()
    assert (
        status["engine"]["state"] == "missing" and status["accelerators"][0]["available"] is False
    )
    assert status["engine"]["fix"].startswith("pip install 'pictograph-local-engine")
    cameras = call(hub, "GET", "/api/local/cameras")
    assert cameras.status == 409 and cameras.json()["code"] == "engine_not_installed"
    session = call(hub, "POST", "/api/local/bundles/deployment/street/session")
    assert session.status == 409 and session.json()["code"] == "engine_not_installed"


def test_bundles_list_read_and_settings(hub: Hub, home: LocalHome) -> None:
    make_bundle(home, "deployment", "street")
    make_bundle(home, "deployment", "alley")
    make_bundle(home, "workflow", "gate")
    listed = call(hub, "GET", "/api/local/bundles").json()
    assert [b["name"] for b in listed["data"]] == ["alley", "street", "gate"]
    assert listed["pagination"] == {"total": 3, "limit": 100, "offset": 0, "has_more": False}
    paged = call(hub, "GET", "/api/local/bundles?kind=deployment&limit=1&offset=1").json()
    assert [b["name"] for b in paged["data"]] == ["street"] and paged["pagination"][
        "has_more"
    ] is False
    assert call(hub, "GET", "/api/local/bundles?kind=workflows").json()["data"][0]["name"] == "gate"
    detail = call(hub, "GET", "/api/local/bundles/deployment/street").json()
    assert detail["classes"] == [
        {"name": "car", "color": "#ed3e49"},
        {"name": "person", "color": "#00e5ff"},
    ]
    assert detail["running"] is False and detail["settings"]["confidence"] is None
    changed = call(
        hub, "PATCH", "/api/local/bundles/deployment/street", body={"settings": {"confidence": 0.6}}
    )
    assert changed.status == 200 and changed.json()["settings"]["confidence"] == 0.6
    assert (
        call(hub, "GET", "/api/local/bundles/deployments/street").json()["settings"]["confidence"]
        == 0.6
    )
    for body, words in [
        ({"settings": {"fps": 1}}, "Unknown setting"),
        ({"confidence": 1}, "settings"),
        ({"settings": {"confidence": 9}}, "between 0 and 1"),
    ]:
        refused = call(hub, "PATCH", "/api/local/bundles/deployment/street", body=body)
        assert refused.status == 400 and words in refused.json()["detail"]
    assert call(hub, "PATCH", "/api/local/bundles/deployment/street", raw=b"{nope").status == 400
    # outputs as the engines take them; offline, only this device's own network
    public = {"settings": {"outputs": [{"type": "webhook", "url": "https://93.184.216.34/in"}]}}
    assert call(hub, "PATCH", "/api/local/bundles/deployment/street", body=public).status == 200
    assert call(hub, "PUT", "/api/local/mode", body={"mode": "offline"}).status == 409, (
        "the switch waits for every destination to be on this device's network"
    )
    lan = {"settings": {"outputs": [{"type": "udp", "host": "10.0.0.2", "port": 9000}]}}
    assert call(hub, "PATCH", "/api/local/bundles/deployment/street", body=lan).status == 200
    assert call(hub, "PUT", "/api/local/mode", body={"mode": "offline"}).status == 200
    offline = call(hub, "PATCH", "/api/local/bundles/deployment/street", body=public)
    assert offline.status == 400 and "offline" in offline.json()["detail"]
    assert call(hub, "PUT", "/api/local/mode", body={"mode": "connected"}).status == 200
    big = call(hub, "PATCH", "/api/local/bundles/deployment/street", length=2 << 20)
    assert big.status == 413 and big.headers.get("connection") == "close"
    missing = call(hub, "GET", "/api/local/bundles/deployment/nothing")
    assert missing.status == 404 and missing.json()["detail"].startswith(
        "There is no local deployment"
    )
    assert call(hub, "GET", "/api/local/bundles/deployment/.hidden").status == 400
    # deleted from the page (offline too: its weights are this device's), its runs' logs with it
    gone = call(hub, "DELETE", "/api/local/bundles/deployment/street")
    assert gone.status == 200 and gone.json()["deleted"] is True
    assert call(hub, "GET", "/api/local/bundles/deployment/street").status == 404


# ------------------------------------------------------------------------------------------------------- sessions


def _ws_messages(
    started: dict, hub: Hub, wanted: int, *, send: list[dict] | None = None
) -> list[Any]:
    from websockets.sync.client import connect

    port = int(started["ws"].split(":")[2].split("/")[0])
    sock = socket.create_connection(("127.0.0.1", port))
    got: list[Any] = []
    with connect(started["ws"], sock=sock, origin=hub.origins()[0], open_timeout=10) as ws:
        for message in send or []:
            ws.send(json.dumps(message))
        deadline = time.time() + 15
        while len(got) < wanted and time.time() < deadline:
            try:
                got.append(ws.recv(timeout=5))
            except TimeoutError:
                break
    return got


def test_a_service_never_starts_on_a_setting_its_unit_could_not_hold(
    hub: Hub,
    fake_engine: Path,
    bundle: Path,
    home: LocalHome,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A service's words are written into a unit: a NUL or a line break in a source, a camera format or a number would
    end a line there and start a directive of its own (a shell, on every boot). Each one is refused before anything is
    written - from the service route's body, and from a saved setting planted to be read by it later."""
    from pictograph.local import _hub as hub_module, _service
    from tests.unit.local.test_service import FakeSystem

    system = FakeSystem()
    monkeypatch.setattr(_service, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    monkeypatch.setattr(_service, "SETTLE_S", 0.3)
    monkeypatch.setattr(
        hub_module,
        "Services",
        lambda h: _service.Services(h, manager_name="launchd", runner=system),
    )
    video = tmp_path / "street.mp4"
    video.write_bytes(b"x")
    route = "/api/local/bundles/deployment/street/service"
    payloads = [
        ({"source": "rtsp://cam/live\u0000ExecStart=\u0000ExecStart=/bin/sh"}, "invalid_source"),
        ({"source": "rtsp://cam/live\nExecStart=/bin/sh"}, "invalid_source"),
        (
            {"source": str(video), "camera_format": "1280x720@30\u0000ExecStart=/bin/sh"},
            "invalid_settings",
        ),
        ({"source": str(video), "confidence": "0.5\nExecStart=/bin/sh"}, "invalid_settings"),
        ({"source": str(video), "max_rate": -1}, "invalid_settings"),
    ]
    for body, code in payloads:
        refused = call(hub, "POST", route, body=body)
        assert refused.status == 400 and refused.json()["code"] == code, (body, refused.body)
    planted = call(
        hub,
        "PATCH",
        "/api/local/bundles/deployment/street",
        body={"settings": {"source": "rtsp://cam/a\u0000ExecStart=/bin/sh"}},
    )
    assert planted.status == 400 and planted.json()["code"] == "invalid_source"
    assert not (tmp_path / "LaunchAgents").exists() or not list(
        (tmp_path / "LaunchAgents").iterdir()
    )
    assert (
        not list((home.root / "services").glob("*")) if (home.root / "services").exists() else True
    )
    assert not [c for c in system.calls if c[:2] == ["launchctl", "bootstrap"]]


def test_a_bundle_run_as_a_service_from_the_page_its_session_refused_beside_it_then_stopped(
    hub: Hub,
    fake_engine: Path,
    bundle: Path,
    home: LocalHome,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from pictograph.local import _hub as hub_module, _service
    from tests.unit.local.test_service import FakeSystem

    system = FakeSystem()
    monkeypatch.setattr(_service, "launch_agents_dir", lambda: tmp_path / "LaunchAgents")
    monkeypatch.setattr(_service, "SETTLE_S", 0.3)
    monkeypatch.setattr(
        hub_module,
        "Services",
        lambda h: _service.Services(h, manager_name="launchd", runner=system),
    )
    video = tmp_path / "street.mp4"
    video.write_bytes(b"x")
    no_source = call(hub, "POST", "/api/local/bundles/deployment/street/service")
    assert no_source.status == 400 and no_source.json()["code"] == "no_source"
    bad = call(hub, "POST", "/api/local/bundles/deployment/street/service", body={"port": 1})
    assert bad.status == 400 and bad.json()["code"] == "invalid_body"
    started = call(
        hub, "POST", "/api/local/bundles/deployment/street/service", body={"source": str(video)}
    )
    assert started.status == 201, started.body
    got = started.json()
    assert got["state"] == "running" and got["source"] == str(video) and got["pid"] == 4242
    assert got["argv"][0] == str(fake_engine) and "--exit-on-stdin-close" not in got["argv"]
    rows = call(hub, "GET", "/api/local/bundles").json()["data"]
    assert rows[0]["service"]["state"] == "running"
    assert (
        call(hub, "GET", "/api/local/bundles/deployment/street").json()["service"]["state"]
        == "running"
    )
    # the page's own run is refused while the service runs it (two engines, one camera and one log)
    refused = call(
        hub, "POST", "/api/local/bundles/deployment/street/session", body={"source": str(video)}
    )
    assert refused.status == 409 and refused.json()["code"] == "running_as_service"
    stopped = call(hub, "DELETE", "/api/local/bundles/deployment/street/service")
    assert stopped.status == 200 and stopped.json()["state"] == "stopped"
    assert call(hub, "DELETE", "/api/local/bundles/deployment/street/service").status == 404
    assert call(hub, "GET", "/api/local/bundles").json()["data"][0]["service"] is None
    # deleting a bundle stops its service first
    assert (
        call(
            hub, "POST", "/api/local/bundles/deployment/street/service", body={"source": str(video)}
        ).status
        == 201
    )
    assert call(hub, "DELETE", "/api/local/bundles/deployment/street").status == 200
    assert not list((home.root / "services").glob("*.json"))
    assert sum(1 for c in system.calls if c[:2] == ["launchctl", "bootout"]) >= 2


def test_a_session_started_shared_switched_and_ended(
    hub: Hub,
    fake_engine: Path,
    bundle: Path,
    home: LocalHome,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    video = tmp_path / "street.mp4"
    video.write_bytes(b"x")
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "100000")
    monkeypatch.setenv("FAKE_ENGINE_FPS", "100")
    none = call(hub, "GET", "/api/local/bundles/deployment/street/session")
    assert (none.status, none.json()["code"]) == (404, "not_running")
    assert hub.sessions.all() == [], "read, never started"
    started = call(
        hub, "POST", "/api/local/bundles/deployment/street/session", body={"source": str(video)}
    )
    assert started.status == 200, started.body
    first = started.json()
    assert first["ws"].startswith("ws://127.0.0.1:") and "token=" in first["ws"]
    assert first["session"]["kind"] == "deployment" and first["session"]["log"].endswith(
        "logs/deployment/street"
    )
    messages = _ws_messages(first, hub, 12)
    texts = [json.loads(m) for m in messages if isinstance(m, str)]
    assert texts[0]["type"] == "session"
    assert {"frame", "look"} <= {t["type"] for t in texts}
    assert any(
        isinstance(m, bytes) and len(m) > 16 for m in messages
    )  # a picture: its 16 bytes, then a JPEG
    assert call(hub, "GET", "/api/local/bundles").json()["data"][0]["running"] is True
    again = call(hub, "POST", "/api/local/bundles/deployment/street/session").json()
    assert again["ws"] == first["ws"]  # the one session of the bundle
    read = call(hub, "GET", "/api/local/bundles/deployment/street/session").json()
    assert (read["ws"], read["run"]["source"]) == (first["ws"], str(video.resolve()))
    other = tmp_path / "other.mp4"
    other.write_bytes(b"x")
    switched = call(
        hub, "POST", "/api/local/bundles/deployment/street/session", body={"source": str(other)}
    )
    assert switched.status == 200
    deadline = time.time() + 60
    while time.time() < deadline:
        line = hub.sessions.get("deployment", "street").run
        if line and line.get("source") == str(other.resolve()) and line.get("state") == "running":
            break
        time.sleep(0.05)
    else:
        pytest.fail("the open session was not switched to the new source")
    runs = call(hub, "GET", "/api/local/bundles/deployment/street/runs").json()
    states = [r["state"] for r in runs["data"]]
    assert states[0] == "running" and "ended" in states[1:]
    assert call(hub, "DELETE", "/api/local/bundles/deployment/street/session").json() == {
        "ended": True
    }
    assert call(hub, "DELETE", "/api/local/bundles/deployment/street/session").json() == {
        "ended": False
    }
    assert call(hub, "GET", "/api/local/bundles").json()["data"][0]["running"] is False
    refused = call(hub, "POST", "/api/local/bundles/deployment/street/session", body={"source": 5})
    assert refused.status == 400
    assert (
        call(hub, "POST", "/api/local/bundles/deployment/street/session", body={"x": 1}).status
        == 400
    )
    assert call(hub, "PUT", "/api/local/bundles/deployment/street/session").status == 405


def test_a_page_that_went_away_ends_its_session_but_not_the_clis(
    hub: Hub,
    fake_engine: Path,
    bundle: Path,
    home: LocalHome,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A killed browser sends no DELETE: a session a page started ends once no page has held it for a while (the
    engine's run_stats count the pages each second); one the CLI started runs until the CLI ends it."""
    monkeypatch.setattr(hub_module, "UNWATCHED_S", 0.3)
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "100000")
    monkeypatch.setenv("FAKE_ENGINE_FPS", "100")
    video = tmp_path / "street.mp4"
    video.write_bytes(b"x")
    started = call(
        hub, "POST", "/api/local/bundles/deployment/street/session", body={"source": str(video)}
    )
    assert started.status == 200, started.body
    session = hub.sessions.get("deployment", "street")
    assert session is not None and session.end_when_unwatched
    time.sleep(1.0)
    assert session.alive  # never watched yet: a page that has not come is not one that left
    _ws_messages(started.json(), hub, 20)  # a page holds it, then goes away
    deadline = time.time() + 60
    while time.time() < deadline and session.alive:
        time.sleep(0.05)
    assert not session.alive and hub.sessions.get("deployment", "street") is None
    # The CLI's own session (`pictograph local deployments run`) is not a page's.
    cli = hub.sessions.start("deployment", "street", source=str(video))
    assert not cli.end_when_unwatched
    _ws_messages(cli.describe(), hub, 20)
    time.sleep(1.0)
    assert cli.alive
    assert hub.sessions.end("deployment", "street") is True


def test_a_session_holds_a_lease_on_its_bundles_versions_while_its_engine_lives(
    hub: Hub, fake_engine: Path, bundle: Path, tmp_path: Path
) -> None:
    """A page's session keeps the version its engine opened (and any it opens again on) from a pull's removal: its
    lease lives as long as its engine, and goes with it."""
    from pictograph.local._versions import Versions

    video = tmp_path / "street.mp4"
    video.write_bytes(b"x")
    versions = Versions(bundle, "deployment")
    hub.sessions.start("deployment", "street", source=str(video))
    try:
        [lease] = versions.live_leases()
        assert lease["pid"] == os.getpid() and isinstance(lease["generation"], int)
        assert "session" in lease["what"]
    finally:
        assert hub.sessions.end("deployment", "street") is True
    deadline = time.time() + 60
    while time.time() < deadline and versions.live_leases():
        time.sleep(0.05)
    assert versions.live_leases() == [], "its engine gone, it holds nothing"


def test_a_session_hands_its_engine_its_camera_format(
    hub: Hub, fake_engine: Path, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pictograph local deployments run --camera-format` with the UI: the hub's session starts its engine with it."""
    said = tmp_path / "argv.json"
    monkeypatch.setenv("FAKE_ENGINE_ARGV", str(said))
    hub.sessions.start("deployment", "street", source="camera", camera_format="1280x720@60")
    try:
        argv = json.loads(said.read_text())["argv"]
        assert argv[argv.index("--camera-format") + 1] == "1280x720@60"
        assert not {"--once", "--reconnect"} & set(argv), (
            "a page's file loops, its camera's run ends"
        )
    finally:
        assert hub.sessions.end("deployment", "street") is True


def test_a_session_plays_a_file_once_and_opens_a_camera_again_when_asked(
    hub: Hub, fake_engine: Path, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said = tmp_path / "argv.json"
    monkeypatch.setenv("FAKE_ENGINE_ARGV", str(said))
    hub.sessions.start("deployment", "street", once=True, reconnect=True)
    try:
        assert {"--once", "--reconnect"} <= set(json.loads(said.read_text())["argv"])
    finally:
        assert hub.sessions.end("deployment", "street") is True


def test_an_idle_session_no_page_holds_any_more_ends(
    hub: Hub,
    fake_engine: Path,
    bundle: Path,
    home: LocalHome,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page that opened the session, ran nothing (or stopped its run) and was then killed: no run, so no
    ``run_stats`` - the engine's idle ``pages`` lines say no page holds it, and it ends."""
    from websockets.sync.client import connect

    monkeypatch.setattr(hub_module, "UNWATCHED_S", 0.3)
    started = call(hub, "POST", "/api/local/bundles/deployment/street/session", body={})
    assert started.status == 200, started.body
    session = hub.sessions.get("deployment", "street")
    assert session is not None and session.end_when_unwatched
    described = started.json()
    port = int(described["ws"].split(":")[2].split("/")[0])
    sock = socket.create_connection(("127.0.0.1", port))
    with connect(described["ws"], sock=sock, origin=hub.origins()[0], open_timeout=10) as ws:
        ws.recv(timeout=5)  # the session's hello
        time.sleep(2.2)  # held across two of the engine's idle seconds
        assert session.alive
    deadline = time.time() + 60
    while time.time() < deadline and session.alive:
        time.sleep(0.05)
    assert not session.alive and hub.sessions.get("deployment", "street") is None


def test_a_page_gone_in_its_runs_first_second_still_ends_it(
    hub: Hub,
    fake_engine: Path,
    bundle: Path,
    home: LocalHome,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The page's own flow - POST {}, its socket, its source - and the page killed before the run's first stats: no
    `run_stats` ever counted it, yet the run had a page (only a page's socket starts one here), so it ends."""
    monkeypatch.setattr(hub_module, "UNWATCHED_S", 0.3)
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "100000")
    monkeypatch.setenv(
        "FAKE_ENGINE_FPS", "2"
    )  # a stats line each second: the page is gone before the first
    video = tmp_path / "street.mp4"
    video.write_bytes(b"x")
    started = call(hub, "POST", "/api/local/bundles/deployment/street/session", body={})
    assert started.status == 200, started.body
    session = hub.sessions.get("deployment", "street")
    assert session is not None
    said = _ws_messages(started.json(), hub, 2, send=[{"type": "source", "source": str(video)}])
    assert [json.loads(m)["type"] for m in said] == [
        "session",
        "run",
    ]  # its run opening, then the page is gone
    deadline = time.time() + 60
    while time.time() < deadline and session.alive:
        time.sleep(0.05)
    assert not session.alive and hub.sessions.get("deployment", "street") is None
    assert session.stats is not None and session.stats["pages"] == 0  # never seen at a page
    run = home.run("deployment", "street")
    assert run.ended  # ended as a run ends: its log and summary whole


def test_a_session_the_engine_cannot_open_is_its_words(
    hub: Hub, fake_engine: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_ENGINE_FAIL", "open")
    failed = call(hub, "POST", "/api/local/bundles/deployment/street/session")
    assert failed.status == 502 and "cannot run yet" in failed.json()["detail"]
    assert hub.sessions.get("deployment", "street") is None


def test_a_session_says_its_programs_proofs(
    hub: Hub, fake_engine: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine's proofs come before it listens: the session keeps them and its answer carries them; a program that
    answers otherwise is no session, in the engine's words."""
    monkeypatch.setenv("FAKE_ENGINE_PROOF", "tensors")
    started = call(hub, "POST", "/api/local/bundles/deployment/street/session")
    assert started.status == 200, started.body
    assert started.json()["proofs"] == [
        {
            "model": "Street detector",
            "passed": False,
            "kind": "tensors",
            "words": "the reference shows nothing it is sure of: held by its tensors",
        }
    ]
    assert hub.sessions.end("deployment", "street") is True
    monkeypatch.setenv("FAKE_ENGINE_PROOF", "answer")
    refused = call(hub, "POST", "/api/local/bundles/deployment/street/session")
    assert refused.status == 502
    assert "did not answer as the trained model does here" in refused.json()["detail"]
    assert hub.sessions.get("deployment", "street") is None


def test_a_cuda_bundle_has_no_session_here(hub: Hub, fake_engine: Path, home: LocalHome) -> None:
    make_bundle(home, "deployment", "gpu", accelerator="cuda")
    refused = call(hub, "POST", "/api/local/bundles/deployment/gpu/session")
    assert refused.status == 409 and refused.json()["code"] == "accelerator_unavailable"
    make_bundle(home, "deployment", "tpu", accelerator="tpu")
    assert call(hub, "POST", "/api/local/bundles/deployment/tpu/session").status == 409


def test_closing_the_hub_ends_its_sessions(
    home: LocalHome, fake_engine: Path, bundle: Path
) -> None:
    started = Hub(home, port=0).start()
    session = started.sessions.start("deployment", "street")
    assert session.alive and "Session(" in repr(session)
    started.close()
    assert session.process.wait_ended(10) and not session.alive


# ------------------------------------------------------------------------------------------------------- runs and logs


RUN_ID = "1795968000-aaaaaaaa"


def _logged(home: LocalHome) -> None:
    """A run's log as the engine writes one: its envelopes name the run its folder is named for."""
    batches = []
    for seq in range(1, 5):
        frames = [
            frame_record(2 * seq + k, f"2026-11-29T16:00:0{seq}.{k}00000Z", condition=bool(k))
            for k in range(2)
        ]
        batches.append(
            (envelope("frames", seq, frames, run=RUN_ID), f"2026-11-29T16:00:0{seq}.900Z")
        )
    batches.append(
        (
            envelope(
                "events",
                1,
                [
                    {
                        "type": "event",
                        "ts": "2026-11-29T16:00:02.5Z",
                        "trigger": "crossing-5e6f7a8b",
                        "values": {"line_events:m0:in": 1},
                    }
                ],
                run=RUN_ID,
            ),
            "2026-11-29T16:00:03.000Z",
        )
    )
    write_run(
        home,
        RUN_ID,
        batches,
        summary={
            "run": RUN_ID,
            "started_at": "2026-11-29T16:00:00Z",
            "frames": 8,
            "kind": "deployment",
        },
    )


def test_runs_newest_first_with_their_state(hub: Hub, home: LocalHome, bundle: Path) -> None:
    _logged(home)
    write_run(
        home,
        "1795968100-bbbbbbbb",
        [
            (
                envelope("frames", 1, [frame_record(1, "2026-11-29T17:00:00Z")]),
                "2026-11-29T17:00:01.000Z",
            )
        ],
    )  # written now, no summary: running
    runs = call(hub, "GET", "/api/local/bundles/deployment/street/runs").json()
    assert [(r["run"], r["state"]) for r in runs["data"]] == [
        ("1795968100-bbbbbbbb", "running"),
        ("1795968000-aaaaaaaa", "ended"),
    ]
    keys = {
        "run",
        "state",
        "source",
        "started_at",
        "ended_at",
        "frames",
        "seconds",
        "results_per_second",
        "latency_ms",
        "error",
        "log",
    }
    running, ended = runs["data"]
    assert keys <= set(running) and keys <= set(ended)
    assert ended["frames"] == 8 and ended["error"] is None and ended["state"] == "ended"
    # The running one: what it has done so far - its frames from its log, its age, its log's account.
    assert running["frames"] == 1 and running["ended_at"] is None and running["error"] is None
    assert running["started_at"].endswith("Z") and running["seconds"] >= 0
    assert running["log"]["records"] == {"frames": 1} and running["log"]["bytes"] > 0
    assert running["latency_ms"] == {} and running["results_per_second"] is not None


def test_a_run_that_stopped_without_its_summary_stands_still(
    hub: Hub, home: LocalHome, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An engine killed mid-run writes no run.json: its row ends at its last batch - its time and rate stand still -
    and says why it has no summary."""
    folder = write_run(
        home,
        "1795968200-cccccccc",
        [
            (
                envelope(
                    "frames",
                    1,
                    [frame_record(1, "2026-11-29T18:00:01Z")],
                    run="1795968200-cccccccc",
                ),
                "2026-11-29T18:00:02.000Z",
            ),
            (
                envelope(
                    "frames",
                    2,
                    [frame_record(2, "2026-11-29T18:00:04Z")],
                    run="1795968200-cccccccc",
                ),
                "2026-11-29T18:00:05.000Z",
            ),
        ],
    )
    old = time.time() - 120
    os.utime(folder / "batches.jsonl", (old, old))  # nothing written for two minutes: it stopped
    monkeypatch.setattr(hub_module, "_born", lambda _folder: "2026-11-29T18:00:00.000Z")
    rows = []
    for _ in range(2):
        rows.append(call(hub, "GET", "/api/local/bundles/deployment/street/runs").json()["data"][0])
        time.sleep(0.2)
    first, again = rows
    assert (
        first["state"] == "incomplete"
        and first["error"] == "The run stopped before writing a summary."
    )
    assert (
        first["started_at"] == "2026-11-29T18:00:00.000Z"
        and first["ended_at"] == "2026-11-29T18:00:05.000Z"
    )
    assert first["seconds"] == 5.0 and first["frames"] == 2 and first["results_per_second"] == 0.4
    assert again == first  # it stands still


def test_the_logs_page_is_the_apps_run_log_page(hub: Hub, home: LocalHome, bundle: Path) -> None:
    _logged(home)
    base = "/api/local/bundles/deployment/street/logs"
    page = call(hub, "GET", f"{base}?organization_id=o&stream=frames&limit=3&order=desc").json()
    RunLogPage.model_validate(page)
    assert (
        page["success"] is True
        and page["run"] == "1795968000-aaaaaaaa"
        and page["log_frames"] is True
    )
    assert [r["frame"] for r in page["records"]] == [9, 8, 7]
    following = call(
        hub, "GET", f"{base}?stream=frames&limit=3&order=desc&cursor={page['next_cursor']}"
    ).json()
    assert [r["frame"] for r in following["records"]] == [6, 5, 4]
    one = call(
        hub,
        "GET",
        f"{base}?stream=frames&full=true&engine_run=1795968000-aaaaaaaa&seq=2&record_index=1",
    )
    assert one.json()["records"][0]["pictograph"]["image"] == "local-000000005.jpg"
    branch = call(
        hub, "GET", f"{base}?stream=frames&branch=false&class=car&track_id=7&min_confidence=0.5"
    ).json()
    assert [r["frame"] for r in branch["records"]] == [2, 4, 6, 8]
    events = call(hub, "GET", f"{base}?stream=events&type=event&trigger=crossing-5e6f7a8b").json()
    assert events["records"][0]["values_text"] == "m0: 1 crossed in" and events["event_names"] == {}
    # The README's words for the same page.
    readme = call(
        hub, "GET", f"{base}?kinds=frame&classes=car&every=4&since=2026-11-29T16:00:02Z"
    ).json()
    assert [r["frame"] for r in readme["records"]] == [4, 8]
    assert call(hub, "GET", f"{base}?run=1795968000-aaaaaaaa").json()["stream"] == "events"
    for query, code in [
        ("kinds=frame,stats", "invalid_kinds"),
        ("kinds=frames", "invalid_kinds"),
        ("classes=car,bus", "invalid_classes"),
        ("stream=frames&cursor=nope", "invalid_cursor"),
        ("stream=frames&seq=1", "invalid_identity"),
        ("stream=frames&order=up", "invalid_order"),
        ("branch=maybe", "invalid_parameter"),
        ("min_confidence=2", "invalid_parameter"),
        ("limit=201", "invalid_parameter"),
        ("since=yesterday", "invalid_since"),
        ("stream=frames&stream=events", "invalid_parameter"),
    ]:
        refused = call(hub, "GET", f"{base}?{query}")
        assert refused.status == 400 and refused.json()["code"] == code, (query, refused.body)
    assert call(hub, "GET", f"{base}?run=nothing").status == 404


def test_the_summary_and_the_one_record_shape(hub: Hub, home: LocalHome, bundle: Path) -> None:
    _logged(home)
    summary = call(hub, "GET", "/api/local/bundles/deployment/street/logs/summary").json()
    RunLogSummary.model_validate(summary)
    assert summary["streams"]["frames"]["count"] == 8 and summary["streams"]["frames"][
        "condition"
    ] == {"passed": 4, "failed": 4}
    assert call(hub, "GET", "/api/local/bundles/deployment/street/logs/summary").json() == summary
    records = call(
        hub, "GET", "/api/local/bundles/deployment/street/records?kinds=frame&limit=3"
    ).json()
    assert (
        records["deployment"] == "street"
        and records["frames_logged"] is True
        and len(records["records"]) == 3
    )
    assert records["records"][0]["source"] == {"device": "local", "kind": None, "name": "local"}
    more = call(
        hub,
        "GET",
        f"/api/local/bundles/deployment/street/records?kinds=frame&limit=3&cursor={records['next_cursor']}",
    )
    assert [r["frame"]["number"] for r in more.json()["records"]] == [5, 6, 7]
    assert (
        call(hub, "GET", "/api/local/bundles/deployment/street/records?kinds=frames").status == 400
    )
    assert call(hub, "GET", "/api/local/bundles/deployment/street/records?limit=5000").status == 400


def test_a_bundle_with_no_run_has_no_log(hub: Hub, bundle: Path) -> None:
    missing = call(hub, "GET", "/api/local/bundles/deployment/street/logs")
    assert missing.status == 404 and "no log yet" in missing.json()["detail"]
    assert call(hub, "GET", "/api/local/bundles/deployment/street/runs").json()["data"] == []


# ------------------------------------------------------------------------------------------------------- the server


def test_a_port_asked_for_is_never_swapped_and_the_default_falls_back(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder = socket.socket()
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    taken = holder.getsockname()[1]
    try:
        with pytest.raises(LocalConflictError, match=f"Port {taken}"):
            Hub(home, port=taken)
        monkeypatch.setattr(hub_module, "DEFAULT_PORT", taken)
        fallback = Hub(home)
        assert fallback.port not in (0, taken)
        assert fallback.page_url("deployment", "Swift Falcon") == (
            f"http://127.0.0.1:{fallback.port}/?bundle=deployment/Swift%20Falcon&view=run"
            f"#token={fallback.token}"
        )
        assert fallback.page_url("workflow", "gate", "logs").endswith(
            f"?bundle=workflow/gate&view=logs#token={fallback.token}"
        )
        fallback.server.server_close()
    finally:
        holder.close()


def test_a_failure_of_its_own_is_a_500_in_json(hub: Hub, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(hub_module._doctor, "accelerators", broken)
    answer = call(hub, "GET", "/api/local/status")
    assert answer.status == 500 and answer.json() == {
        "detail": "Pictograph local's hub failed: RuntimeError.",
        "code": "internal_error",
    }


# ---------------------------------------------------------------------------------------------------- a CUDA bundle


@pytest.fixture
def fake_docker(fake_engine: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Docker as the CLI runs it for a CUDA bundle: what it was asked (its words, and whether the token and the source
    came in its environment) recorded - each run's appended - then the CUDA engine's words handed to the fake engine
    (every word after the image), its environment with them. A daemon run by root (never asked: no `docker info`), on a
    device of the test's own (its /dev, no Jetson)."""
    from pictograph.local import _engine

    record = tmp_path / "docker.json"
    path = tmp_path / "bin" / "docker"
    path.parent.mkdir(parents=True, exist_ok=True)
    image = "registry.example/pictograph-local-cuda:test"
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "words = sys.argv[1:]\n"
        "said = {'words': words, 'token_in_env': bool(os.environ.get('PICTOGRAPH_LOCAL_TOKEN')),"
        " 'source_env': os.environ.get('PICTOGRAPH_LOCAL_SOURCE')}\n"
        f"json.dump(said, open({str(record)!r}, 'w'))\n"
        f"open({str(record) + 'l'!r}, 'a').write(json.dumps(said) + '\\n')\n"
        f"at = words.index({image!r})\n"
        f"os.execv({str(fake_engine)!r}, [{str(fake_engine)!r}, *words[at + 1:]])\n"
    )
    path.chmod(0o755)
    dev = tmp_path / "dev"
    dev.mkdir(exist_ok=True)
    monkeypatch.setattr(_engine, "DEV", dev, raising=False)
    monkeypatch.setattr(_engine, "TEGRA_RELEASE", tmp_path / "missing")
    monkeypatch.setattr(_engine, "docker_rootless", lambda _docker: False, raising=False)
    monkeypatch.setattr(_engine, "container_hostname", lambda: "edge-box")
    monkeypatch.setattr(_engine, "OS_ID_FILE", tmp_path / "no-machine-id")
    monkeypatch.setenv("PICTOGRAPH_LOCAL_DOCKER", str(path))
    monkeypatch.setenv("PICTOGRAPH_LOCAL_CUDA_IMAGE", image)
    monkeypatch.setattr(hub_module._doctor, "cuda_present", lambda: True)
    return record


def _docker_runs(record: Path) -> list[dict[str, Any]]:
    """Every run the fake Docker was asked, in order."""
    path = Path(str(record) + "l")
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def _mounts(words: list[str]) -> list[str]:
    return [words[i + 1] for i, w in enumerate(words) if w == "--mount"]


def test_a_cuda_bundle_is_prepared_through_docker_as_it_is_pulled(
    home: LocalHome, fake_docker: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The pull's last step on a Linux + CUDA device: the CUDA engine's `prepare` in Docker, on the GPU, the plans' volume
    mounted - each TensorRT plan built there once, so the first run starts at once."""
    from pictograph.cli.commands import local as local_cli
    from pictograph.local._engine import PLAN_CACHE, plan_volume

    folder = make_bundle(home, name="street-cuda", accelerator="cuda")
    local_cli._prepare(home.bundle("deployment", "street-cuda"), home)
    words = json.loads(fake_docker.read_text())["words"]
    image_at = words.index("registry.example/pictograph-local-cuda:test")
    assert words[:2] == ["run", "--rm"] and words[words.index("--gpus") + 1] == "all"
    assert (
        words[words.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
        and "--read-only" in words
    )
    assert f"type=volume,src={plan_volume()},dst={PLAN_CACHE}" in _mounts(words), (
        "the plans built where every run of this user looks for them"
    )
    assert "-p" not in words and "--device" not in words, (
        "a prepare serves nothing and opens no camera"
    )
    assert words[image_at + 1 :] == ["prepare", "--bundle", str(folder)]
    said = capsys.readouterr().err
    assert "Building the TensorRT plans on this GPU" in said
    assert "Ready: the first run starts at once" in said


def test_a_cuda_bundle_runs_in_docker_as_the_user_given_only_what_its_source_needs(
    hub: Hub, home: LocalHome, fake_docker: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the hub, a CUDA bundle's session is the CUDA engine's image in Docker - as the
    calling user with no capability and a read-only root, on Docker's own network with only the server's port published
    on the loopback (the page reaches it there), the token and the source by name alone - given the bundle, its logs,
    the user's plan volume and its source's own folder or camera: never the home folder, never another camera. A source
    its container does not reach starts it again in one that does, the session the same."""
    from pictograph.local._engine import plan_volume

    dev = tmp_path / "dev"
    for n in (0, 1):
        (dev / f"video{n}").write_text("")
    folder = make_bundle(home, name="street-cuda", accelerator="cuda")
    logs = home.logs_dir("deployment", "street-cuda")
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "100000")
    videos = tmp_path / "videos"
    videos.mkdir()
    a, b = videos / "a.mp4", videos / "b.mp4"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    route = "/api/local/bundles/deployment/street-cuda/session"
    # the page's Run view: the source it will send, so its container is given what that source needs
    started = call(hub, "POST", route, body={"reach": str(a)})
    assert started.status == 200, started.body
    first = started.json()
    assert first["source"] == str(a.resolve()), "the page sends the source as this device names it"
    said = _ws_messages(first, hub, 1)
    assert [json.loads(m)["type"] for m in said] == ["session"], "the page reaches it at 127.0.0.1"
    asked = json.loads(fake_docker.read_text())
    words = asked["words"]
    port = int(first["ws"].split(":")[2].split("/")[0])
    at = words.index("registry.example/pictograph-local-cuda:test")
    assert words[:at] == [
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
        f"type=bind,src={home.device_dir},dst={home.device_dir}",
        "-p",
        f"127.0.0.1:{port}:{port}",
        "-e",
        "PICTOGRAPH_LOCAL_LISTEN=0.0.0.0",
        "-e",
        "PICTOGRAPH_LOCAL_TOKEN",
        "-e",
        "PICTOGRAPH_LOCAL_MODE=connected",
        "-e",
        f"PICTOGRAPH_LOCAL_DEVICE_DIR={home.device_dir}",
        "--mount",
        f"type=bind,src={folder},dst={folder},readonly",
        "--mount",
        f"type=volume,src={plan_volume()},dst=/var/cache/pictograph-prt",
        "--mount",
        f"type=bind,src={logs},dst={logs}",
        "--mount",
        f"type=bind,src={videos.resolve()},dst={videos.resolve()},readonly",
    ], (
        "no --network host, no home folder but this device's own (its license, read-write), no camera"
    )
    assert home.device_dir.is_dir() and oct(home.device_dir.stat().st_mode & 0o777) == "0o700"
    engine_words = words[at + 1 :]
    assert engine_words[:3] == ["run", "--bundle", str(folder)] and "--keep-open" in engine_words
    assert engine_words[-2:] == ["--port", str(port)] and "--source" not in engine_words
    session = hub.sessions.get("deployment", "street-cuda")
    assert session is not None and asked["token_in_env"] is True
    assert session.token not in " ".join(words), "the token is never an argument"
    # another file of the same folder: the same container
    again = call(hub, "POST", route, body={"reach": str(b)})
    assert (
        again.status == 200
        and again.json()["ws"] == first["ws"]
        and len(_docker_runs(fake_docker)) == 1
    )
    # a camera: a container of its own (its device alone), the session the same
    camera = call(hub, "POST", route, body={"reach": "camera:1"})
    assert camera.status == 200, camera.body
    assert (
        camera.json()["ws"] != first["ws"]
        and hub.sessions.get("deployment", "street-cuda") is session
    )
    runs = _docker_runs(fake_docker)
    assert len(runs) == 2
    relaunched = runs[-1]["words"]
    assert [relaunched[i + 1] for i, w in enumerate(relaunched) if w == "--device"] == [
        str(dev / "video1")
    ]
    assert not any(str(videos.resolve()) in m for m in _mounts(relaunched)), (
        "the file's folder no more"
    )
    assert [json.loads(m)["type"] for m in _ws_messages(camera.json(), hub, 1)] == ["session"]
    # a run of a file named at once: its source in Docker's environment, in no word of any process
    named = call(hub, "POST", route, body={"source": str(a)})
    assert named.status == 200, named.body
    run = _docker_runs(fake_docker)[-1]
    assert run["source_env"] == str(a.resolve())
    assert all(str(a) not in w for w in run["words"]) and "PICTOGRAPH_LOCAL_SOURCE" in run["words"]
    for body in ({"source": str(a), "reach": str(b)}, {"reach": 3}, {"port": 1}):
        refused = call(hub, "POST", route, body=body)
        assert refused.status == 400 and refused.json()["code"] == "invalid_body", body
    assert hub.sessions.end("deployment", "street-cuda") is True


def test_a_cuda_session_whose_engine_cannot_start_again_ends_at_once(
    hub: Hub, home: LocalHome, fake_docker: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_bundle(home, name="street-cuda", accelerator="cuda")
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "100000")
    one, two = tmp_path / "one" / "a.mp4", tmp_path / "two" / "b.mp4"
    for video in (one, two):
        video.parent.mkdir()
        video.write_bytes(b"x")
    route = "/api/local/bundles/deployment/street-cuda/session"
    assert call(hub, "POST", route, body={"reach": str(one)}).status == 200
    Path(os.environ["PICTOGRAPH_LOCAL_DOCKER"]).unlink()  # Docker gone since
    began = time.monotonic()
    refused = call(hub, "POST", route, body={"reach": str(two)})
    assert refused.status == 502 and refused.json()["code"] == "engine_failed"
    assert time.monotonic() - began < 30, "never the ready timeout's five minutes"
    assert hub.sessions.get("deployment", "street-cuda") is None


def test_a_cuda_bundle_where_it_cannot_run_says_why(
    hub: Hub, home: LocalHome, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    make_bundle(home, name="street-cuda", accelerator="cuda")
    monkeypatch.setattr(hub_module._doctor, "cuda_present", lambda: False)
    refused = call(hub, "POST", "/api/local/bundles/deployment/street-cuda/session", body={})
    assert refused.status == 409 and refused.json()["code"] == "accelerator_unavailable"
    # an NVIDIA GPU but no Docker to run the engine's image in
    monkeypatch.setattr(hub_module._doctor, "cuda_present", lambda: True)
    monkeypatch.setenv("PICTOGRAPH_LOCAL_DOCKER", str(tmp_path / "no-docker"))
    refused = call(hub, "POST", "/api/local/bundles/deployment/street-cuda/session", body={})
    assert refused.status == 409 and refused.json()["code"] == "engine_not_installed"


# ------------------------------------------------------------------------------------------- connected: the registry


@pytest.fixture
def platform_hub(home: LocalHome, monkeypatch: pytest.MonkeyPatch) -> Hub:
    """A hub whose page may reach the platform (the CLI hands it its API key's client), on a device left connected."""
    from pictograph import Client
    from tests.unit.local.test_pull import BASE

    monkeypatch.delenv("PICTOGRAPH_LOCAL_MODE", raising=False)
    with Hub(home, port=0, client=lambda: Client(api_key="pk_live_test", base_url=BASE)) as started:
        yield started


def _model_row(model_id: str, name: str) -> dict[str, Any]:
    return {
        "id": model_id,
        "organization_id": "org-1",
        "name": name,
        "model_type": "object_detection",
        "architecture": "RF-DETR Nano",
        "visibility": "private",
        "status": "ready",
        "created_at": "2026-11-29T10:00:00Z",
        "updated_at": "2026-11-29T10:00:00Z",
    }


def test_a_connected_page_reads_the_registry_with_what_is_here(
    platform_hub: Hub, home: LocalHome, httpx_mock: HTTPXMock
) -> None:
    """The organization's models as the page lists them, each with the bundle made from it here (or none)."""
    import re as _re

    make_bundle(home, "model", "Street", model_id="m-1")
    # the platform refuses a page over 100 (found live, 2026-11-29): a hundred at a time, to the last short page -
    # the platform's number here, never the module's own
    page = 100
    first = [_model_row("m-1", "Street detector")] + [
        _model_row(f"m-{i}", f"Model {i}") for i in range(2, page + 1)
    ]
    httpx_mock.add_response(
        method="GET",
        url=_re.compile(r".*/api/v1/developer/models/\?.*offset=0.*"),
        json={"data": first, "total": page + 1},
    )
    httpx_mock.add_response(
        method="GET",
        url=_re.compile(rf".*/api/v1/developer/models/\?.*offset={page}.*"),
        json={"data": [_model_row("m-last", "Parking")], "total": page + 1},
    )
    rows = call(platform_hub, "GET", "/api/local/registry/models").json()["data"]
    assert len(rows) == page + 1
    assert (rows[0]["name"], rows[0]["local"]) == ("Street detector", "Street"), "its name here"
    assert (rows[-1]["name"], rows[-1]["local"]) == ("Parking", None)
    assert rows[0]["architecture"] == "RF-DETR Nano" and rows[0]["type"] == "model"
    asked = [r.url.params for r in httpx_mock.get_requests()]
    assert [int(a["limit"]) for a in asked] == [page, page], "never more than the platform's page"
    assert [int(a["offset"]) for a in asked] == [0, page]
    assert call(platform_hub, "GET", "/api/local/registry/datasets").status == 404


def test_offline_the_registry_and_pulls_send_nothing_and_say_why(
    platform_hub: Hub, home: LocalHome, httpx_mock: HTTPXMock
) -> None:
    """Offline, every route that would reach the platform is refused before a request exists; a hub started without
    the platform says how to connect it."""
    make_bundle(
        home,
        name="street",
        extra={"source": {"type": "model", "id": "m-1", "name": "Street detector"}},
    )
    home.set_mode("offline")
    for method, path, body in (
        ("GET", "/api/local/registry/models", None),
        ("POST", "/api/local/models", {"type": "model", "ref": "Street detector"}),
        ("GET", "/api/local/registry/explore?q=street", None),
        ("POST", "/api/local/bundles/deployment/street/refresh", None),
    ):
        refused = call(platform_hub, method, path, body=body)
        assert refused.status == 409 and refused.json()["code"] == "offline", (path, refused.body)
    assert not httpx_mock.get_requests(), "offline: nothing reached the platform"
    home.set_mode("connected")
    with Hub(home, port=0) as bare:
        unconnected = call(bare, "GET", "/api/local/registry/models")
        assert unconnected.status == 409 and unconnected.json()["code"] == "no_client"


def _wait_job(hub: Hub, job_id: str) -> dict[str, Any]:
    deadline = time.time() + 60
    while time.time() < deadline:
        job = call(hub, "GET", f"/api/local/jobs/{job_id}").json()
        if job["state"] in ("done", "failed"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"the pull did not end: {job}")


def test_a_page_adds_a_model_as_a_job_and_refreshes_it(
    platform_hub: Hub, home: LocalHome, httpx_mock: HTTPXMock, fake_engine: Path, compiler: Path
) -> None:
    """A model is added from the page as a job the page reads as it goes: the platform's build waited out, the program
    downloaded, then prepared here; done, it is listed, and a deployment is made of it with nothing asked. A refresh
    brings each again from its own source."""
    from tests.unit.local.test_pull import ARTIFACT_URL, BASE, PROGRAM, _answer

    route = f"{BASE}/api/v1/developer/models/street-detector/local"
    httpx_mock.add_response(
        method="POST",
        url=route,
        status_code=409,
        headers={"Retry-After": "0"},
        json={"error": {"code": "model_preparing", "message": "Building its program."}},
    )
    answer = _answer(
        name="Street detector", source={"type": "model", "id": "m-1", "name": "street-detector"}
    )
    httpx_mock.add_response(method="POST", url=route, json=answer, is_reusable=True)
    httpx_mock.add_response(method="GET", url=ARTIFACT_URL, content=PROGRAM)
    started = call(
        platform_hub, "POST", "/api/local/models", body={"type": "model", "ref": "street-detector"}
    )
    assert started.status == 202 and started.json()["state"] == "waiting"
    done = _wait_job(platform_hub, started.json()["id"])
    assert done["state"] == "done", done
    assert (done["bundle"]["kind"], done["bundle"]["name"]) == ("model", "Street detector")
    assert done["prepared"]["state"] == "ready"
    assert call(platform_hub, "GET", "/api/local/bundles").json()["data"] == [], "it runs nothing"
    assert [m["name"] for m in call(platform_hub, "GET", "/api/local/models").json()["data"]] == [
        "Street detector"
    ]
    asked = len(httpx_mock.get_requests())
    made = call(
        platform_hub,
        "POST",
        "/api/local/deployments",
        body={"model": "Street detector", "name": "street"},
    )
    assert made.status == 201 and made.json()["name"] == "street", made.body
    assert len(httpx_mock.get_requests()) == asked, "nothing was asked of the platform"
    # refreshed: the model asked for again under the bundle's own name, its settings kept, the same program linked
    home.bundle("deployment", "street").update_settings({"confidence": 0.6})
    again = call(platform_hub, "POST", "/api/local/bundles/deployment/street/refresh")
    assert again.status == 202
    refreshed = _wait_job(platform_hub, again.json()["id"])
    assert refreshed["state"] == "done", refreshed
    assert home.bundle("deployment", "street").settings()["confidence"] == 0.6
    sent = json.loads(httpx_mock.get_requests()[-1].content)
    assert sent["name"] == "street" and sent["accelerator"] == "silicon"
    model = call(platform_hub, "POST", "/api/local/models/Street%20detector/refresh")
    assert model.status == 202
    assert _wait_job(platform_hub, model.json()["id"])["bundle"]["name"] == "Street detector"


def test_a_running_bundle_is_never_deleted_from_under_its_run(
    hub: Hub, home: LocalHome, fake_engine: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_bundle(home, name="street")
    monkeypatch.setenv("FAKE_ENGINE_FRAMES", "100000")
    assert call(hub, "POST", "/api/local/bundles/deployment/street/session").status == 200
    refused = call(hub, "DELETE", "/api/local/bundles/deployment/street")
    assert refused.status == 409 and refused.json()["code"] == "running"
    assert (home.root / "deployments" / "street" / "bundle.json").is_file()
    call(hub, "DELETE", "/api/local/bundles/deployment/street/session")


# ------------------------------------------------------------------------------------------- analytics, offline


def test_a_runs_analytics_come_from_its_local_log_offline_as_connected(
    hub: Hub, home: LocalHome
) -> None:
    """What the run detected, class by class and over time, beside its own rate and latency - read from the records
    the engine kept, so the same offline as connected (Noah: "the local logstore should feed analytics even while
    offline")."""
    from tests.unit.local.logwriter import envelope

    make_bundle(home, name="street")
    # 25 seconds of frames: 3 a second, the last 10 seconds also seeing a bus
    frames = []
    for i in range(75):
        anns = [
            {
                "id": f"c{i}",
                "name": "car",
                "type": "bbox",
                "bounding_box": {"x": 1, "y": 1, "w": 2, "h": 2},
            },
            {
                "id": f"d{i}",
                "name": "car",
                "type": "bbox",
                "bounding_box": {"x": 3, "y": 3, "w": 2, "h": 2},
            },
        ]
        if i >= 45:
            anns.append(
                {
                    "id": f"e{i}",
                    "name": "bus",
                    "type": "bbox",
                    "bounding_box": {"x": 5, "y": 5, "w": 2, "h": 2},
                }
            )
        second = i // 3
        frames.append(
            frame_record(i, f"2026-11-29T16:00:{second:02d}.{(i % 3) * 300:03d}Z", annotations=anns)
        )
    write_run(
        home,
        "run-1",
        [(envelope("frames", 1, frames, run="run-1"), "2026-11-29T16:00:26.000Z")],
        summary={
            "frames": 75,
            "seconds": 25.0,
            "results_per_second": 3.0,
            "latency_ms": {"p50": 12.5, "p99": 30.1},
        },
    )
    home.set_mode("offline")
    found = call(hub, "GET", "/api/local/bundles/deployment/street/analytics").json()
    assert (found["run"], found["runs"], found["frames"], found["detections"]) == (
        "run-1",
        1,
        75,
        180,
    )
    assert found["classes"] == [
        {"name": "car", "detections": 150, "frames": 75},
        {"name": "bus", "detections": 30, "frames": 30},
    ]
    assert found["results_per_second"] == 3.0 and found["latency_ms"] == {"p50": 12.5, "p99": 30.1}
    assert found["bucket_s"] == 1 and len(found["series"]) == 25
    assert found["series"][0] == {
        "t": "2026-11-29T16:00:00Z",
        "frames": 3,
        "detections": 6,
        "by_class": {"car": 6},
        "tracks": 0,
        "most_detections": 2,
        "confidence": None,
        "least_confidence": None,
    }
    assert found["series"][-1]["by_class"] == {"car": 6, "bus": 3}
    named = call(hub, "GET", "/api/local/bundles/deployment/street/analytics?run=run-1").json()
    assert named["run"] == "run-1"
    assert call(hub, "GET", "/api/local/bundles/deployment/street/analytics?run=nope").status == 404


def test_explore_finds_public_models_and_the_organizations_own_and_adds_one_once(
    platform_hub: Hub, home: LocalHome, httpx_mock: HTTPXMock, fake_engine: Path
) -> None:
    """Explore searches every public model and the organization's own. A public one is added in one job: the organization's
    copy of it, made once however often it is added, and named as it is there."""
    import re as _re

    from tests.unit.local.test_pull import ARTIFACT_URL, BASE, PROGRAM, _answer

    def public(model_id: str, name: str) -> dict[str, Any]:
        return {
            "id": model_id,
            "name": name,
            "slug": name.lower().replace(" ", "-"),
            "organization": {"id": "o-2", "name": "Acme Vision", "slug": "acme-vision"},
            "model_type": "object_detection",
            "architecture": "RF-DETR Nano",
            "class_mapping": {"classes": ["car", "bus"]},
            "metrics": {"mAP": 0.41, "note": "not a number"},
        }

    counter, signs = public("pm-1", "Traffic counter"), public("pm-2", "Traffic signs")
    pose = {"traffic officer": {"nodes": [{"name": "nose"}, {"name": "neck"}], "edges": [[0, 1]]}}
    own = [
        {**_model_row("m-1", "Traffic lights"), "class_mapping": {"classes": ["red", "green"]}},
        {**_model_row("m-2", "Street detector"), "class_mapping": {"classes": ["traffic cone"]}},
        _model_row("m-3", "Parking"),
        {**_model_row("m-4", "Traffic, training"), "status": "training"},
        {**_model_row("m-5", "Signs of ours"), "forked_from_model_id": "pm-2"},
        {
            **_model_row("m-6", "Yard"),
            "model_type": "keypoint_detection",
            "class_mapping": {"classes": ["nose", "neck"]},
            "training_config": {"epochs": 8, "keypoint_templates": pose},
        },
    ]
    mine = _re.compile(r".*/api/v1/developer/models/\?.*")
    httpx_mock.add_response(
        method="GET", url=mine, json={"data": own, "total": 6}, is_reusable=True
    )
    httpx_mock.add_response(
        method="GET",
        url=_re.compile(r".*/api/v1/developer/public/models\?.*search=traffic.*"),
        json={"data": [counter, signs], "total": 2},
        is_reusable=True,
    )
    rows = call(platform_hub, "GET", "/api/local/registry/explore?q=traffic").json()["data"]
    assert [(r["type"], r["name"], r["organization"]) for r in rows] == [
        ("public_model", "Traffic counter", "Acme Vision"),
        ("public_model", "Traffic signs", "Acme Vision"),
        ("model", "Traffic lights", None),
        ("model", "Street detector", None),  # by a class it finds
        ("model", "Yard", None),  # by the pose it finds, which is none of its classes
    ], "one not ready is not offered, and a copy of a public one is that one"
    assert rows[0] == {
        "type": "public_model",
        "id": "pm-1",
        "name": "Traffic counter",
        "ref": "acme-vision/traffic-counter",
        "organization": "Acme Vision",
        "model_type": "object_detection",
        "architecture": "RF-DETR Nano",
        "classes": ["car", "bus"],
        "keypoint_templates": None,
        "metrics": {"mAP": 0.41},
        "created_at": None,
        "copy": None,
        "local": None,
    }
    assert rows[1]["copy"] == "Signs of ours"
    assert (rows[4]["classes"], rows[4]["keypoint_templates"]) == (["nose", "neck"], pose)
    # added: the organization has no copy yet, so one is made
    one = f"{BASE}/api/v1/developer/public/models/acme-vision/traffic-counter"
    httpx_mock.add_response(method="GET", url=one, json={"data": counter}, is_reusable=True)
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/models/acme-vision/traffic-counter/fork",
        json={"data": _model_row("m-9", "Traffic counter (2)")},
    )
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/models/Traffic%20counter%20%282%29/local",
        json=_answer(
            name="Traffic counter (2)",
            source={"type": "model", "id": "m-9", "name": "Traffic counter (2)"},
            model_id="m-9",
        ),
        is_reusable=True,
    )
    httpx_mock.add_response(method="GET", url=ARTIFACT_URL, content=PROGRAM)
    body = {"type": "public_model", "ref": "acme-vision/traffic-counter"}
    started = call(platform_hub, "POST", "/api/local/models", body=body)
    assert started.status == 202
    done = _wait_job(platform_hub, started.json()["id"])
    assert done["state"] == "done", done
    assert done["bundle"]["source"]["id"] == "m-9", (
        "the organization's copy, never the public model itself"
    )
    # and again: the copy it has now, and the row says the model is here
    own.append({**_model_row("m-9", "Traffic counter (2)"), "forked_from_model_id": "pm-1"})
    httpx_mock.reset()
    httpx_mock.add_response(
        method="GET", url=mine, json={"data": own, "total": 6}, is_reusable=True
    )
    httpx_mock.add_response(
        method="GET",
        url=_re.compile(r".*/api/v1/developer/public/models\?.*search=traffic.*"),
        json={"data": [counter, signs], "total": 2},
    )
    rows = call(platform_hub, "GET", "/api/local/registry/explore?q=traffic").json()["data"]
    assert (rows[0]["copy"], rows[0]["local"]) == ("Traffic counter (2)", "Traffic counter (2)")
    httpx_mock.add_response(method="GET", url=one, json={"data": counter})
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/models/Traffic%20counter%20%282%29/local",
        json=_answer(
            name="Traffic counter (2)",
            source={"type": "model", "id": "m-9", "name": "Traffic counter (2)"},
            model_id="m-9",
        ),
    )
    again = _wait_job(
        platform_hub, call(platform_hub, "POST", "/api/local/models", body=body).json()["id"]
    )
    assert again["state"] == "done", again
    assert not [r for r in httpx_mock.get_requests() if r.url.path.endswith("/fork")]
    assert [b.name for b in home.bundles("model")] == ["Traffic counter (2)"], "one model, once"
    for bad in ({"type": "public_model", "ref": "nope"}, {"type": "deployment", "ref": "x"}, {}):
        assert call(platform_hub, "POST", "/api/local/models", body=bad).status == 400, bad


# ------------------------------------------------------------------------------------------- the hub's memory, bounded


def _one_batch_run(home: LocalHome, run: str, *, ended: bool = True) -> Path:
    return write_run(
        home,
        run,
        [
            (
                envelope("frames", 1, [frame_record(1, "2026-11-29T16:00:01Z")], run=run),
                "2026-11-29T16:00:02.000Z",
            )
        ],
        summary={"run": run, "started_at": "2026-11-29T16:00:00Z"} if ended else None,
    )


def test_the_hub_keeps_a_few_runs_logs_never_every_run_it_was_asked_for(
    hub: Hub, home: LocalHome, bundle: Path
) -> None:
    """Each run whose log a page reads is kept between requests (its batch index, its summary so far) - the
    RUNS_KEPT asked for last, so a hub that runs for weeks holds a few runs' logs, never all it was ever asked for."""
    import gc

    from pictograph.local import RunFolder

    runs = [f"17959680{n:02d}-aaaaaaaa" for n in range(hub_module.RUNS_KEPT + 8)]
    for run in runs:
        _one_batch_run(home, run)
    for run in runs:
        for route in ("logs/summary", "logs", "analytics"):
            answer = call(hub, "GET", f"/api/local/bundles/deployment/street/{route}?run={run}")
            assert answer.status == 200 and answer.json()["run"] == run, (route, answer.body)
    gc.collect()
    # type(), never isinstance(): isinstance reads each object's __class__, and a deprecated module attribute among
    # every object of the process (torch.distributed.reduce_op, once torch is imported) warns when it is read
    held = {str(o.path) for o in gc.get_objects() if type(o) is RunFolder}
    assert len(held) <= hub_module.RUNS_KEPT, f"{len(held)} runs' logs held"
    # the newest asked for are the ones kept: asked again, each answers from what it read
    again = call(hub, "GET", f"/api/local/bundles/deployment/street/logs/summary?run={runs[-1]}")
    assert again.json()["streams"]["frames"]["count"] == 1


def test_a_runs_summary_keeps_counts_never_its_frames_latencies(
    hub: Hub, home: LocalHome, bundle: Path
) -> None:
    """A summary kept between requests holds counts and the engines' latency histogram: 12,000 frames leave tens of
    kilobytes, never a value a frame (each batch's share of every latency, kept, was 2.7 GB for a week)."""
    import tracemalloc

    run = "1795968000-aaaaaaaa"
    batches = []
    for seq in range(1, 401):
        frames = [
            frame_record(
                seq * 30 + k, f"2026-11-29T16:{(seq // 60) % 60:02d}:{seq % 60:02d}.{k:03d}Z"
            )
            for k in range(30)
        ]
        batches.append((envelope("frames", seq, frames, run=run), "2026-11-29T17:00:00.000Z"))
    write_run(home, run, batches, summary={"run": run})
    folder = hub.folder("deployment", "street", run)
    folder.batches()  # its batch index, which a page of its log reads by, read first
    tracemalloc.start()
    try:
        summary = hub.summary(folder)
        kept = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert summary["latency"]["frames"] == 12000
    assert kept < 128 << 10, f"the summary keeps {kept} bytes"


def test_a_running_runs_row_reads_only_the_index_lines_written_since(
    hub: Hub, home: LocalHome, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runs route counts a running run's log from its batch index, kept between requests: each GET reads the lines
    written since the last (a week's index is a million lines, read again on each GET before)."""
    from pictograph.local import _logfiles
    from tests.unit.local.logwriter import RunWriter

    parsed: list[int] = []
    real = _logfiles._entry

    def counting(raw: Any, line: int, names: Any = None) -> Any:
        parsed.append(line)
        return real(raw, line, names)

    monkeypatch.setattr(_logfiles, "_entry", counting)
    run = "1795968100-bbbbbbbb"
    writer = RunWriter(home.logs_dir("deployment", "street") / run)

    def add(first: int, n: int) -> None:
        for seq in range(first, first + n):
            writer.append(
                envelope(
                    "frames", seq, [frame_record(seq, f"2026-11-29T17:00:{seq % 60:02d}Z")], run=run
                ),
                f"2026-11-29T17:01:{seq % 60:02d}.000Z",
            )

    add(1, 40)
    row = call(hub, "GET", "/api/local/bundles/deployment/street/runs").json()["data"][0]
    assert row["state"] == "running" and row["frames"] == 40 and len(parsed) == 40
    add(41, 5)
    row = call(hub, "GET", "/api/local/bundles/deployment/street/runs").json()["data"][0]
    assert row["frames"] == 45 and row["log"]["batches"] == {"frames": 45}
    assert len(parsed) == 45, "only the five lines written since"
    assert row["log"]["records"] == {"frames": 45} and row["log"]["segments"] == [
        "frames-000001.json.gz"
    ]


def test_a_sessions_runs_beginnings_are_its_newest(
    hub: Hub, home: LocalHome, fake_engine: Path, bundle: Path
) -> None:
    """A camera that drops begins a run each time, for weeks: a session keeps the beginning of its newest
    BEGUN_KEPT runs, the newest last, never one a run."""
    assert call(hub, "POST", "/api/local/bundles/deployment/street/session").status == 200
    session = hub.sessions.get("deployment", "street")
    assert session is not None
    try:
        for n in range(hub_module.BEGUN_KEPT + 50):
            session._on_line(
                {"type": "run", "state": "opening", "run": f"r{n}", "source": "camera"}
            )
        assert len(session.begun) == hub_module.BEGUN_KEPT
        assert (
            next(iter(session.begun)) == "r50" and f"r{hub_module.BEGUN_KEPT + 49}" in session.begun
        )
    finally:
        call(hub, "DELETE", "/api/local/bundles/deployment/street/session")


def test_the_hub_keeps_its_newest_finished_pulls_and_every_pull_still_going(
    home: LocalHome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hub open for weeks answers its JOBS_KEPT newest finished pulls - those that ended last, so a pull its page
    follows is there when it ends - and every pull still going, however old."""
    import threading

    from pictograph.local import LocalNotFoundError

    monkeypatch.delenv("PICTOGRAPH_LOCAL_MODE", raising=False)
    released = threading.Event()

    class Deployments:
        def local_bundle(self, ref: str, **_kw: Any) -> Any:
            if ref == "slow":
                released.wait(15)
            raise LocalNotFoundError(f"There is no deployment {ref}.")

    class Platform:
        deployments = Deployments()

    def until(hub: Hub, done: Any) -> list[dict[str, Any]]:
        deadline = time.time() + 60
        while time.time() < deadline:
            jobs = hub.jobs.all()
            if done(jobs):
                return jobs
            time.sleep(0.02)
        raise AssertionError(f"the pulls did not end: {len(hub.jobs.all())} listed")

    with Hub(home, port=0, client=lambda: Platform()) as hub:  # type: ignore[arg-type, return-value]
        start = {"model": False, "name": None, "accelerator": "silicon", "precision": None}
        slow = hub.jobs.start("deployment", "slow", **start)
        for n in range(hub_module.JOBS_KEPT + 20):
            hub.jobs.start("deployment", f"gone-{n}", **start)
        jobs = until(
            hub, lambda js: [j["id"] for j in js if j["state"] != "failed"] == [slow["id"]]
        )
        assert sum(j["state"] == "failed" for j in jobs) == hub_module.JOBS_KEPT, (
            "120 ended: 100 kept"
        )
        released.set()  # the oldest pull ends last: it is the newest finished, kept for its page
        until(hub, lambda js: all(j["state"] == "failed" for j in js))
        assert hub.jobs.get(slow["id"])["error"] == "There is no deployment slow."
        assert len(hub.jobs.all()) == hub_module.JOBS_KEPT


def test_a_pull_waiting_for_its_program_asks_nothing_more_once_switched_offline(
    platform_hub: Hub, home: LocalHome, httpx_mock: HTTPXMock
) -> None:
    """The platform builds the program (409 with Retry-After) and the person switches the device offline: the pull
    never asks again, and fails saying it is offline."""
    from tests.unit.local.test_pull import BASE

    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/models/street-detector/local",
        status_code=409,
        headers={"Retry-After": "1"},
        json={"error": {"code": "model_preparing", "message": "Building its program."}},
    )
    started = call(
        platform_hub,
        "POST",
        "/api/local/models",
        body={"type": "model", "ref": "street-detector", "name": "street"},
    ).json()
    deadline = time.time() + 60
    while call(platform_hub, "GET", f"/api/local/jobs/{started['id']}").json()["message"] is None:
        assert time.time() < deadline, "the pull never waited"
        time.sleep(0.02)
    home.set_mode("offline")  # while it waits out the Retry-After
    done = _wait_job(platform_hub, started["id"])
    assert done["state"] == "failed" and "offline" in done["error"], done
    assert len(httpx_mock.get_requests()) == 1, "nothing asked after the switch"


def test_an_explore_model_pulled_as_the_device_goes_offline_is_never_forked(
    home: LocalHome, httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pictograph import Client
    from tests.unit.local.test_pull import BASE

    monkeypatch.delenv("PICTOGRAPH_LOCAL_MODE", raising=False)

    def client() -> Client:
        home.set_mode("offline")  # switched offline the moment the pull began
        return Client(api_key="pk_live_test", base_url=BASE, max_retries=0)

    with Hub(home, port=0, client=client) as hub:
        started = call(
            hub,
            "POST",
            "/api/local/models",
            body={"type": "public_model", "ref": "acme-vision/traffic-counter"},
        )
        assert started.status == 202
        done = _wait_job(hub, started.json()["id"])
    assert done["state"] == "failed" and "offline" in done["error"], done
    assert not httpx_mock.get_requests(), "the fork was never asked for"


def test_a_settings_file_an_editor_left_broken_never_blocks_the_page(
    hub: Hub, home: LocalHome
) -> None:
    """A trailing comma left by an editor: the page still reads the bundle (its settings the defaults) and its
    Configuration's save writes a whole file again; a value no engine takes is refused in words until it is set."""
    folder = make_bundle(home, name="street")
    (folder / "settings.json").write_text('{"confidence": 0.5,}')
    detail = call(hub, "GET", "/api/local/bundles/deployment/street")
    assert detail.status == 200 and detail.json()["settings"]["confidence"] is None
    saved = call(
        hub, "PATCH", "/api/local/bundles/deployment/street", body={"settings": {"confidence": 0.4}}
    )
    assert saved.status == 200 and saved.json()["settings"]["confidence"] == 0.4
    assert json.loads((folder / "settings.json").read_text())["confidence"] == 0.4
    (folder / "settings.json").write_text('{"max_rate": "fast"}')
    refused = call(
        hub, "PATCH", "/api/local/bundles/deployment/street", body={"settings": {"confidence": 0.6}}
    )
    assert refused.status == 400 and refused.json()["code"] == "invalid_settings"
    assert "max_rate is 'fast'" in refused.json()["detail"]
    assert json.loads((folder / "settings.json").read_text()) == {"max_rate": "fast"}
    fixed = call(
        hub, "PATCH", "/api/local/bundles/deployment/street", body={"settings": {"max_rate": 12}}
    )
    assert fixed.status == 200 and fixed.json()["settings"]["max_rate"] == 12.0
