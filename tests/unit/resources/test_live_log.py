"""The Live log in the SDK and the CLI: ``client.deployments.logs`` / ``client.workflows.logs`` and
``pictograph deployments logs`` / ``pictograph workflows logs``.

The answers are recorded in the API's exact page shape (``records``, ``next_cursor``, the window it resolved,
``frames_logged``), each record in the one record shape, with annotations as the log's engines write them (a box's
track, a keypoint's ``instance_id``, a segmentation polygon's bounding box, a classifier's tags). The CLI tests drive
a real ``Client`` over the same recorded answers - never a mocked SDK.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from pictograph import Client
from pictograph.exceptions import ApiError, ForbiddenError, NotFoundError
from pictograph.models.annotation import BBoxAnnotation, KeypointAnnotation, PolygonAnnotation
from pictograph.models.live_log import LogRecord
from pictograph.models.webhook import WebhookEndpoint, WebhookFilters
from pictograph.resources._live_log import FIRST_PAGE_SIZE, PAGE_SIZE

if TYPE_CHECKING:
    from pytest_httpx import HTTPXMock

BASE = "https://api.test.local"
KEY = "pk_live_test"
DEP_LOGS = f"{BASE}/api/v1/developer/deployments/loading-dock/logs"
WF_LOGS = f"{BASE}/api/v1/developer/workflows/crosswalk/logs"
STREAM = "0123456789abcdef"
API_DEP = re.compile(re.escape(DEP_LOGS) + r"(\?.*)?$")
API_WF = re.compile(re.escape(WF_LOGS) + r"(\?.*)?$")
STORAGE = "https://storage.example.com/bucket/org/prt/sessions/s-1/cam/passive-1/ev-1/a.jpg?X-Goog-Signature=abc"


def _record(kind: str, index: int, **over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "cursor": f"cursor-{kind}-{index}",
        "kind": kind,
        "time": f"2026-11-20T18:22:{10 + index:02d}.099326Z",
        "logged_at": f"2026-11-20T18:22:{10 + index:02d}.403007Z",
        "deployment": "loading-dock",
        "workflow": None,
        "session": STREAM,
        "run": STREAM,
        "seq": 48,
        "index": index,
        "source": {"device": "edge", "kind": "stream", "name": STREAM},
        "model": {
            "name": "Street detector",
            "task": "object_detection",
            "version": 3,
            "precision": "fp16",
        },
        "frame": {
            "number": 380 + index,
            "width": 1280,
            "height": 720,
            "media_time": 51.9,
            "latency_ms": 148.4,
        },
        "annotations": [],
        "tags": [],
        "event": None,
        "capture": None,
        "stats": None,
        "status": None,
        "gap": None,
    }
    base.update(over)
    return base


BOX = {
    "attributes": {"track_id": "248"},
    "bounding_box": {"h": 132.1, "w": 186.72, "x": 1.41, "y": 585.04},
    "confidence": 0.9053,
    "id": "4870f649-826d-4913-b9db-6915276ded50",
    "name": "car",
    "type": "bbox",
}
JOINT = {
    "confidence": 0.585,
    "id": "ec56c8ba-35e7-48a6-8574-3bb4318d4b12",
    "instance_id": 1,
    "keypoint": {"x": 130.86, "y": 576.87},
    "name": "left_eye",
    "type": "keypoint",
}
REGION = {
    "bounding_box": {"h": 2, "w": 2, "x": 898, "y": 348},
    "confidence": 0.5171,
    "id": "6bb47130-360a-44bf-bc23-f8fda36e07d4",
    "name": "bottle",
    "polygon": {"paths": [[{"x": 898, "y": 348}, {"x": 898, "y": 349}, {"x": 899, "y": 349}]]},
    "type": "polygon",
}

PAGE_1 = {
    "deployment": "loading-dock",
    "records": [
        _record("frame", 0, annotations=[BOX, JOINT, REGION]),
        _record(
            "capture",
            1,
            annotations=[BOX],
            capture={
                "file": "a.jpg",
                "url": STORAGE,
                "trigger": "passive-a7f1d7bc",
                "event": "ev-1",
                "image": None,
                "dataset": None,
                "directory": None,
            },
        ),
    ],
    "next_cursor": "cursor-capture-1",
    "since": "2026-11-20T17:22:00.000000Z",
    "until": "2026-11-20T18:22:00.000000Z",
    "frames_logged": True,
}
PAGE_2 = {
    "deployment": "loading-dock",
    "records": [
        _record(
            "stats",
            2,
            model=None,
            frame=None,
            stats={
                "frames": 375,
                "inferred": 375,
                "detections": 2979,
                "events": 0,
                "fps": 10.0,
                "media_time": 50.9,
                "latency_ms": {
                    "total": {"p50": 116.0, "p90": 162.0, "p99": 234.8, "max": 331.9, "n": 375}
                },
                "measures": None,
            },
        ),
        _record(
            "frame",
            3,
            model={
                "name": "PG-COCO-ResNet50",
                "task": "classification",
                "version": None,
                "precision": "fp16",
            },
            tags=[{"name": "bus", "confidence": 0.9731}],
        ),
        _record(
            "status",
            4,
            frame={
                "number": 9,
                "width": None,
                "height": None,
                "media_time": 1.5,
                "latency_ms": None,
            },
            status={"state": "ended", "reason": None},
        ),
    ],
    "next_cursor": None,
    "since": "2026-11-20T17:22:00.000000Z",
    "until": "2026-11-20T18:22:00.000000Z",
    "frames_logged": True,
}


@pytest.fixture
def client() -> Any:
    c = Client(api_key=KEY, base_url=BASE, max_retries=0)
    yield c
    c.close()


def _params(request: Any) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for k, v in request.url.params.multi_items():
        out.setdefault(k, []).append(v)
    return out


# ------------------------------------------------------------------------------------------------------- reading


def test_logs_reads_every_page_for_you_over_the_window_the_first_page_resolved(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    httpx_mock.add_response(url=API_DEP, json=PAGE_1)
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    records = list(
        client.deployments.logs(
            "loading-dock",
            since="1h",
            kinds=["frame", "capture", "stats", "status"],
            classes=["car"],
            min_confidence=0.5,
            session=STREAM,
            every=2,
        )
    )
    assert [r.kind for r in records] == ["frame", "capture", "stats", "frame", "status"]
    first, second = httpx_mock.get_requests()
    assert str(first.url).split("?")[0] == DEP_LOGS
    assert _params(first) == {
        "limit": [str(FIRST_PAGE_SIZE)],
        "since": ["1h"],
        "kinds": ["frame", "capture", "stats", "status"],
        "classes": ["car"],
        "min_confidence": ["0.5"],
        "session": [STREAM],
        "every": ["2"],
    }
    p2 = _params(second)
    assert p2["cursor"] == ["cursor-capture-1"]
    # A small first page (the first records at once), then the API's largest (the fewest reads after it).
    assert p2["limit"] == [str(PAGE_SIZE)] and FIRST_PAGE_SIZE < PAGE_SIZE == 1000
    # The relative `since` the first page resolved is the one every later page reads: the window never drifts.
    assert p2["since"] == ["2026-11-20T17:22:00Z"] and p2["until"] == ["2026-11-20T18:22:00Z"]
    assert first.headers["x-api-key"] == KEY


def test_a_record_carries_the_sdks_own_annotation_types_and_every_kinds_fields(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    httpx_mock.add_response(url=API_DEP, json=PAGE_1)
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    frame, capture, stats, tagged, status = client.deployments.logs("loading-dock")
    assert isinstance(frame, LogRecord)
    box, joint, region = frame.annotations
    assert isinstance(box, BBoxAnnotation) and box.name == "car" and box.confidence == 0.9053
    assert isinstance(joint, KeypointAnnotation) and joint.instance_id == 1
    assert isinstance(region, PolygonAnnotation) and region.bounding_box is not None
    assert frame.time == datetime(2026, 11, 20, 18, 22, 10, 99326, tzinfo=timezone.utc)
    assert frame.model is not None and frame.model.version == 3 and frame.model.precision == "fp16"
    assert frame.frame is not None and (frame.frame.width, frame.frame.number) == (1280, 380)
    assert frame.source is not None and frame.source.device == "edge"
    assert capture.capture is not None and capture.capture.url == STORAGE
    assert (
        stats.stats is not None and stats.stats.fps == 10.0 and stats.stats.latency_ms is not None
    )
    assert stats.stats.latency_ms["total"]["p50"] == 116.0
    assert [t.name for t in tagged.tags] == ["bus"] and tagged.annotations == []
    assert status.status is not None and status.status.state == "ended"


def test_a_workflows_log_is_read_by_its_name(httpx_mock: HTTPXMock, client: Any) -> None:
    httpx_mock.add_response(url=API_WF, json={**PAGE_2, "workflow": "crosswalk"})
    assert len(list(client.workflows.logs("crosswalk", kinds=["event"], since="10m"))) == 3
    (request,) = httpx_mock.get_requests()
    assert str(request.url).split("?")[0] == WF_LOGS


def test_a_name_is_escaped_into_its_path(httpx_mock: HTTPXMock, client: Any) -> None:
    httpx_mock.add_response(json=PAGE_2)
    list(client.deployments.logs("dock / north"))
    (request,) = httpx_mock.get_requests()
    assert request.url.raw_path.startswith(b"/api/v1/developer/deployments/dock%20%2F%20north/logs")


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"kinds": ["frames"]}, "kinds are frame, event, capture, stats, status"),
        ({"min_confidence": 1.5}, "min_confidence is from 0 to 1"),
        ({"every": 0}, "every is a whole number"),
        ({"since": "yesterday"}, "since is `now`, a duration ago"),
        ({"until": ""}, "until is `now`"),
        ({"classes": [""]}, "classes is a list of names"),
        ({"session": "  "}, "session is a stream's id"),
    ],
)
def test_an_argument_that_cannot_be_read_is_refused_when_called_before_any_request(
    httpx_mock: HTTPXMock, client: Any, kwargs: dict[str, Any], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        client.deployments.logs("loading-dock", **kwargs)  # never iterated: the call itself refuses
    assert httpx_mock.get_requests() == []


# ------------------------------------------------------------------------------------------------------- live

#: A live connection's event stream exactly as the API's server writes it (recorded from it, plain and gzipped): three
#: frames, an event and its two captures, a stats line, a gap, two positions (an id alone) and the connection's own
#: end.
RECORDED_SSE = (Path(__file__).resolve().parents[2] / "data" / "live_log_sse.txt").read_bytes()
RECORDED_SSE_GZ = (
    Path(__file__).resolve().parents[2] / "data" / "live_log_sse.txt.gz"
).read_bytes()
SSE = {"content-type": "text/event-stream; charset=utf-8"}


def _sse(*events: str) -> bytes:
    return "".join(events).encode()


def _ev(record: dict[str, Any]) -> str:
    return f"id: {record['cursor']}\nevent: {record['kind']}\ndata: {json.dumps(record)}\n\n"


def _take(it: Any, n: int) -> list[LogRecord]:
    out = []
    for record in it:
        out.append(record)
        if len(out) == n:
            break
    return out


def test_a_live_connection_gives_every_record_of_the_recorded_stream_as_the_server_wrote_it(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    httpx_mock.add_response(url=API_DEP, content=RECORDED_SSE, headers=SSE)
    got = _take(client.deployments.logs("loading-dock", live=True), 8)
    assert [r.kind for r in got] == [
        "frame",
        "frame",
        "event",
        "capture",
        "capture",
        "stats",
        "gap",
        "frame",
    ]
    assert [a.name for a in got[0].annotations] == ["car", "person"]
    assert isinstance(got[0].annotations[0], BBoxAnnotation)
    assert got[0].model is not None and got[0].model.version == 3
    assert got[3].capture is not None and got[3].capture.url and got[3].capture.file == "a.jpg"
    assert got[5].stats is not None and got[5].stats.fps == 30.0
    gap = got[6]
    assert gap.gap is not None and gap.gap.missed == 30 and gap.gap.backfill
    req = httpx_mock.get_requests()[0]
    assert _params(req) == {"live": ["true"]}, "no page size: a live connection is not paged"
    assert req.headers["accept"] == "text/event-stream"
    assert "last-event-id" not in req.headers
    assert re.fullmatch(r"[0-9a-f]{32}", req.headers["x-pictograph-live-connection"])


def test_a_gzipped_live_connection_reads_the_same() -> None:
    """The server gzips a live connection for a client that takes it (httpx asks for it): each write flushed whole.
    On the SDK's own transport, over an httpx mock that sends the recorded gzipped bytes as the server wrote them."""
    import httpx

    from pictograph._http.transport import Transport
    from pictograph._internal.config import ClientConfig
    from pictograph.resources.deployments import Deployments

    asked: list[httpx.Request] = []

    def server(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(
            200, content=RECORDED_SSE_GZ, headers={**SSE, "content-encoding": "gzip"}
        )

    config = ClientConfig(api_key=KEY, base_url=BASE, timeout=10.0, max_retries=0)  # type: ignore[arg-type]
    http = httpx.Client(base_url=BASE, transport=httpx.MockTransport(server))
    got = _take(
        Deployments(Transport(config, api_key=KEY, client=http)).logs("loading-dock", live=True), 8
    )
    assert [r.kind for r in got][-2:] == ["gap", "frame"] and len(got) == 8
    assert "gzip" in asked[0].headers["accept-encoding"]
    http.close()


def test_an_ended_connection_is_opened_again_from_its_last_event_nothing_lost_or_twice(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    first = _record("frame", 0, cursor="live-0")
    second = _record("frame", 1, cursor="live-1")
    third = _record("frame", 2, cursor="live-2")
    # The server ends the connection (as it does every few minutes) after a record and where it stands.
    httpx_mock.add_response(
        url=API_DEP,
        content=_sse(_ev(first), _ev(second), "id: stood-at-1\n\n", ": reconnect\n\n"),
        headers=SSE,
    )
    httpx_mock.add_response(url=API_DEP, content=_sse(_ev(third)), headers=SSE)
    got = _take(client.deployments.logs("loading-dock", live=True, kinds=["frame"]), 3)
    assert [r.cursor for r in got] == ["live-0", "live-1", "live-2"]
    one, two = httpx_mock.get_requests()
    assert "last-event-id" not in one.headers
    assert two.headers["last-event-id"] == "stood-at-1", "where it stood, so it never reads again"
    assert (
        one.headers["x-pictograph-live-connection"] == two.headers["x-pictograph-live-connection"]
    ), "one connection under the plan's cap, however often it is opened"
    assert _params(two) == {"live": ["true"], "kinds": ["frame"]}


def test_a_dropped_connection_and_a_refusal_to_retry_are_waited_out_then_opened_again(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    import httpx

    from pictograph.resources import _live_log

    httpx_mock.add_response(
        url=API_DEP, content=_sse(_ev(_record("frame", 0, cursor="c0"))), headers=SSE
    )
    httpx_mock.add_exception(httpx.ReadTimeout("quiet past its keepalives"), url=API_DEP)
    httpx_mock.add_response(
        url=API_DEP,
        status_code=503,
        headers={"retry-after": "5"},
        json={"detail": {"error": "live_unavailable", "message": "try again"}},
    )
    httpx_mock.add_response(
        url=API_DEP, content=_sse(_ev(_record("frame", 1, cursor="c1"))), headers=SSE
    )
    with patch.object(_live_log.time, "sleep") as slept:
        got = _take(client.deployments.logs("loading-dock", live=True), 2)
    assert [r.cursor for r in got] == ["c0", "c1"]
    assert [c.args[0] for c in slept.call_args_list] == list(_live_log.RECONNECT_DELAYS[:2])
    assert all(r.headers.get("last-event-id") == "c0" for r in httpx_mock.get_requests()[1:])


def test_a_live_connection_the_api_refuses_is_raised_never_retried(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    httpx_mock.add_response(
        url=API_WF,
        status_code=403,
        json={  # the API's own error envelope (utils/errors.py)
            "error": {
                "code": "live_connection_limit",
                "message": "Your Core plan allows 3 live connections at once, and 3 are open. Close one, "
                "or upgrade to Pro for 10.",
            },
            "detail": {"error": "live_connection_limit", "max_live_connections": 3},
        },
    )
    with pytest.raises(ForbiddenError) as e:
        next(iter(client.workflows.logs("crosswalk", live=True)))
    assert e.value.code == "live_connection_limit" and "upgrade to Pro" in str(e.value)
    assert len(httpx_mock.get_requests()) == 1


def test_an_error_event_ends_the_connection_with_the_apis_error(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    httpx_mock.add_response(
        url=API_DEP,
        content=_sse(
            'event: error\ndata: {"error":"log_range_too_large","message":"This window reads more"}\n\n'
        ),
        headers=SSE,
    )
    with pytest.raises(ApiError) as e:
        next(iter(client.deployments.logs("loading-dock", live=True, since="400d")))
    assert e.value.code == "log_range_too_large" and str(e.value).startswith(
        "This window reads more"
    )
    assert _params(httpx_mock.get_requests()[0]) == {"live": ["true"], "since": ["400d"]}


def test_live_with_until_is_refused_before_any_request(httpx_mock: HTTPXMock, client: Any) -> None:
    with pytest.raises(ValueError, match="A live connection has no end"):
        client.workflows.logs("crosswalk", live=True, until="now")
    assert httpx_mock.get_requests() == []


def test_an_event_of_an_id_alone_is_a_position_only_when_asked_for() -> None:
    from pictograph._http.streaming import parse_sse

    body = [b"id: a\nevent: frame\ndata: {}\n\nid: stood\n\n: keepalive\n\n"]
    assert [(e.id, e.data) for e in parse_sse(iter(body))] == [("a", {})]
    assert [(e.id, e.data) for e in parse_sse(iter(body), positions=True)] == [
        ("a", {}),
        ("stood", None),
    ]


def test_times_are_sent_as_the_api_reads_them(httpx_mock: HTTPXMock, client: Any) -> None:
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    list(
        client.deployments.logs(
            "loading-dock", since=timedelta(minutes=10), until=datetime(2026, 11, 20, 18)
        )
    )
    list(client.deployments.logs("loading-dock", since="2026-11-20T10:00:00-08:00", classes="car"))
    a, b = httpx_mock.get_requests()
    assert _params(a)["since"] == ["600s"] and _params(a)["until"] == ["2026-11-20T18:00:00Z"]
    assert _params(b)["since"] == ["2026-11-20T10:00:00-08:00"] and _params(b)["classes"] == ["car"]


def test_the_apis_refusals_are_typed_at_the_first_record(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    httpx_mock.add_response(status_code=404, json={"detail": "Deployment 'nope' not found"})
    stream = client.deployments.logs("nope")
    with pytest.raises(NotFoundError):
        next(iter(stream))
    httpx_mock.add_response(
        status_code=403, json={"detail": {"error": "frames_not_logged", "message": "paid plans"}}
    )
    with pytest.raises(ForbiddenError):
        list(client.deployments.logs("loading-dock", kinds=["frame"]))


def _cursor(*key: Any) -> str:
    """A cursor as the API writes one (base64url JSON, unpadded): a history one seven elements, a live one eight."""
    import base64

    return (
        base64.urlsafe_b64encode(json.dumps(list(key), separators=(",", ":")).encode())
        .decode()
        .rstrip("=")
    )


def test_a_read_resumes_at_a_cursor_a_gaps_backfill_among_them(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    """``cursor=``: after a record's cursor, or from a gap's backfill up to its time - what the gap stood for."""
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    backfill = _cursor("2026-11-20T18:22:04.000000Z", "", "", "events", 0, 0, 1000000)
    list(client.deployments.logs("loading-dock", cursor=backfill, until="2026-11-20T18:31:00Z"))
    (req,) = httpx_mock.get_requests()
    assert _params(req)["cursor"] == [backfill] and _params(req)["until"] == [
        "2026-11-20T18:31:00Z"
    ]
    with pytest.raises(ValueError, match="cursor"):
        client.workflows.logs("crosswalk", cursor="  ")


def test_a_records_identity_is_one_wherever_it_was_read() -> None:
    """A history page's cursor (seven elements) and a live connection's (eight: where it arrived) name one record."""
    key = ("2026-11-20T18:22:11.114530Z", "log-1", STREAM, "frames", 48, 2, 0)
    history = LogRecord.model_validate(_record("frame", 2, cursor=_cursor(*key)))
    live = LogRecord.model_validate(_record("frame", 2, cursor=_cursor(*key, "1795219245469-0")))
    assert history.cursor != live.cursor and history.identity == live.identity == key
    assert LogRecord.model_validate(_record("capture", 1, cursor=None)).identity is None
    assert LogRecord.model_validate(_record("frame", 1, cursor="not-ours")).identity == (
        "not-ours",
    )


def test_a_streams_status_and_device_read_as_the_api_writes_them() -> None:
    rec = LogRecord.model_validate(
        _record(
            "status",
            3,
            source={"device": "ios", "kind": "stream", "name": STREAM},
            status={"state": "ended", "reason": "lost"},
            model=None,
            frame=None,
        )
    )
    assert rec.source is not None and rec.source.device == "ios"
    assert rec.status is not None and (rec.status.state, rec.status.reason) == ("ended", "lost")


def test_a_live_connection_past_the_budget_is_refused_never_retried(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    """This month's Live log past the plan's allowance and the compute budget: THE credit gate's 402, raised."""
    from pictograph.exceptions import PaymentRequiredError

    httpx_mock.add_response(
        url=API_DEP,
        status_code=402,
        json={
            "detail": {
                "error": "insufficient_credits",
                "block_reason": "budget_exceeded",
                "message": "raise the Budget in Settings > Usage to open a live connection.",
            }
        },
    )
    with pytest.raises(PaymentRequiredError):
        next(iter(client.deployments.logs("loading-dock", live=True)))
    assert len(httpx_mock.get_requests()) == 1


# ------------------------------------------------------------------------------------------------------- captures


def test_a_capture_downloads_from_its_signed_url_without_the_api_key(
    httpx_mock: HTTPXMock, client: Any, tmp_path: Path
) -> None:
    httpx_mock.add_response(url=API_DEP, json=PAGE_1)
    httpx_mock.add_response(url=STORAGE, content=b"\xff\xd8jpeg")
    capture = next(r for r in client.deployments.logs("loading-dock") if r.kind == "capture")
    assert capture.capture is not None
    saved = capture.capture.download(tmp_path)
    assert saved == tmp_path / "a.jpg" and saved.read_bytes() == b"\xff\xd8jpeg"
    storage_request = httpx_mock.get_requests(url=STORAGE)[0]
    assert "x-api-key" not in storage_request.headers, "a signed URL is its own authorization"
    assert not list(tmp_path.glob("*.part"))


def test_a_capture_saves_to_a_file_path_too_and_a_lapsed_url_says_so(
    httpx_mock: HTTPXMock, client: Any, tmp_path: Path
) -> None:
    httpx_mock.add_response(url=API_DEP, json=PAGE_1)
    capture = next(
        r for r in client.deployments.logs("loading-dock") if r.kind == "capture"
    ).capture
    assert capture is not None
    httpx_mock.add_response(url=STORAGE, content=b"img")
    assert capture.download(tmp_path / "out" / "x.jpg").read_bytes() == b"img"
    httpx_mock.add_response(url=STORAGE, status_code=403, text="<Error>ExpiredToken</Error>")
    with pytest.raises(ApiError, match="lapsed"):
        capture.download(tmp_path / "y.jpg")
    assert not (tmp_path / "y.jpg").exists() and not (tmp_path / "y.jpg.part").exists()


# ------------------------------------------------------------------------------------------------------- webhooks


def test_webhook_filters_are_sent_checked_and_read_back(httpx_mock: HTTPXMock, client: Any) -> None:
    endpoint = {
        "id": "ep-1",
        "organization_id": "org",
        "url": "https://hooks.example.com/dock",
        "event_types": ["deployment.frames"],
        "enabled": True,
        "filters": {
            "deployments": ["loading-dock"],
            "classes": ["forklift"],
            "min_confidence": 0.6,
        },
    }
    httpx_mock.add_response(json={"endpoint": endpoint, "secret": "whsec_x", "message": "m"})
    created = client.webhooks.create(
        "https://hooks.example.com/dock",
        event_types=["deployment.frames"],
        filters={"deployments": ["loading-dock"], "classes": ["forklift"], "min_confidence": 0.6},
    )
    assert isinstance(created.endpoint, WebhookEndpoint)
    assert created.endpoint.filters == WebhookFilters(
        deployments=["loading-dock"], classes=["forklift"], min_confidence=0.6
    )
    body = json.loads(httpx_mock.get_requests()[0].content)
    assert body["filters"] == {
        "deployments": ["loading-dock"],
        "classes": ["forklift"],
        "min_confidence": 0.6,
    }
    for bad, msg in [
        ({"colour": "red"}, "filters take"),
        ({"min_confidence": 2}, "from 0 to 1"),
        ({"every": 0}, "1 or more"),
    ]:
        with pytest.raises(ValueError, match=msg):
            client.webhooks.create("https://hooks.example.com/x", filters=bad)
    assert len(httpx_mock.get_requests()) == 1, "refused before any request"


# ------------------------------------------------------------------------------------------------------- the CLI


@pytest.fixture
def cli(client: Any) -> Any:
    from pictograph.cli.commands import deployments, workflows

    runner = CliRunner()
    with (
        patch.object(deployments, "get_client", return_value=client),
        patch.object(workflows, "get_client", return_value=client),
    ):
        yield runner, deployments.app, workflows.app


def test_the_cli_prints_one_record_a_line_for_jq(httpx_mock: HTTPXMock, cli: Any) -> None:
    runner, dep_app, _ = cli
    httpx_mock.add_response(url=API_DEP, json=PAGE_1)
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    res = runner.invoke(
        dep_app,
        [
            "logs",
            "loading-dock",
            "--json",
            "--kind",
            "frame,capture",
            "--kind",
            "stats",
            "--class",
            "car",
            "--since",
            "2h",
            "--every",
            "3",
        ],
    )
    assert res.exit_code == 0, res.output
    lines = [json.loads(line) for line in res.stdout.splitlines() if line.strip()]
    assert [x["kind"] for x in lines] == ["frame", "capture", "stats", "frame", "status"], (
        "every record"
    )
    assert lines[0]["annotations"][0]["name"] == "car" and lines[0]["cursor"] == "cursor-frame-0"
    p = _params(httpx_mock.get_requests()[0])
    assert (
        p["kinds"] == ["frame", "capture", "stats"] and p["since"] == ["2h"] and p["every"] == ["3"]
    )


def test_the_cli_prints_a_table_by_default_and_stops_at_its_limit(
    httpx_mock: HTTPXMock, cli: Any
) -> None:
    runner, _, wf_app = cli
    httpx_mock.add_response(url=API_WF, json={**PAGE_1, "workflow": "crosswalk"})
    res = runner.invoke(wf_app, ["logs", "crosswalk", "--limit", "2"])
    assert res.exit_code == 0, res.output
    assert "Live log of crosswalk" in res.stdout and "car" in res.stdout and "a.jpg" in res.stdout
    assert "The first 2 records" in res.stdout, "it says where it stopped"
    assert len(httpx_mock.get_requests()) == 1, "two records needed no second page"


def test_the_cli_reads_from_a_cursor_a_gaps_backfill_among_them(
    httpx_mock: HTTPXMock, cli: Any
) -> None:
    runner, dep_app, wf_app = cli
    backfill = _cursor("2026-11-20T18:22:04.000000Z", "", "", "events", 0, 0, 1000000)
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    httpx_mock.add_response(url=API_WF, json={**PAGE_2, "workflow": "crosswalk"})
    for app, name in ((dep_app, "loading-dock"), (wf_app, "crosswalk")):
        res = runner.invoke(
            app, ["logs", name, "--cursor", backfill, "--until", "2026-11-20T18:31:00Z"]
        )
        assert res.exit_code == 0, res.output
    assert [_params(r)["cursor"] for r in httpx_mock.get_requests()] == [[backfill], [backfill]]


def test_the_cli_downloads_each_capture(httpx_mock: HTTPXMock, cli: Any, tmp_path: Path) -> None:
    runner, dep_app, _ = cli
    httpx_mock.add_response(url=API_DEP, json=PAGE_1)
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    httpx_mock.add_response(url=STORAGE, content=b"jpeg-bytes")
    res = runner.invoke(dep_app, ["logs", "loading-dock", "--download", str(tmp_path / "caps")])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "caps" / "a.jpg").read_bytes() == b"jpeg-bytes"


@pytest.mark.parametrize("flag", ["--live", "--follow", "-f"])
def test_the_cli_prints_a_live_connections_records_as_they_arrive_whichever_flag_asks(
    httpx_mock: HTTPXMock, cli: Any, flag: str
) -> None:
    runner, dep_app, _ = cli
    httpx_mock.add_response(url=API_DEP, content=RECORDED_SSE, headers=SSE)
    res = runner.invoke(dep_app, ["logs", "loading-dock", flag, "--limit", "3"])
    assert res.exit_code == 0, res.output
    lines = [line for line in res.output.splitlines() if line.strip()]
    assert lines[0].split() == ["time", "kind", "session", "record"]
    assert [line.split()[2] for line in lines[1:4]] == ["frame", "frame", "event"]
    assert "car, person" in lines[1], "each row as it arrives: what the frame found"
    assert _params(httpx_mock.get_requests()[0]) == {"live": ["true"]}


def test_the_cli_prints_a_live_connection_as_json_lines(httpx_mock: HTTPXMock, cli: Any) -> None:
    runner, dep_app, _ = cli
    httpx_mock.add_response(url=API_DEP, content=RECORDED_SSE, headers=SSE)
    res = runner.invoke(dep_app, ["logs", "loading-dock", "--live", "--json", "--limit", "7"])
    assert res.exit_code == 0, res.output
    kinds = [json.loads(line)["kind"] for line in res.output.splitlines() if line.startswith("{")]
    assert kinds == ["frame", "frame", "event", "capture", "capture", "stats", "gap"]


def test_ctrl_c_ends_a_live_connection_cleanly(
    httpx_mock: HTTPXMock, client: Any, cli: Any
) -> None:
    runner, dep_app, _ = cli
    closed: list[bool] = []

    def records(*_a: Any, **_k: Any) -> Any:
        def gen() -> Any:
            try:
                yield LogRecord.model_validate(_record("frame", 0))
                raise KeyboardInterrupt
            finally:
                closed.append(True)

        return gen()

    with patch.object(client.deployments, "logs", side_effect=records):
        res = runner.invoke(dep_app, ["logs", "loading-dock", "--live"])
    assert res.exit_code == 0, res.output
    assert "live connection closed" in res.output and closed == [True]


def test_the_cli_refuses_live_with_until_in_its_own_flags(httpx_mock: HTTPXMock, cli: Any) -> None:
    runner, dep_app, _ = cli
    res = runner.invoke(dep_app, ["logs", "loading-dock", "--live", "--until", "now"])
    assert res.exit_code != 0 and "leave --until out" in res.output
    assert httpx_mock.get_requests() == []


def test_the_cli_refuses_an_argument_the_sdk_cannot_read(httpx_mock: HTTPXMock, cli: Any) -> None:
    runner, dep_app, _ = cli
    res = runner.invoke(dep_app, ["logs", "loading-dock", "--kind", "frames"])
    assert res.exit_code != 0 and "kinds are frame" in res.output
    assert httpx_mock.get_requests() == []


def test_the_cli_says_what_the_api_refused_with_its_exit_code(
    httpx_mock: HTTPXMock, cli: Any
) -> None:
    from pictograph.cli._errors import ExitCode

    runner, dep_app, wf_app = cli
    httpx_mock.add_response(
        url=API_DEP, status_code=404, json={"detail": "Deployment 'loading-dock' not found"}
    )
    res = runner.invoke(dep_app, ["logs", "loading-dock"])
    assert res.exit_code == ExitCode.NOT_FOUND, res.output
    assert "not found" in res.output.lower()
    httpx_mock.add_response(
        url=API_WF,
        status_code=403,
        json={"detail": {"error": "frames_not_logged", "message": "This plan logs no frames."}},
    )
    res = runner.invoke(wf_app, ["logs", "crosswalk", "--kind", "frame", "--json"])
    assert res.exit_code == ExitCode.FORBIDDEN, res.output
    assert "logs no frames" in res.output


EP_ID = "3c5e9f12-0000-4000-8000-000000000001"


def test_the_cli_takes_a_webhooks_filters_checked_before_any_request(
    httpx_mock: HTTPXMock, client: Any, tmp_path: Path
) -> None:
    from pictograph.cli.commands import webhooks

    endpoint = {
        "id": EP_ID,
        "organization_id": "org",
        "url": "https://hooks.example.com/dock",
        "event_types": ["deployment.frames"],
        "enabled": True,
        "filters": {"deployments": ["loading-dock"], "classes": ["forklift"]},
    }
    runner = CliRunner()
    with patch.object(webhooks, "get_client", return_value=client):
        httpx_mock.add_response(json={"endpoint": endpoint, "secret": "whsec_x", "message": "m"})
        res = runner.invoke(
            webhooks.app,
            [
                "create",
                "https://hooks.example.com/dock",
                "-e",
                "deployment.frames",
                "--filters",
                '{"deployments": ["loading-dock"], "classes": ["forklift"]}',
            ],
        )
        assert res.exit_code == 0, res.output
        body = json.loads(httpx_mock.get_requests()[0].content)
        assert body["filters"] == {"deployments": ["loading-dock"], "classes": ["forklift"]}
        assert '"forklift"' in res.stdout, "create shows the endpoint's filters"
        saved = tmp_path / "filters.json"
        saved.write_text('{"min_confidence": 0.6, "every": 5}')
        httpx_mock.add_response(json={"endpoint": {**endpoint, "filters": None}})
        res = runner.invoke(webhooks.app, ["update", EP_ID, "--filters", f"@{saved}"])
        assert res.exit_code == 0, res.output
        sent = json.loads(httpx_mock.get_requests()[1].content)
        assert sent["filters"] == {"min_confidence": 0.6, "every": 5}
        for bad, said in [
            ("{not json", "not JSON"),
            ("[1]", "a JSON object"),
            ('{"colour": 1}', "filters take"),
            ('{"min_confidence": 3}', "from 0 to 1"),
            ("@/no/such/file.json", "could not read"),
        ]:
            res = runner.invoke(webhooks.app, ["update", EP_ID, "--filters", bad])
            assert res.exit_code != 0 and said in res.output, (bad, res.output)
    assert len(httpx_mock.get_requests()) == 2, "a refused --filters sends nothing"


def test_a_count_stays_a_whole_number(httpx_mock: HTTPXMock, client: Any) -> None:
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    stats = next(r for r in client.deployments.logs(deployment="loading-dock") if r.kind == "stats")
    assert stats.stats is not None and stats.stats.latency_ms is not None
    total = stats.stats.latency_ms["total"]
    assert total["n"] == 375 and isinstance(total["n"], int) and isinstance(total["p50"], float)
    event = LogRecord.model_validate(
        {"kind": "event", "event": {"values": {"total": 2, "rate": 0.5}, "text": "2 crossed"}}
    )
    assert event.event is not None and event.event.values == {"total": 2, "rate": 0.5}
    assert isinstance(event.event.values["total"], int)
    assert json.loads(stats.model_dump_json())["stats"]["latency_ms"]["total"]["n"] == 375


# ------------------------------------------------- newest first, records without annotations, triggers, Unix times


def test_newest_first_is_asked_for_on_every_page(httpx_mock: HTTPXMock, client: Any) -> None:
    httpx_mock.add_response(url=API_DEP, json={**PAGE_1, "records": PAGE_1["records"][::-1]})
    httpx_mock.add_response(url=API_DEP, json={**PAGE_2, "records": PAGE_2["records"][::-1]})
    records = list(client.deployments.logs("loading-dock", since="1d", order="newest"))
    assert [r.kind for r in records] == ["capture", "frame", "status", "frame", "stats"]
    first, second = httpx_mock.get_requests()
    assert _params(first)["order"] == ["newest"] and _params(first)["limit"] == [
        str(FIRST_PAGE_SIZE)
    ]
    # the next page resumes the same read: newest first still, over the window the first page resolved
    assert _params(second)["order"] == ["newest"] and _params(second)["cursor"] == [
        "cursor-capture-1"
    ]
    # oldest first is the API's default: never sent
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    list(client.deployments.logs("loading-dock", order="oldest"))
    assert "order" not in _params(httpx_mock.get_requests()[2])


def test_newest_first_is_the_historys_alone_and_an_unknown_order_is_refused(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    with pytest.raises(ValueError, match="oldest first"):
        client.deployments.logs("loading-dock", live=True, order="newest")
    with pytest.raises(ValueError, match="order is 'oldest'"):
        client.workflows.logs("crosswalk", order="desc")
    assert httpx_mock.get_requests() == []


LIGHT_FRAME = _record(
    "frame",
    0,
    summary={
        "annotations": 3,
        "classes": ["car", "bus"],
        "min_confidence": 0.41,
        "max_confidence": 0.93,
    },
)


def test_records_read_without_their_annotations_say_what_they_held(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    page = {
        **PAGE_2,
        "records": [LIGHT_FRAME, _record("status", 1, status={"state": "live", "reason": None})],
    }
    httpx_mock.add_response(url=API_WF, json=page)
    frame, status = client.workflows.logs("crosswalk", annotations=False, classes=["car"])
    assert _params(httpx_mock.get_requests()[0])["annotations"] == ["false"]
    assert frame.annotations == [] and frame.tags == []
    assert frame.summary is not None and frame.summary.annotations == 3
    assert frame.summary.classes == ["car", "bus"] and frame.summary.max_confidence == 0.93
    assert status.summary is None, "a status record has no annotations to sum up"
    # read whole (the default), nothing is sent and no record carries a summary
    httpx_mock.add_response(url=API_WF, json=PAGE_2)
    whole = list(client.workflows.logs("crosswalk"))
    assert "annotations" not in _params(httpx_mock.get_requests()[1])
    assert all(r.summary is None for r in whole)
    with pytest.raises(TypeError, match="annotations is True"):
        client.workflows.logs("crosswalk", annotations="no")  # type: ignore[arg-type]


def test_triggers_are_sent_as_named(httpx_mock: HTTPXMock, client: Any) -> None:
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    list(client.deployments.logs("loading-dock", triggers=["dwell", "line-cross"]))
    list(client.deployments.logs("loading-dock", triggers="dwell"))
    a, b = httpx_mock.get_requests()
    assert _params(a)["triggers"] == ["dwell", "line-cross"] and _params(b)["triggers"] == ["dwell"]
    with pytest.raises(ValueError, match="triggers is a list of names"):
        client.deployments.logs("loading-dock", triggers=["dwell", " "])


def test_a_text_and_a_condition_s_case_are_asked_of_the_server(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    said = _record("event", 1, conditions={"Queue": "Long"}, calculated={"Fill": 66.7})
    said["event"] = {
        "id": "e",
        "trigger": "read-1",
        "kind": "read",
        "name": "Text read",
        "text": "KA 51",
        "objects": [{"name": "plate", "track_id": "7", "text": "KA 51"}],
    }
    httpx_mock.add_response(url=API_WF, json={**PAGE_2, "records": [said]})
    (record,) = client.workflows.logs("crosswalk", text=" ka51 ", case="Queue:Long")
    sent = _params(httpx_mock.get_requests()[0])
    assert (sent["text"], sent["case"]) == (["ka51"], ["Queue:Long"])
    assert (record.conditions, record.calculated) == ({"Queue": "Long"}, {"Fill": 66.7})
    assert record.event is not None and record.event.text == "KA 51"
    assert [(o.name, o.track_id, o.text) for o in record.event.objects] == [("plate", "7", "KA 51")]
    # a record of a workflow without either, and of a deployment, has neither
    httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    plain = list(client.deployments.logs("loading-dock", text="ka51"))
    assert all(r.conditions == {} and r.calculated == {} for r in plain)
    assert _params(httpx_mock.get_requests()[1])["text"] == ["ka51"]
    with pytest.raises(ValueError, match="text is what was read"):
        client.workflows.logs("crosswalk", text=" ")
    with pytest.raises(ValueError, match="names a Condition and one case"):
        client.workflows.logs("crosswalk", case="Long")


def test_a_unix_time_is_sent_as_the_api_reads_it(httpx_mock: HTTPXMock, client: Any) -> None:
    for _ in range(4):
        httpx_mock.add_response(url=API_DEP, json=PAGE_2)
    list(client.deployments.logs("loading-dock", since=1795111200, until=1795114800.25))
    list(client.deployments.logs("loading-dock", since=1795111200123))  # milliseconds
    list(client.deployments.logs("loading-dock", since="1795111200"))  # as text
    list(client.deployments.logs("loading-dock", since="2026-11-20"))  # a date
    a, b, c, d = (_params(r) for r in httpx_mock.get_requests())
    assert a["since"] == ["1795111200"] and a["until"] == ["1795114800.25"]
    assert (
        b["since"] == ["1795111200123"]
        and c["since"] == ["1795111200"]
        and d["since"] == ["2026-11-20"]
    )
    with pytest.raises(ValueError, match="Unix time in seconds or milliseconds"):
        client.deployments.logs("loading-dock", since=600)  # a count of seconds is never a time
    with pytest.raises(TypeError, match="a Unix time"):
        client.deployments.logs("loading-dock", since=True)  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------------ summary

DEP_SUMMARY = f"{DEP_LOGS}/summary"
WF_SUMMARY = f"{WF_LOGS}/summary"
API_DEP_SUMMARY = re.compile(re.escape(DEP_SUMMARY) + r"(\?.*)?$")
API_WF_SUMMARY = re.compile(re.escape(WF_SUMMARY) + r"(\?.*)?$")

SUMMARY = {
    "deployment": "loading-dock",
    "since": "2026-11-20T16:00:00.000000Z",
    "until": "2026-11-20T18:00:00.000000Z",
    "frames_logged": True,
    "interval": "1h",
    "interval_seconds": 3600,
    "totals": {
        "frames": 7200,
        "annotations": 15012,
        "events": 14,
        "captures": 3,
        "status": 2,
        "classes": {"car": 6900, "bus": 410},
        "triggers": {"dwell": 9, "line-cross": 5},
    },
    "buckets": [
        {
            "start": "2026-11-20T16:00:00.000000Z",
            "frames": 3600,
            "annotations": 7000,
            "events": 0,
            "captures": 0,
            "status": 1,
            "classes": {"car": 3500},
            "triggers": {},
        },
        {
            "start": "2026-11-20T17:00:00.000000Z",
            "frames": 3600,
            "annotations": 8012,
            "events": 14,
            "captures": 3,
            "status": 1,
            "classes": {"car": 3400, "bus": 410},
            "triggers": {"dwell": 9, "line-cross": 5},
        },
    ],
}


def test_a_summary_is_one_request_every_bucket_typed(httpx_mock: HTTPXMock, client: Any) -> None:
    httpx_mock.add_response(url=API_DEP_SUMMARY, json=SUMMARY)
    summary = client.deployments.logs_summary(
        "loading-dock",
        since="2h",
        interval=timedelta(hours=1),
        kinds=["frame", "event"],
        classes="car",
        min_confidence=0.5,
        session=STREAM,
        triggers=["dwell"],
    )
    (request,) = httpx_mock.get_requests()
    assert str(request.url).split("?")[0] == DEP_SUMMARY
    assert _params(request) == {
        "since": ["2h"],
        "interval": ["3600s"],
        "kinds": ["frame", "event"],
        "classes": ["car"],
        "min_confidence": ["0.5"],
        "session": [STREAM],
        "triggers": ["dwell"],
    }, "no page size: a summary is one answer"
    assert summary.deployment == "loading-dock" and summary.workflow is None
    assert summary.interval == "1h" and summary.interval_seconds == 3600
    assert [b.start for b in summary.buckets] == [
        datetime(2026, 11, 20, 16, tzinfo=timezone.utc),
        datetime(2026, 11, 20, 17, tzinfo=timezone.utc),
    ]
    assert summary.buckets[1].classes == {"car": 3400, "bus": 410}
    assert summary.buckets[1].triggers["dwell"] == 9 and summary.buckets[0].triggers == {}
    assert summary.totals.frames == 7200 and summary.totals.events == 14
    assert list(summary.totals.classes) == ["car", "bus"], "the totals' classes most first, as sent"


def test_a_workflows_summary_by_its_name(httpx_mock: HTTPXMock, client: Any) -> None:
    body = {**SUMMARY, "deployment": None, "workflow": "crosswalk", "frames_logged": False}
    httpx_mock.add_response(url=API_WF_SUMMARY, json=body)
    summary = client.workflows.logs_summary("crosswalk", interval="15m")
    (request,) = httpx_mock.get_requests()
    assert str(request.url).split("?")[0] == WF_SUMMARY and _params(request) == {
        "interval": ["15m"]
    }
    assert summary.workflow == "crosswalk" and not summary.frames_logged


def test_a_summarys_arguments_are_checked_before_any_request(
    httpx_mock: HTTPXMock, client: Any
) -> None:
    with pytest.raises(ValueError, match="A summary counts frame, event, capture, status"):
        client.deployments.logs_summary("loading-dock", kinds=["stats"])
    with pytest.raises(ValueError, match="interval is a duration"):
        client.deployments.logs_summary("loading-dock", interval="hourly")
    with pytest.raises(ValueError, match="interval is at least a second"):
        client.workflows.logs_summary("crosswalk", interval=timedelta(milliseconds=10))
    with pytest.raises(ValueError, match="min_confidence is from 0 to 1"):
        client.workflows.logs_summary("crosswalk", min_confidence=2)
    with pytest.raises(ValueError, match="Name the deployment or workflow"):
        client.deployments.logs_summary(" ")
    assert httpx_mock.get_requests() == []


def test_a_summarys_refusal_is_the_apis_typed_error(httpx_mock: HTTPXMock, client: Any) -> None:
    from pictograph.exceptions import ValidationError

    # core's envelope (utils/errors.py::error_envelope): the slug as `error.code`, `detail` kept as raised
    refused = {
        "error": "invalid_interval",
        "message": "`interval` '1m' splits this window into more than 2000 buckets: widen it, or "
        "narrow `since` / `until`.",
    }
    httpx_mock.add_response(
        url=API_DEP_SUMMARY,
        status_code=400,
        json={
            "error": {"code": refused["error"], "message": refused["message"]},
            "detail": refused,
        },
    )
    with pytest.raises(ValidationError, match="more than 2000 buckets") as caught:
        client.deployments.logs_summary("loading-dock", since="7d", interval="1m")
    assert caught.value.code == "invalid_interval"


# ------------------------------------------------------------------- the CLI: order, annotations, triggers, summary


def test_the_cli_reads_newest_first_without_annotations_by_trigger(
    httpx_mock: HTTPXMock, cli: Any
) -> None:
    runner, dep_app, wf_app = cli
    httpx_mock.add_response(url=API_DEP, json={**PAGE_2, "records": [LIGHT_FRAME]})
    res = runner.invoke(
        dep_app,
        [
            "logs",
            "loading-dock",
            "--order",
            "Newest",
            "--no-annotations",
            "--trigger",
            "dwell,line-cross",
        ],
        env={"COLUMNS": "200"},
    )
    assert res.exit_code == 0, res.output
    p = _params(httpx_mock.get_requests()[0])
    assert p["order"] == ["newest"] and p["annotations"] == ["false"]
    assert p["triggers"] == ["dwell", "line-cross"]
    # the table says what a frame held from its summary
    assert "car, bus (3 annotations)" in " ".join(res.output.split())
    res = runner.invoke(wf_app, ["logs", "crosswalk", "--order", "sideways"])
    assert res.exit_code != 0 and "oldest, newest" in res.output
    assert len(httpx_mock.get_requests()) == 1, "a refused --order sends nothing"


def test_the_cli_prints_a_summary_as_a_table_or_as_json(httpx_mock: HTTPXMock, cli: Any) -> None:
    runner, dep_app, wf_app = cli
    httpx_mock.add_response(url=API_DEP_SUMMARY, json=SUMMARY)
    res = runner.invoke(
        dep_app,
        [
            "logs-summary",
            "loading-dock",
            "--since",
            "2h",
            "--interval",
            "1h",
            "--class",
            "car,bus",
            "--kind",
            "frame",
        ],
        env={"COLUMNS": "200"},
    )
    assert res.exit_code == 0, res.output
    flat = " ".join(res.output.split())
    assert "every 1h" in flat and "2026-11-20 17:00" in flat and "car 3400, bus 410" in flat
    assert "Totals: 7200 frames, 15012 annotations, 14 events, 3 captures, 2 status" in flat
    p = _params(httpx_mock.get_requests()[0])
    assert p["classes"] == ["car", "bus"] and p["kinds"] == ["frame"] and p["interval"] == ["1h"]
    httpx_mock.add_response(
        url=API_WF_SUMMARY, json={**SUMMARY, "deployment": None, "workflow": "crosswalk"}
    )
    res = runner.invoke(wf_app, ["logs-summary", "crosswalk", "--json"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout)
    assert out["workflow"] == "crosswalk" and len(out["buckets"]) == 2
    assert out["totals"]["triggers"] == {"dwell": 9, "line-cross": 5}
    res = runner.invoke(wf_app, ["logs-summary", "crosswalk", "--interval", "hourly"])
    assert res.exit_code != 0 and "interval is a duration" in res.output
    assert len(httpx_mock.get_requests()) == 2, "a refused --interval sends nothing"


def test_the_cli_summary_shows_only_the_columns_the_window_holds(
    httpx_mock: HTTPXMock, cli: Any
) -> None:
    runner, dep_app, _ = cli
    quiet = {
        "frames": 0,
        "annotations": 0,
        "events": 0,
        "captures": 0,
        "status": 0,
        "classes": {},
        "triggers": {},
    }
    frames_only = {
        **SUMMARY,
        "totals": {**quiet, "frames": 7200, "annotations": 15012, "classes": {"car": 6900}},
        "buckets": [
            {**quiet, "start": "2026-11-20T16:00:00Z", "frames": 3600, "classes": {"car": 3500}},
            {**quiet, "start": "2026-11-20T17:00:00Z", "frames": 3600, "classes": {"car": 3400}},
        ],
    }
    httpx_mock.add_response(url=API_DEP_SUMMARY, json=frames_only)
    res = runner.invoke(dep_app, ["logs-summary", "loading-dock"], env={"COLUMNS": "200"})
    assert res.exit_code == 0, res.output
    header = next(line for line in res.output.splitlines() if "start" in line)
    assert "frames" in header and "annotations" in header and "classes" in header
    assert not any(w in header for w in ("events", "captures", "status", "triggers")), header
    # a window with nothing logged says so - and why, when the plan logs no frames
    empty = {
        **SUMMARY,
        "frames_logged": False,
        "totals": quiet,
        "buckets": [{**quiet, "start": "2026-11-20T16:00:00Z"}],
    }
    httpx_mock.add_response(url=API_DEP_SUMMARY, json=empty)
    res = runner.invoke(dep_app, ["logs-summary", "loading-dock"], env={"COLUMNS": "200"})
    assert res.exit_code == 0, res.output
    flat = " ".join(res.output.split())
    assert "Nothing logged from 2026-11-20 16:00 UTC to 2026-11-20 18:00 UTC." in flat
    assert "plan logs no frames" in flat and "start" not in flat
