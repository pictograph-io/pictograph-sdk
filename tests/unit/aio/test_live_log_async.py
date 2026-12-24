"""The Live log on the async client: ``async for record in client.deployments.logs(...)`` - the sync twin's
arguments, checked when called (never at the first iteration), and every page read for the caller."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest

from pictograph.aio.resources.deployments import AsyncDeployments
from pictograph.aio.resources.workflows import AsyncWorkflows
from pictograph.exceptions import NotFoundError
from pictograph.models.annotation import BBoxAnnotation

if TYPE_CHECKING:
    from pytest_httpx import HTTPXMock

    from pictograph._http.async_transport import AsyncTransport

pytestmark = pytest.mark.anyio

BASE = "https://api.test.local"
DEP_LOGS = re.compile(
    re.escape(f"{BASE}/api/v1/developer/deployments/loading-dock/logs") + r"(\?.*)?$"
)
WF_LOGS = re.compile(re.escape(f"{BASE}/api/v1/developer/workflows/crosswalk/logs") + r"(\?.*)?$")


def _frame(i: int) -> dict[str, Any]:
    return {
        "cursor": f"c-{i}",
        "kind": "frame",
        "time": "2026-11-20T18:22:11.099326Z",
        "deployment": "loading-dock",
        "session": "0123456789abcdef",
        "run": "0123456789abcdef",
        "seq": 1,
        "index": i,
        "annotations": [
            {
                "bounding_box": {"h": 1.0, "w": 1.0, "x": 0.0, "y": 0.0},
                "confidence": 0.9,
                "id": f"a-{i}",
                "name": "car",
                "type": "bbox",
            }
        ],
    }


def _page(records: list[dict[str, Any]], nxt: str | None) -> dict[str, Any]:
    return {
        "records": records,
        "next_cursor": nxt,
        "since": "2026-11-20T17:22:00Z",
        "until": "2026-11-20T18:22:00Z",
        "frames_logged": True,
    }


async def test_logs_is_an_async_iterator_over_every_page(
    httpx_mock: HTTPXMock, transport: AsyncTransport
) -> None:
    httpx_mock.add_response(url=DEP_LOGS, json=_page([_frame(0), _frame(1)], "c-1"))
    httpx_mock.add_response(url=DEP_LOGS, json=_page([_frame(2)], None))
    got = [
        r
        async for r in AsyncDeployments(transport).logs("loading-dock", since="1h", classes=["car"])
    ]
    assert [r.index for r in got] == [0, 1, 2]
    assert isinstance(got[0].annotations[0], BBoxAnnotation)
    first, second = httpx_mock.get_requests()
    assert first.url.params["since"] == "1h" and first.url.params["classes"] == "car"
    assert (
        second.url.params["cursor"] == "c-1"
        and second.url.params["since"] == "2026-11-20T17:22:00Z"
    )


async def test_its_arguments_are_checked_when_called(
    httpx_mock: HTTPXMock, transport: AsyncTransport
) -> None:
    with pytest.raises(ValueError, match="kinds are"):
        AsyncWorkflows(transport).logs("crosswalk", kinds=["frames"])  # not awaited, not iterated
    with pytest.raises(ValueError, match="A live connection has no end"):
        AsyncDeployments(transport).logs("loading-dock", live=True, until="now")
    assert httpx_mock.get_requests() == []


async def test_a_workflows_log_and_a_refusal(
    httpx_mock: HTTPXMock, transport: AsyncTransport
) -> None:
    httpx_mock.add_response(url=WF_LOGS, json=_page([_frame(0)], None))
    assert (
        len(
            [
                r
                async for r in AsyncWorkflows(transport).logs(
                    "crosswalk", kinds=["event", "capture"]
                )
            ]
        )
        == 1
    )
    assert httpx_mock.get_requests()[0].url.params.get_list("kinds") == ["event", "capture"]
    httpx_mock.add_response(
        url=DEP_LOGS, status_code=404, json={"detail": "Deployment 'loading-dock' not found"}
    )
    with pytest.raises(NotFoundError):
        async for _ in AsyncDeployments(transport).logs("loading-dock"):
            pass


async def test_a_live_connection_is_an_async_iterator_opened_again_from_its_last_event(
    httpx_mock: HTTPXMock, transport: AsyncTransport
) -> None:
    import json

    def ev(i: int) -> str:
        r = _frame(i)
        return f"id: {r['cursor']}\nevent: frame\ndata: {json.dumps(r)}\n\n"

    sse = {"content-type": "text/event-stream"}
    httpx_mock.add_response(url=DEP_LOGS, content=(ev(0) + ": reconnect\n\n").encode(), headers=sse)
    httpx_mock.add_response(url=DEP_LOGS, content=ev(1).encode(), headers=sse)
    got = []
    async for record in AsyncDeployments(transport).logs("loading-dock", live=True):
        got.append(record)
        if len(got) == 2:
            break
    assert [r.cursor for r in got] == ["c-0", "c-1"]
    one, two = httpx_mock.get_requests()
    assert one.url.params["live"] == "true" and "limit" not in one.url.params
    assert two.headers["last-event-id"] == "c-0"
    assert (
        one.headers["x-pictograph-live-connection"] == two.headers["x-pictograph-live-connection"]
    )


async def test_newest_first_without_annotations_by_trigger_as_the_sync_twin_sends_them(
    httpx_mock: HTTPXMock, transport: AsyncTransport
) -> None:
    light = {
        **_frame(0),
        "annotations": [],
        "summary": {
            "annotations": 2,
            "classes": ["car"],
            "min_confidence": 0.5,
            "max_confidence": 0.9,
        },
    }
    httpx_mock.add_response(url=DEP_LOGS, json=_page([light], None))
    got = [
        r
        async for r in AsyncDeployments(transport).logs(
            "loading-dock", order="newest", annotations=False, triggers=["dwell"], since=1795111200
        )
    ]
    assert got[0].summary is not None and got[0].summary.classes == ["car"]
    params = httpx_mock.get_requests()[0].url.params
    assert params["order"] == "newest" and params["annotations"] == "false"
    assert params.get_list("triggers") == ["dwell"] and params["since"] == "1795111200"
    with pytest.raises(ValueError, match="oldest first"):
        AsyncWorkflows(transport).logs("crosswalk", live=True, order="newest")


SUMMARY_DEP = re.compile(
    re.escape(f"{BASE}/api/v1/developer/deployments/loading-dock/logs/summary") + r"(\?.*)?$"
)
SUMMARY_WF = re.compile(
    re.escape(f"{BASE}/api/v1/developer/workflows/crosswalk/logs/summary") + r"(\?.*)?$"
)


def _summary(subject: str, name: str) -> dict[str, Any]:
    bucket = {
        "start": "2026-11-20T17:00:00Z",
        "frames": 60,
        "annotations": 90,
        "events": 1,
        "captures": 0,
        "status": 0,
        "classes": {"car": 60},
        "triggers": {"dwell": 1},
    }
    return {
        subject: name,
        "since": "2026-11-20T17:00:00Z",
        "until": "2026-11-20T18:00:00Z",
        "frames_logged": True,
        "interval": "1h",
        "interval_seconds": 3600,
        "totals": {k: v for k, v in bucket.items() if k != "start"},
        "buckets": [bucket],
    }


async def test_a_summary_is_awaited_on_either_resource(
    httpx_mock: HTTPXMock, transport: AsyncTransport
) -> None:
    httpx_mock.add_response(url=SUMMARY_DEP, json=_summary("deployment", "loading-dock"))
    httpx_mock.add_response(url=SUMMARY_WF, json=_summary("workflow", "crosswalk"))
    dep = await AsyncDeployments(transport).logs_summary(
        "loading-dock", since="1h", interval="1h", classes=["car"]
    )
    wf = await AsyncWorkflows(transport).logs_summary("crosswalk", triggers=["dwell"])
    assert dep.deployment == "loading-dock" and dep.buckets[0].classes == {"car": 60}
    assert wf.workflow == "crosswalk" and wf.totals.triggers == {"dwell": 1}
    a, b = httpx_mock.get_requests()
    assert a.url.params["interval"] == "1h" and a.url.params.get_list("classes") == ["car"]
    assert "limit" not in a.url.params and b.url.params.get_list("triggers") == ["dwell"]
    with pytest.raises(ValueError, match="A summary counts"):
        await AsyncWorkflows(transport).logs_summary("crosswalk", kinds=["stats"])
    assert len(httpx_mock.get_requests()) == 2, "refused before any request"
