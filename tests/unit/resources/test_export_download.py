"""An export's ZIP comes in ONE request through the client's download engine (2026-12-24, team board #266).

``exports.download`` streamed the ZIP through an ``httpx.Client`` of its own, so a dropped connection or a host that did
not answer escaped as a raw ``httpx`` error (never the SDK's ``NetworkError`` / ``RequestTimeoutError``) and was never
asked again: one blip and a long download was lost to a traceback the caller had not been told to expect. It now goes
through ``Transport.download_url`` - the engine ``models.download`` uses, in its one-request mode (an export's URL is
core's download proxy, which no edge caches; ranges from the origin were never measured faster than one request) - so:

- the ZIP is ONE request, without ``Range``, carrying no API key, ``Accept-Encoding: identity``;
- a request the network drops (cut mid-body or refused) or a passing failure (a ``5xx``) answers is made again whole
  under the client's retry policy, and the ZIP completes byte for byte;
- what still fails after every retry is ``NetworkError`` / ``RequestTimeoutError``, an expired link (``403``) at once;
- the temporary ``.part`` is never left behind.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import httpx
import pytest

from pictograph._http.async_transport import AsyncTransport
from pictograph._http.retry import RetryPolicy
from pictograph._http.transport import Transport
from pictograph._internal.config import ClientConfig
from pictograph.aio.resources.exports import AsyncExports
from pictograph.exceptions import ApiError, NetworkError, RequestTimeoutError
from pictograph.resources.exports import Exports

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path

    from pytest_httpx import HTTPXMock

BASE = "https://api.test.local"
KEY = "pk_live_test"
ROUTE = f"{BASE}/api/v1/developer/exports/v1/download?dataset=road-signs"
ZIP_URL = "https://api.test.local/api/v1/download?token=abc.def"
ZIP = b"PK\x03\x04" + bytes(range(256)) * 400  # ~100 KB


class _Sleeps:
    """The retry policy's waits, recorded instead of slept."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)

    async def wait(self, seconds: float) -> None:
        self.waits.append(seconds)


class _Cut(httpx.SyncByteStream, httpx.AsyncByteStream):
    """A body that sends its head, then loses its connection."""

    def __init__(self, head: bytes) -> None:
        self._head = head

    def __iter__(self) -> Iterator[bytes]:
        yield self._head
        time.sleep(0)
        raise httpx.ReadError("connection reset by peer")

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._head
        await asyncio.sleep(0)
        raise httpx.ReadError("connection reset by peer")


class _Script:
    """The ZIP's URL, answering its n-th request (from 1) with ``answers[n]``, else the whole ZIP."""

    def __init__(self, answers: dict[int, httpx.Response | Exception] | None = None) -> None:
        self.answers = answers or {}
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers.get(len(self.requests))
        if isinstance(answer, Exception):
            raise answer
        return answer if answer is not None else httpx.Response(200, content=ZIP)

    async def serve_async(self, request: httpx.Request) -> httpx.Response:
        return self(request)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def sleeps() -> _Sleeps:
    return _Sleeps()


def _transport_args(sleeps: _Sleeps) -> tuple[ClientConfig, RetryPolicy]:
    config = ClientConfig(api_key=KEY, base_url=BASE, timeout=10.0, max_retries=2)  # type: ignore[arg-type]
    policy = RetryPolicy(
        max_retries=2, sleep=sleeps, async_sleep=sleeps.wait, rng=lambda _a, _b: 1.0
    )
    return config, policy


@pytest.fixture
def exports(sleeps: _Sleeps) -> Iterator[Exports]:
    config, policy = _transport_args(sleeps)
    transport = Transport(config, api_key=KEY, retry_policy=policy)
    yield Exports(transport)
    transport.close()


@pytest.fixture
async def aexports(sleeps: _Sleeps) -> AsyncIterator[AsyncExports]:
    config, policy = _transport_args(sleeps)
    transport = AsyncTransport(config, api_key=KEY, retry_policy=policy)
    yield AsyncExports(transport)
    await transport.aclose()


def _grant(httpx_mock: HTTPXMock, script: _Script, *, is_async: bool = False) -> None:
    httpx_mock.add_response(method="GET", url=ROUTE, json={"data": {"download_url": ZIP_URL}})
    httpx_mock.add_callback(
        script.serve_async if is_async else script, method="GET", url=ZIP_URL, is_reusable=True
    )


def _nothing_left(out: Path) -> None:
    assert not out.exists(), "a failed download left a file at the destination"
    assert not out.with_name(out.name + ".part").exists(), "the .part file was left behind"


# ───────────── one request ─────────────


def test_an_export_is_one_request_without_a_range_or_the_api_key(
    httpx_mock: HTTPXMock, exports: Exports, tmp_path: Path
) -> None:
    script = _Script()
    _grant(httpx_mock, script)
    seen: list[tuple[int, int]] = []
    out = exports.download(
        "road-signs",
        "v1",
        output_path=tmp_path / "e.zip",
        progress=lambda a, b: seen.append((a, b)),
    )
    assert out.read_bytes() == ZIP
    (request,) = script.requests
    assert "range" not in request.headers, "an export is one request, never ranges"
    assert "x-api-key" not in request.headers, "the API key went to the ZIP's URL"
    assert request.headers["accept-encoding"] == "identity"
    assert seen[-1][0] == len(ZIP)
    assert not (tmp_path / "e.zip.part").exists()


# ───────────── what the network drops is asked again ─────────────


def test_a_connection_dropped_mid_zip_is_asked_again_and_the_zip_completes(
    httpx_mock: HTTPXMock, exports: Exports, sleeps: _Sleeps, tmp_path: Path
) -> None:
    script = _Script({1: httpx.Response(200, stream=_Cut(ZIP[:5000]))})
    _grant(httpx_mock, script)
    out = exports.download("road-signs", "v1", output_path=tmp_path / "e.zip")
    assert out.read_bytes() == ZIP, "the second request's ZIP, whole, over the first one's head"
    assert len(script.requests) == 2 and len(sleeps.waits) == 1


def test_a_passing_server_error_is_asked_again(
    httpx_mock: HTTPXMock, exports: Exports, sleeps: _Sleeps, tmp_path: Path
) -> None:
    script = _Script({1: httpx.Response(503, content=b"busy")})
    _grant(httpx_mock, script)
    assert exports.download("road-signs", "v1", output_path=tmp_path / "e.zip").read_bytes() == ZIP
    assert len(script.requests) == 2 and len(sleeps.waits) == 1


# ───────────── what still fails is the SDK's error ─────────────


def test_a_host_that_never_answers_is_a_network_error_after_every_retry(
    httpx_mock: HTTPXMock, exports: Exports, sleeps: _Sleeps, tmp_path: Path
) -> None:
    refused = httpx.ConnectError("connection refused")
    script = _Script({1: refused, 2: refused, 3: refused})
    _grant(httpx_mock, script)
    out = tmp_path / "e.zip"
    with pytest.raises(NetworkError, match="Export download failed") as caught:
        exports.download("road-signs", "v1", output_path=out)
    assert isinstance(caught.value.__cause__, httpx.ConnectError)
    assert len(script.requests) == 3 and len(sleeps.waits) == 2
    _nothing_left(out)


def test_a_download_that_keeps_timing_out_is_a_request_timeout_error(
    httpx_mock: HTTPXMock, exports: Exports, tmp_path: Path
) -> None:
    late = httpx.ReadTimeout("read timed out")
    script = _Script({1: late, 2: late, 3: late})
    _grant(httpx_mock, script)
    out = tmp_path / "e.zip"
    with pytest.raises(RequestTimeoutError, match="Export download failed"):
        exports.download("road-signs", "v1", output_path=out)
    _nothing_left(out)


def test_an_expired_link_fails_at_once(
    httpx_mock: HTTPXMock, exports: Exports, sleeps: _Sleeps, tmp_path: Path
) -> None:
    script = _Script({1: httpx.Response(403, content=b"expired")})
    _grant(httpx_mock, script)
    out = tmp_path / "e.zip"
    with pytest.raises(ApiError, match="Export download"):
        exports.download("road-signs", "v1", output_path=out)
    assert len(script.requests) == 1 and sleeps.waits == [], "an expired link is never asked again"
    _nothing_left(out)


# ───────────── the async twin ─────────────


@pytest.mark.anyio
async def test_the_async_export_is_one_request_and_a_dropped_one_is_asked_again(
    httpx_mock: HTTPXMock, aexports: AsyncExports, sleeps: _Sleeps, tmp_path: Path
) -> None:
    script = _Script({1: httpx.Response(200, stream=_Cut(ZIP[:5000]))})
    _grant(httpx_mock, script, is_async=True)
    out = await aexports.download("road-signs", "v1", output_path=tmp_path / "e.zip")
    assert out.read_bytes() == ZIP
    assert len(script.requests) == 2 and len(sleeps.waits) == 1
    assert all("range" not in r.headers and "x-api-key" not in r.headers for r in script.requests)


@pytest.mark.anyio
async def test_the_async_host_that_never_answers_is_a_network_error(
    httpx_mock: HTTPXMock, aexports: AsyncExports, tmp_path: Path
) -> None:
    refused = httpx.ConnectError("connection refused")
    script = _Script({1: refused, 2: refused, 3: refused})
    _grant(httpx_mock, script, is_async=True)
    out = tmp_path / "e.zip"
    with pytest.raises(NetworkError, match="Export download failed"):
        await aexports.download("road-signs", "v1", output_path=out)
    assert len(script.requests) == 3
    _nothing_left(out)
