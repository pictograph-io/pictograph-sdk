"""A client its callers share keeps every connection it opens (``_http/transport.py::pool_limits``).

Over a real socket, against a loopback server that answers every caller together, so each has a
connection of its own. RED before: one ``Client`` closed 10 of 20 threads' connections as surplus, and
one ``DeploymentClient`` 20 of 40: now and then one was closed under its call, and most calls opened a
new one. What is counted is what the pool closes, never how long anything takes.
"""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

import pytest

from pictograph import AsyncClient, Client, DeploymentClient

if TYPE_CHECKING:
    from collections.abc import Iterator

KEY = "pk_live_" + "x" * 40


class _Server(ThreadingHTTPServer):
    request_queue_size = 128  # macOS resets what is past a listener's queue
    daemon_threads = True


@contextmanager
def _answering_together(callers: int) -> Iterator[str]:
    together = threading.Barrier(callers)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            together.wait(timeout=100)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *_: object) -> None:
            pass

    server = _Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _closed_as_surplus(http: Any) -> list[str]:
    """What an httpx client's pool closes from now on that has not expired."""
    pool, out = http._transport._pool, list[str]()
    real = pool._assign_requests_to_connections

    def watched() -> list[Any]:
        closing: list[Any] = real()
        out.extend(repr(c) for c in closing if not c.has_expired())
        return closing

    pool._assign_requests_to_connections = watched
    return out


def test_threads_on_one_client_keep_their_connections() -> None:
    with (
        _answering_together(20) as url,
        Client(api_key=KEY, base_url=url, timeout=110) as client,
        ThreadPoolExecutor(20) as threads,
    ):
        closed = _closed_as_surplus(client._transport._client)
        list(threads.map(lambda _: client._transport.request("GET", "/x"), range(20)))
        assert closed == []


def test_threads_on_one_deployment_client_keep_their_connections() -> None:
    with (
        _answering_together(40) as url,
        DeploymentClient(url, api_key=KEY, timeout=110) as client,
        ThreadPoolExecutor(40) as threads,
    ):
        closed = _closed_as_surplus(client._http)
        answers = list(threads.map(lambda _: client._http.get(f"{url}/x").status_code, range(40)))
        assert answers == [200] * 40
        assert closed == []


@pytest.mark.anyio
async def test_tasks_on_one_async_client_keep_their_connections() -> None:
    with _answering_together(20) as url:
        async with AsyncClient(api_key=KEY, base_url=url, timeout=110) as client:
            closed = _closed_as_surplus(client._transport._client)
            await asyncio.gather(*(client._transport.request("GET", "/x") for _ in range(20)))
            assert closed == []


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
