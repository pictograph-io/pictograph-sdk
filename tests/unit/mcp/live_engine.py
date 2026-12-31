"""The engine's live connection, served for real in a test and scripted by it: a WebSocket that says ``session`` to
whoever connects, then whatever the test says, and keeps what it is told - so the reader's own socket code runs exactly
as it does against an engine."""

from __future__ import annotations

import io
import json
import struct
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from PIL import Image
from websockets.sync.server import ServerConnection, serve

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def jpeg(color: str = "#406080", size: tuple[int, int] = (320, 180)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, "JPEG")
    return out.getvalue()


def until(true: Callable[[], Any], what: str, within: float = 5.0) -> Any:
    """What a condition answers once it answers anything."""
    end = time.monotonic() + within
    while time.monotonic() < end:
        found = true()
        if found:
            return found
        time.sleep(0.005)
    raise AssertionError(f"never: {what}")


class LiveEngine:
    """``session``: what this engine says of itself (``stills``: it has them)."""

    def __init__(self, **session: Any) -> None:
        self.session = {"engine": "pictograph-prt", "pictures": ["h264", "jpeg"], **session}
        self.state: dict[str, Any] = {"pictures": "jpeg", "overlay": True, "stream": True}
        self.told: list[dict[str, Any]] = []
        self.connections = 0
        self.port = 0
        self._clients: list[ServerConnection] = []
        self.origin: str | None = None

    def handle(self, ws: ServerConnection) -> None:
        self.origin = ws.request.headers.get("Origin") if ws.request else None
        ws.send(json.dumps({"type": "session", "session": self.session, "state": self.state}))
        self._clients.append(ws)
        self.connections += 1
        for message in ws:
            self.told.append(json.loads(message))

    def say(self, *messages: dict[str, Any]) -> None:
        for m in messages:
            for ws in self._clients:
                ws.send(json.dumps(m))

    def picture(
        self,
        index: int,
        body: bytes | None = None,
        *,
        size: tuple[int, int] = (320, 180),
        video: int = 0,
    ) -> None:
        for ws in self._clients:
            ws.send(struct.pack("<4I", index, *size, video) + (body or jpeg(size=size)))

    def cut(self) -> None:
        """The connection drops, the engine lives."""
        clients, self._clients = self._clients, []
        for ws in clients:
            ws.close_socket()

    def run(self, state: str, run: str = "r1", **more: Any) -> None:
        self.say({"type": "run", "state": state, "run": run, **more})

    def frame(self, i: int, *seen: tuple[str, int, float, float], fps: float = 10.0) -> None:
        """A frame at ``i / fps`` with objects (name, track, x, y) - their boxes' centres, in fractions."""
        self.say(frame(i, *seen, fps=fps))


def frame(i: int, *seen: tuple[str, int, float, float], fps: float = 10.0) -> dict[str, Any]:
    return {
        "type": "frame",
        "frame": i,
        "pts": i / fps,
        "pictograph": {
            "image_width": 1000,
            "image_height": 500,
            "annotations": [
                {
                    "name": name,
                    "type": "bbox",
                    "confidence": 0.9,
                    "bounding_box": {"x": x * 1000 - 50, "y": y * 500 - 50, "w": 100, "h": 100},
                    "attributes": {"track_id": str(track)},
                }
                for name, track, x, y in seen
            ],
        },
    }


@contextmanager
def live_engine(**session: Any) -> Iterator[LiveEngine]:
    engine = LiveEngine(**session)
    server = serve(engine.handle, "127.0.0.1", 0)
    engine.port = server.socket.getsockname()[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield engine
    finally:
        server.shutdown()


def session_of(
    engine: LiveEngine, *, spec: dict[str, Any] | None = None, events: Any = None
) -> Any:
    """The hub's session of it, as the reader reads one."""
    ended: list[Any] = []
    session = SimpleNamespace(
        ws=f"ws://127.0.0.1:{engine.port}/ws?token=t",
        alive=True,
        error=None,
        bundle=SimpleNamespace(
            manifest={"events": events},
            spec=lambda: spec or {},
            classes=lambda: [{"name": n, "color": "#ed3e49"} for n in ("car", "person", "dog")],
            skeletons=dict,
        ),
        ended=ended,
        reaches=lambda _source: True,
    )

    def end(session: Any) -> None:
        ended.append(session)
        session.alive = False

    session.hub = SimpleNamespace(sessions=SimpleNamespace(end_session=end))
    return session
