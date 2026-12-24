"""A stand-in for pictograph-local-engine in the SDK's tests: its words, its stdout lines, its loopback server (HTTP
and the live WebSocket) and its log - the protocol of pictograph-local's README - with none of its inference.

    fake_engine.py version | cameras | run --bundle DIR [--source S] [--headless] [--keep-open] ...

What it does is steered by its environment:

    FAKE_ENGINE_FRAMES    frames a run gives before it ends (default 6)
    FAKE_ENGINE_FPS       how fast (default 60)
    FAKE_ENGINE_FAIL      "open": the session cannot open; "run": every run fails as it opens
    FAKE_ENGINE_ACCESS    what `cameras` says of camera access (default "authorized")
    FAKE_ENGINE_VERSION   a version for `version` to say (default: none, as the engine says none)
    FAKE_ENGINE_MISSING   resource bundles `version` says are not beside it (comma-separated)
    FAKE_ENGINE_PREPARE   "fail": `prepare` says why it cannot and exits 1
    FAKE_ENGINE_ARGV      a file the engine writes its words, whether it was handed a token and its source's
                          environment (PICTOGRAPH_LOCAL_SOURCE, read as the CUDA engine reads it with no --source) to
    FAKE_ENGINE_WAIT_S    seconds it takes to open (the models' load)
    FAKE_ENGINE_CRASH_S   seconds after it starts that it dies (exit 134, as an abort: nothing more said)
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import signal
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from logwriter import RunWriter, envelope, now_iso

FLAGS = {"headless", "frames", "once", "reconnect", "keep-open", "exit-on-stdin-close"}
_print = threading.Lock()


def say(value: dict[str, Any]) -> None:
    with _print:
        sys.stdout.write(json.dumps(value, sort_keys=True) + "\n")
        sys.stdout.flush()


def fail(message: str, code: int) -> None:
    say({"type": "error", "message": message})
    sys.stderr.write(f"pictograph-local-engine: {message}\n")
    sys.stderr.flush()
    os._exit(code)


def words(argv: list[str]) -> tuple[dict[str, str], set[str]]:
    values: dict[str, str] = {}
    flags: set[str] = set()
    rest = iter(argv)
    for word in rest:
        if not word.startswith("--"):
            fail(f"unexpected word {word}", 2)
        name = word[2:]
        if name in FLAGS:
            flags.add(name)
        else:
            value = next(rest, None)
            if value is None:
                fail(f"--{name} needs a value", 2)
            values[name] = str(value)
    return values, flags


def ts_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Session:
    def __init__(self, bundle: Path, values: dict[str, str], flags: set[str]) -> None:
        manifest = json.loads((bundle / "bundle.json").read_text())
        self.kind, self.name = manifest["kind"], manifest["name"]
        self.models = manifest.get("models") or []
        self.model_name = (
            (self.models[0] or {}).get("name", self.name) if self.models else self.name
        )
        self.values, self.flags = values, flags
        self.serve_pages = "headless" not in flags
        self.keep_open = "keep-open" in flags
        self.frames_out = "frames" in flags
        self.log_root = Path(values["log-dir"]) if "log-dir" in values else None
        self.token = os.environ.get("PICTOGRAPH_LOCAL_TOKEN") or None
        self.allowed = [
            o.strip().lower() for o in values.get("allow-origin", "").split(",") if o.strip()
        ]
        self.frames = int(os.environ.get("FAKE_ENGINE_FRAMES", "6"))
        self.fps = float(os.environ.get("FAKE_ENGINE_FPS", "60"))
        self.controls: dict[str, Any] = {
            "overlay": True,
            "stream": True,
            "confidence": float(values["confidence"]) if "confidence" in values else None,
            "run": None,
            "source": None,
        }
        self.clients: list[Any] = []
        self.lock = threading.Lock()
        self.last_run: str | None = None
        self.exiting = False
        self.pending: str | None = None
        self.stop_run = threading.Event()
        self.wake = threading.Event()
        self.runs: list[dict[str, Any]] = []
        self.port = 0
        self.server: Any = None

    # ---------------------------------------------------------------------------------------------- what it says

    def info(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "engine": "pictograph-prt",
            "version": "0.1.0",
            "accelerator": "silicon",
            "models": [
                {
                    "name": m.get("name"),
                    "compute_units": m.get("compute_units"),
                    "precision": m.get("precision") or "",
                }
                for m in self.models
            ],
            "log": str(self.log_root or ""),
        }

    def state(self) -> dict[str, Any]:
        return dict(self.controls)

    def broadcast(self, message: str | bytes) -> None:
        with self.lock:
            clients = list(self.clients)
        for ws in clients:
            with contextlib.suppress(Exception):
                ws.send(message)

    def announce(self, value: dict[str, Any]) -> None:
        text = json.dumps(value, sort_keys=True)
        self.last_run = text
        say(value)
        self.broadcast(text)

    # ---------------------------------------------------------------------------------------------- the server

    def listen(self) -> None:
        from websockets.sync.server import serve

        def process_request(connection: Any, request: Any) -> Any:
            host = (request.headers.get("Host") or "").lower()
            if host not in (f"127.0.0.1:{self.port}", f"localhost:{self.port}"):
                return connection.respond(403, "forbidden host\n")
            path, _, query = request.path.partition("?")
            given = parse_qs(query).get("token", [None])[0] or request.headers.get(
                "X-Pictograph-Local"
            )
            if self.token and given != self.token:
                return connection.respond(401, "token required\n")
            if path == "/ws":
                origin = request.headers.get("Origin")
                own = (f"http://127.0.0.1:{self.port}", f"http://localhost:{self.port}")
                if (
                    origin is not None
                    and origin.lower() not in own
                    and origin.lower() not in self.allowed
                ):
                    return connection.respond(403, "forbidden origin\n")
                return None
            if path == "/api/session":
                return connection.respond(
                    200, json.dumps({"session": self.info(), "state": self.state()})
                )
            if path == "/api/stats":
                return connection.respond(200, "{}")
            if path == "/api/cameras":
                return connection.respond(
                    200, json.dumps([{"index": 0, "id": "fake-0", "name": "Fake Camera"}])
                )
            return connection.respond(404, "")

        def handler(ws: Any) -> None:
            with self.lock:
                self.clients.append(ws)
            ws.send(json.dumps({"type": "session", "session": self.info(), "state": self.state()}))
            if self.last_run:
                ws.send(self.last_run)
            try:
                for message in ws:
                    if isinstance(message, str):
                        self.control(message)
            except Exception:
                pass
            finally:
                with self.lock:
                    if ws in self.clients:
                        self.clients.remove(ws)

        self.server = serve(
            handler, "127.0.0.1", int(self.values.get("port", "0")), process_request=process_request
        )
        self.port = self.server.socket.getsockname()[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        say(
            {
                "type": "ready",
                "url": f"http://127.0.0.1:{self.port}/",
                "ws": f"ws://127.0.0.1:{self.port}/ws",
                "port": self.port,
            }
        )

    def control(self, text: str) -> None:
        try:
            message = json.loads(text)
        except ValueError:
            return
        kind = message.get("type")
        if kind == "source" and isinstance(message.get("source"), str) and not self.exiting:
            self.pending = message["source"]
            self.stop_run.set()
            self.wake.set()
        elif kind == "stop":
            self.stop_run.set()
        elif kind == "confidence" and isinstance(message.get("value"), int | float):
            self.controls["confidence"] = float(message["value"])
        elif kind in ("overlay", "stream") and isinstance(message.get("on"), bool):
            self.controls[kind] = message["on"]
        else:
            return
        self.broadcast(json.dumps({"type": "state", "state": self.state()}))

    def end(self) -> None:
        self.exiting = True
        self.pending = None
        self.stop_run.set()
        self.wake.set()

    # ---------------------------------------------------------------------------------------------- runs

    def run_once(self, source: str, run_id: str) -> None:
        self.announce({"type": "run", "state": "opening", "run": run_id, "source": source})
        if os.environ.get("FAKE_ENGINE_FAIL") == "run" or source.startswith("missing"):
            error = f"could not open {source}: no such file"
            self.runs.append({"run": run_id, "error": error})
            self.announce(
                {"type": "run", "state": "failed", "run": run_id, "source": source, "error": error}
            )
            return
        writer = RunWriter(self.log_root / run_id) if self.log_root is not None else None
        session_id = f"local-{self.kind}-{self.name}"
        self.controls.update(run=run_id, source=source)
        self.announce({"type": "run", "state": "running", "run": run_id, "source": source})
        started = time.time()
        self.stop_run.clear()
        frames: list[dict[str, Any]] = []
        seq = {"frames": 0, "stats": 0}
        count = 0
        for i in range(self.frames):
            if self.stop_run.is_set() or self.exiting:
                break
            now_ns = time.time_ns()
            frame = {
                "type": "frame",
                "schema": 2,
                "engine": "pictograph-prt",
                "version": "0.1.0",
                "pipeline": f"local-{self.name}",
                "source": "local",
                "frame": i,
                "pts": round(i / 30, 6),
                "ts": ts_now(),
                "capture_ns": now_ns - 20_000_000,
                "latency_ms": {"total": 20.5, "engine": 20.0, "inference": 19.5},
                "model": {"name": self.model_name, "task": "object_detection"},
                "pictograph": {
                    "image": f"local-{i:09d}.jpg",
                    "image_width": 1280,
                    "image_height": 720,
                    "image_tags": [],
                    "annotation_count": 2,
                    "annotations": [
                        {
                            "id": f"a-{i}",
                            "name": "car",
                            "type": "bbox",
                            "bounding_box": {"x": 10.0, "y": 20.0, "w": 30.0, "h": 40.0},
                            "confidence": 0.9,
                            "attributes": {"track_id": "1"},
                        },
                        {
                            "id": f"b-{i}",
                            "name": "person",
                            "type": "bbox",
                            "bounding_box": {"x": 50.0, "y": 60.0, "w": 10.0, "h": 30.0},
                            "confidence": 0.4,
                        },
                    ],
                },
            }
            count += 1
            frames.append(frame)
            text = json.dumps(frame)
            if self.frames_out:
                say(frame)
            self.broadcast(text)
            if self.controls["overlay"]:
                self.broadcast(json.dumps({"type": "look", "frame": i, "draw": [{"op": "box"}]}))
            if self.controls["stream"]:
                self.broadcast(
                    i.to_bytes(4, "little")
                    + (1280).to_bytes(4, "little")
                    + (720).to_bytes(4, "little")
                    + bytes(4)
                    + b"\xff\xd8fake\xff\xd9"
                )
            if writer is not None and len(frames) >= 3:
                seq["frames"] += 1
                writer.append(
                    envelope("frames", seq["frames"], frames, session=session_id, run=run_id),
                    now_iso(),
                )
                frames = []
                seq["stats"] += 1
                stats = {
                    "type": "stats",
                    "engine": "pictograph-prt",
                    "pipeline": f"local-{self.name}",
                    "ts_ns": time.time_ns(),
                    "sources": [
                        {
                            "id": "local",
                            "frames": count,
                            "inferred": count,
                            "detections": 2 * count,
                            "events": 0,
                            "pts": round(i / 30, 3),
                            "track_fps": 30.0,
                        }
                    ],
                }
                writer.append(
                    envelope("stats", seq["stats"], [stats], session=session_id, run=run_id),
                    now_iso(),
                )
            if count % 2 == 0:
                line = {
                    "type": "run_stats",
                    "run": run_id,
                    "frames": count,
                    "results_per_second": self.fps,
                    "dropped": 0,
                    "thermal": 0,
                    "slowed": False,
                    "pages": len(self.clients),
                    "latency_ms": {"p50": 20.5, "p90": 21.0, "p99": 22.0, "max": 22.5},
                    "times_ms": {
                        "read": 0.3,
                        "preprocess": 1.0,
                        "network": 18.0,
                        "decode": 0.1,
                        "analytics": 0.1,
                        "look": 0.1,
                        "total": 20.0,
                    },
                }
                say(line)
                self.broadcast(json.dumps(line))
            time.sleep(1.0 / self.fps)
        if writer is not None and frames:
            seq["frames"] += 1
            writer.append(
                envelope("frames", seq["frames"], frames, session=session_id, run=run_id), now_iso()
            )
        seconds = max(time.time() - started, 1e-6)
        summary = {
            "run": run_id,
            "kind": self.kind,
            "name": self.name,
            "source": source,
            "started_at": _dt.datetime.fromtimestamp(started, _dt.timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "ended_at": now_iso(),
            "frames": count,
            "seconds": seconds,
            "results_per_second": count / seconds,
            "latency_ms": {"p50": 20.5, "p90": 21.0, "p99": 22.0, "max": 22.5},
            "engine": {"engine": "pictograph-prt", "version": "0.1.0", "accelerator": "silicon"},
            "models": self.models,
        }
        if writer is not None:
            writer.close(summary)
        self.runs.append(summary)
        self.controls.update(run=None, source=None)
        self.announce({"type": "run", "state": "ended", "run": run_id, "summary": summary})

    def serve(self) -> int:
        next_source = self.values.get("source")
        next_id = self.values.get("run-id")
        if "seconds" in self.values:
            timer = threading.Timer(float(self.values["seconds"]), self.end)
            timer.daemon = True
            timer.start()
        while not self.exiting:
            source = next_source or self.pending
            if source:
                next_source, self.pending = None, None
                self.run_once(source, next_id or f"{int(time.time())}-{uuid.uuid4().hex[:8]}")
                next_id = None
                if self.pending is not None or self.keep_open:
                    continue
                break
            if not self.keep_open:
                break
            self.announce({"type": "run", "state": "idle"})
            self.wake.clear()
            # while idle, the pages holding the session once a second (the real engine's `pages` line)
            while not self.wake.wait(timeout=1.0):
                say({"type": "pages", "pages": len(self.clients)})
        if self.server is not None:
            self.server.shutdown()
        return 1 if self.runs and all(r.get("error") for r in self.runs) else 0


def signature() -> dict[str, str]:
    """What this engine signs a program it made ready with."""
    return {"engine": os.environ.get("FAKE_ENGINE_VERSION", "0"), "os": "Version 27.2"}


def main(argv: list[str]) -> None:
    crash = os.environ.get("FAKE_ENGINE_CRASH_S")
    if crash:
        threading.Timer(float(crash), lambda: os._exit(134)).start()
    if len(argv) < 2:
        fail("say a command: run, bundle, cameras or version", 2)
    command = argv[1]
    if command == "prepare":
        values, _flags = words(argv[2:])
        if os.environ.get("FAKE_ENGINE_ARGV"):
            Path(os.environ["FAKE_ENGINE_ARGV"]).write_text(json.dumps({"argv": argv}))
        if os.environ.get("FAKE_ENGINE_PREPARE") == "fail":
            fail("street's program did not answer as the trained model does here", 1)
        say(
            {
                "type": "proof",
                "model": "street",
                "passed": True,
                "kind": "answer",
                "words": "3 of 3 sure detections",
            }
        )
        if values.get(
            "programs"
        ):  # as the engine does: each program kept once, signed by who made it ready
            manifest = json.loads((Path(values["bundle"]) / "bundle.json").read_text())
            for model in manifest["models"]:
                place = Path(values["programs"]) / str(model.get("sha256"))
                place.mkdir(parents=True, exist_ok=True)
                (place / "prepared.json").write_text(json.dumps(signature()))
        say({"type": "prepared", "models": ["street"], "ms": 6871.8})
        return
    if command == "version":
        line = {"type": "version", "engine": "pictograph-local-engine", "accelerator": "silicon"}
        line["prepared"] = signature()
        if os.environ.get("FAKE_ENGINE_VERSION"):
            line["version"] = os.environ["FAKE_ENGINE_VERSION"]
        if os.environ.get("FAKE_ENGINE_MISSING"):
            line["missing"] = os.environ["FAKE_ENGINE_MISSING"].split(",")
        say(line)
        return
    if command == "cameras":
        say(
            {
                "type": "cameras",
                "access": os.environ.get("FAKE_ENGINE_ACCESS", "authorized"),
                "cameras": [{"index": 0, "id": "fake-0", "name": "Fake Camera"}],
            }
        )
        return
    if command == "frame":
        values, _flags = words(argv[2:])
        source = values.get("source") or os.environ.get("PICTOGRAPH_LOCAL_SOURCE")
        if source == "camera:9":
            fail("camera:9 is not on this device", 1)
        Path(values["out"]).write_bytes(b"\xff\xd8a frame of " + str(source).encode())
        say({"type": "frame", "width": 1280, "height": 720, "bytes": 1})
        return
    if command != "run":
        fail(f"unknown command {command}: run, bundle, cameras or version", 2)
    values, flags = words(argv[2:])
    if os.environ.get("FAKE_ENGINE_ARGV"):
        Path(os.environ["FAKE_ENGINE_ARGV"]).write_text(
            json.dumps(
                {
                    "argv": argv,
                    "token": bool(os.environ.get("PICTOGRAPH_LOCAL_TOKEN")),
                    "source_env": os.environ.get("PICTOGRAPH_LOCAL_SOURCE"),
                }
            )
        )
    if "source" not in values and os.environ.get("PICTOGRAPH_LOCAL_SOURCE"):
        # the CUDA engine's way: a source Docker passes by name, its value in the environment (never an argument)
        values["source"] = os.environ["PICTOGRAPH_LOCAL_SOURCE"]
    if "bundle" not in values:
        fail("--bundle is required", 2)
    if "source" not in values and "keep-open" not in flags:
        fail("--source is required unless --keep-open", 2)
    if "keep-open" in flags and "headless" in flags:
        fail("--keep-open needs the server (not --headless)", 2)
    bundle = Path(values["bundle"])
    if not (bundle / "bundle.json").is_file():
        fail(f"{bundle} holds no bundle.json: pull or create the run first", 1)
    if os.environ.get("FAKE_ENGINE_FAIL") == "open":
        fail("this bundle's spec holds a stage this engine cannot run yet", 1)
    # A platform's program proven as it is first compiled (the real engine's `proof` line): `passed`, `tensors`
    # (inconclusive: said, and run) or `answer` (it answered otherwise: refused, before the server listens).
    proof = os.environ.get("FAKE_ENGINE_PROOF")
    if proof:
        verdicts = {
            "passed": (True, "answer", "100.0% of the reference's boxes within 5%"),
            "tensors": (
                False,
                "tensors",
                "the reference shows nothing it is sure of: held by its tensors",
            ),
            "answer": (False, "answer", "2 of 9 boxes where the trained model put them"),
        }
        passed, kind, said = verdicts[proof]
        said = os.environ.get("FAKE_ENGINE_PROOF_WORDS", said)
        say(
            {
                "type": "proof",
                "model": "Street detector",
                "passed": passed,
                "kind": kind,
                "words": said,
            }
        )
        if not passed and kind != "tensors":
            fail(f"Street detector did not answer as the trained model does here: {said}", 1)
    time.sleep(float(os.environ.get("FAKE_ENGINE_WAIT_S", "0")))
    session = Session(bundle, values, flags)
    if session.serve_pages:
        session.listen()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: session.end())
    if "exit-on-stdin-close" in flags:

        def watch() -> None:
            with contextlib.suppress(Exception):
                while sys.stdin.buffer.read(1):
                    pass
            session.end()

        threading.Thread(target=watch, daemon=True).start()
    os._exit(session.serve())


if __name__ == "__main__":
    main(sys.argv)
