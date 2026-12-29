"""Helpers for Pictograph local's tests: a bundle as a pull leaves one, PRT's frame message, a run's log written as the
engine writes it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pictograph.local import LocalHome, _doctor
from tests.unit.local.logwriter import RunWriter, envelope

HERE = Path(__file__).resolve().parent
FAKE_ENGINE = HERE / "fake_engine.py"
FAKE_COMPILER = HERE / "fake_compiler.py"

#: The device as the code reads it, kept before any test stands a Mac in for it (conftest's ``_a_mac``).
REAL_DEVICE = _doctor.device

MAC = {
    "system": "macOS",
    "macos": "27.2",
    "arch": "arm64",
    "chip": "Apple M2 Pro",
    "apple_silicon": True,
}


def make_bundle(
    home: LocalHome,
    kind: str = "deployment",
    name: str = "street",
    *,
    accelerator: str | None = "silicon",
    visualization: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    model_id: str | None = None,
    sha256: str = "a" * 64,
    extra: dict[str, Any] | None = None,
) -> Path:
    """A bundle as a pull leaves one (its model folder holds no real program: the fake engine reads none). ``model_id``: its
    model's on the platform."""
    folder = home.kind_dir(kind) / name
    (folder / "models" / "street-detector" / "model.mlpackage").mkdir(parents=True)
    manifest: dict[str, Any] = {
        "version": 1,
        "kind": kind,
        "name": name,
        "spec": "spec.json",
        "configs": "configs.json",
        "visualization": "visualization.json",
        "settings": "settings.json",
        "models": [
            {
                "name": "street-detector",
                "coreml": "models/street-detector/model.mlpackage",
                "compute_units": "cpuAndNeuralEngine",
                "precision": "fp16",
                "version": 3,
                "model_type": "object_detection",
                "architecture": "RF-DETR Nano",
                "dir": "models/street-detector",
                "sha256": sha256,
                **({"model_id": model_id, "id": "model"} if model_id else {}),
            }
        ],
        "source": {"type": kind, "id": "dep-1", "name": "Street"},
        "pulled_at": "2026-11-29T10:00:00Z",
        "precision": "fp16",
        **({"accelerator": accelerator} if accelerator else {}),
        **(extra or {}),
    }
    (folder / "bundle.json").write_text(json.dumps(manifest))
    (folder / "spec.json").write_text(json.dumps({"version": 1, "name": f"local-{name}"}))
    (folder / "configs.json").write_text(
        json.dumps(
            [{"_pictograph": {"class_names": ["car", "person"], "model_type": "object_detection"}}]
        )
    )
    look = (
        visualization
        if visualization is not None
        else {
            "draw": {},
            "class_seed": ["car", "person"],
            "class_colors": {"car": "#ed3e49", "person": "#00e5ff"},
        }
    )
    (folder / "visualization.json").write_text(json.dumps(look))
    if settings is not None:
        (folder / "settings.json").write_text(json.dumps(settings))
    return folder


def frame_record(
    i: int,
    ts: str,
    *,
    annotations: list[dict[str, Any]] | None = None,
    capture_ns: int | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """A frame message as PRT writes one (schema 2)."""
    anns = (
        annotations
        if annotations is not None
        else [
            {
                "id": f"a{i}",
                "name": "car",
                "type": "bbox",
                "bounding_box": {"x": 1, "y": 2, "w": 3, "h": 4},
                "confidence": 0.9,
                "attributes": {"track_id": "7"},
            },
            {
                "id": f"b{i}",
                "name": "person",
                "type": "bbox",
                "bounding_box": {"x": 5, "y": 6, "w": 7, "h": 8},
                "confidence": 0.4,
            },
        ]
    )
    record: dict[str, Any] = {
        "type": "frame",
        "schema": 2,
        "engine": "pictograph-prt",
        "version": "0.1.0",
        "pipeline": "local-street",
        "source": "local",
        "frame": i,
        "pts": i / 30,
        "ts": ts,
        "latency_ms": {"total": 20.0 + i, "engine": 19.0, "inference": 18.0},
        "model": {"name": "street-detector", "task": "object_detection"},
        "pictograph": {
            "image": f"local-{i:09d}.jpg",
            "image_width": 1280,
            "image_height": 720,
            "image_tags": [],
            "annotation_count": len(anns),
            "annotations": anns,
        },
    }
    if capture_ns is not None:
        record["capture_ns"] = capture_ns
    record.update(extra)
    return record


def write_run(
    home: LocalHome,
    run: str,
    batches: list[tuple[dict[str, Any], str]],
    *,
    kind: str = "deployment",
    name: str = "street",
    summary: dict[str, Any] | None = None,
) -> Path:
    """A run's log written as the engine writes one: each (envelope, at) a batch."""
    folder = home.logs_dir(kind, name) / run
    writer = RunWriter(folder)
    for env, at in batches:
        writer.append(env, at)
    writer.close(summary)
    return folder


__all__ = ["FAKE_ENGINE", "MAC", "envelope", "frame_record", "make_bundle", "write_run"]
