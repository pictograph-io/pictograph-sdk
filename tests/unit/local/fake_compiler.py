"""A stand-in for the workflow compiler an engine carries: its answers' shape, and nothing of how it makes them. The real one is
held to the platform's own answers where it is built."""

from __future__ import annotations

from typing import Any


def _entry(kept: dict[str, Any], model_id: str) -> dict[str, Any]:
    found: dict[str, Any] = kept[model_id]["entry"]
    return found


def compile_workflow(graph: Any, kept: dict[str, Any]) -> dict[str, Any]:
    nodes = graph["nodes"]
    blocks = [n for n in nodes if n["type"] == "model"]
    issues = [
        {
            "code": "loose",
            "message": f"{n['id']} is not connected.",
            "node_id": n["id"],
            "severity": "error",
        }
        for n in nodes
        if n.get("loose")
    ]
    if not blocks:
        return {"issues": issues, "why": "Add a Model block to run this workflow.", "bundle": None}
    if issues:
        return {"issues": issues, "why": issues[0]["message"], "bundle": None}
    missing = [n["config"]["model_id"] for n in blocks if n["config"]["model_id"] not in kept]
    if missing:
        return {"issues": [], "why": f"{missing[0]} is not on this device.", "bundle": None}
    look = next((n["config"] for n in nodes if n["type"] == "visualize"), None)
    models = [
        {
            "id": f"m{i}",
            "node_id": n["id"],
            "model_id": n["config"]["model_id"],
            "precision": n["config"].get("precision"),
        }
        for i, n in enumerate(blocks)
    ]
    spec = {"version": 1, "name": "workflow", "models": models, "nodes": [n["id"] for n in nodes]}
    mark = None if look is None else {"uri": look.get("watermark_gcs_uri")}
    return {
        "issues": [],
        "why": None,
        "bundle": {
            "spec": spec,
            "visualization": {"draw": {}},
            "models": models,
            "mark": mark,
            "events": [],
            "measures": [],
        },
    }


def deployment(kept: dict[str, Any]) -> dict[str, Any]:
    return {
        "spec": {
            "version": 1,
            "name": "session",
            "model": {"precision": kept["entry"]["precision"]},
        },
        "visualization": {
            "draw": {},
            "class_colors": (kept["look"] or {}).get("class_colors") or {},
        },
    }
