"""What a person reads for a workflow's events in a log: an event's name, and a trigger's rule values as words.

A port of core's ``utils/prt_workflow.py`` ``event_name`` (and ``utils/live_log.py``'s, for a deployment's Active
capture) / ``rule_value_text`` / ``describe_rule_values`` (the Logs
tab's words, the SDK's and the CLI's): PRT keys each rule value ``<subject>[:<measure>][:<class>][:<metric>]``; a
measure is named (its spec id m0, m1 ... is no one's word), an event's own measure left to the event's name.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

_MEASURED_SUBJECTS = frozenset(
    {"line", "zone", "line_events", "zone_dwell_max", "zone_events", "dwell_events"}
)
_CLASSED_SUBJECTS = frozenset({"class_count", "track_events"})


def event_name(kind: str, *, measure_name: str | None = None, class_name: str | None = None) -> str:
    """What a person reads for an event (the Logs tab, a webhook's payload, the editor's picker)."""
    if kind == "appearance":
        return f"Appearance · {class_name}" if class_name else "Appearance · any class"
    if kind == "condition":
        return "Condition true"
    if kind == "passive":
        return "Passive capture"
    if kind == "active":
        return "Active capture"
    label = {"crossing": "Crossing", "entry": "Entry", "exit": "Exit", "dwell": "Dwell"}[kind]
    return f"{label} · {measure_name if measure_name is not None else ''}"


def _count_text(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.2f}"


def rule_value_text(
    key: str, value: float, measure_names: dict[str, str], own_measure: str | None = None
) -> str:
    """One rule value as words: "1 crossed", "car: 4 in view", "Gate: 12 crossed so far", "longest stay 4.2 s"."""
    subject, *rest = key.split(":")
    measure = cls = metric = None
    if subject in _MEASURED_SUBJECTS and rest:
        measure, metric = rest[0], (rest[1] if len(rest) > 1 else None)
    elif subject in _CLASSED_SUBJECTS:
        cls = ":".join(rest) or None
    elif subject == "detection_size":
        cls, metric = (rest[0], rest[1]) if len(rest) > 1 else (None, rest[0] if rest else None)
    n, secs = _count_text(value), f"{value:.1f} s"
    by_metric: dict[str, dict[str | None, str]] = {
        "line_events": {"in": f"{n} crossed in", "out": f"{n} crossed out", None: f"{n} crossed"},
        "zone_events": {"in": f"{n} entered", "out": f"{n} left", None: f"{n} entered or left"},
        "line": {
            "in": f"{n} crossed in so far",
            "out": f"{n} crossed out so far",
            None: f"{n} crossed so far",
        },
        "zone": {
            "in": f"{n} entered so far",
            "out": f"{n} left so far",
            "avg_time": f"average stay {secs}",
            "total_time": f"{secs} inside in all",
            None: f"{n} inside",
        },
        "detection_size": {"pct": f"largest box {n}% of the frame", None: f"largest box {n} px"},
    }
    fixed = {
        "dwell_events": f"{n} stayed its minimum",
        "zone_dwell_max": f"longest stay {secs}",
        "track_events": f"{n} new",
        "class_count": f"{n} in view",
    }
    if subject in by_metric:
        forms = by_metric[subject]
        phrase = forms.get(metric, forms[None])
    elif subject in fixed:
        phrase = fixed[subject]
    else:
        return f"{key} {n}"  # a subject this module does not know: as PRT wrote it
    if cls:
        return f"{cls}: {phrase}"
    if measure and measure != own_measure:
        return f"{measure_names.get(measure, measure)}: {phrase}"
    return phrase


def describe_rule_values(
    values: Any, measure_names: dict[str, str], own_measure: str | None = None
) -> str | None:
    """A trigger's rule values as one line of words (``rule_value_text`` each, " · " between); None when it has
    none."""
    if not isinstance(values, dict):
        return None
    parts = [
        rule_value_text(str(k), float(v), measure_names, own_measure)
        for k, v in values.items()
        if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
    ]
    return " · ".join(parts) or None


@dataclass(frozen=True)
class LogNames:
    """A log's names for its events (core's ``LogNames``): each trigger's event (``{trigger: {name, kind}}``), each
    measure's name by its spec id, and each trigger's own measure. A bundle carries them (its ``events`` and
    ``measures``, as an endpoint's build does); none, and an event reads by its kind."""

    events: dict[str, dict[str, str]] = field(default_factory=dict)
    measures: dict[str, str] = field(default_factory=dict)
    own_measure: dict[str, str] = field(default_factory=dict)

    @classmethod
    def of(cls, events: Any, measures: Any) -> LogNames:
        """The names in a bundle's ``events`` ([{trigger, name, kind, measure}]) and ``measures`` ([{id, name}]) -
        read as core reads an endpoint's build (``endpoint_log_names``)."""
        evs = [e for e in (events or []) if isinstance(e, dict) and e.get("trigger")]
        return cls(
            events={
                str(e["trigger"]): {
                    "name": str(e.get("name") or ""),
                    "kind": str(e.get("kind") or ""),
                }
                for e in evs
            },
            measures={
                str(m["id"]): str(m.get("name") or m["id"])
                for m in (measures or [])
                if isinstance(m, dict) and m.get("id")
            },
            own_measure={str(e["trigger"]): str(e["measure"]) for e in evs if e.get("measure")},
        )


__all__ = ["LogNames", "describe_rule_values", "event_name", "rule_value_text"]
