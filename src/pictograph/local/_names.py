"""What a person reads for a workflow's events in a log: an event's name, and a trigger's rule values as words.

A port of core's ``utils/prt_workflow.py`` ``event_name`` (and ``utils/live_log.py``'s, for a deployment's Active
capture) / ``rule_value_text`` / ``describe_rule_values`` / ``said_of`` / ``news_of`` / ``text_read`` and of its log pages'
``LogNames`` (the Logs tab's words, the SDK's and the CLI's): PRT keys each rule value ``<subject>[:<measure>][:<class>][:<metric>]``; a
measure is named (its spec id m0, m1 ... is no one's word), an event's own measure left to the event's name.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

_MEASURED_SUBJECTS = frozenset(
    {"line", "zone", "line_events", "zone_dwell_max", "zone_events", "dwell_events", "value"}
)
_CLASSED_SUBJECTS = frozenset({"class_count", "track_events"})


def event_name(kind: str, *, measure_name: str | None = None, class_name: str | None = None) -> str:
    """What a person reads for an event (the Logs tab, a webhook's payload, the editor's picker)."""
    if kind == "appearance":
        return f"Appearance · {class_name}" if class_name else "Appearance · any class"
    if kind == "condition":
        return "Condition true"
    if kind == "read":
        return "Text read"
    if kind == "passive":
        return "Passive capture"
    if kind == "active":
        return "Active capture"
    label = {"crossing": "Crossing", "entry": "Entry", "exit": "Exit", "dwell": "Dwell"}[kind]
    return f"{label} · {measure_name if measure_name is not None else ''}"


def _count_text(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.2f}"


def _some(n: str, one: str, many: str) -> str:
    return f"{n} {one if n == '1' else many}"


def with_unit(number: str, unit: str | None) -> str:
    """A number and its unit as the picture writes them: a percent sign and a degree stand at their number, a word after
    it."""
    if not unit:
        return number
    return f"{number}{'' if unit == '%' or unit.startswith('°') else ' '}{unit}"


def rule_value_text(
    key: str,
    value: float,
    measure_names: dict[str, str],
    own_measure: str | None = None,
    units: dict[str, str] | None = None,
    kind: str | None = None,
) -> str:
    """One rule value as words: "1 crossed", "car: 4 in view", "Gate: 12 crossed so far", "longest stay 4.2 s". A
    Calculate block's number is named as a measure is, with its unit (``units``); ``kind``: the event's - a Condition
    that asks each object fires for those that just became its case ("2 objects"), an appearance for those just seen
    ("2 new")."""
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
        "track_events": _some(n, "object", "objects") if kind == "condition" else f"{n} new",
        "class_count": f"{n} in view",
        "text": _some(n, "text matches", "texts match"),
        "text_events": _some(n, "new text", "new texts"),
    }
    if subject == "value":  # (PRT rounds it to its own decimals)
        number = f"{value:.4f}".rstrip("0").rstrip(".")
        return f"{measure_names.get(str(measure), measure)}: {with_unit(number, (units or {}).get(str(measure)))}"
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
    values: Any,
    measure_names: dict[str, str],
    own_measure: str | None = None,
    units: dict[str, str] | None = None,
    kind: str | None = None,
) -> str | None:
    """A trigger's rule values as one line of words (``rule_value_text`` each, " · " between); None when it has
    none."""
    if not isinstance(values, dict):
        return None
    parts = [
        rule_value_text(str(k), float(v), measure_names, own_measure, units, kind)
        for k, v in values.items()
        if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
    ]
    return " · ".join(parts) or None


#: What a workflow's Conditions' cases and Calculate blocks' numbers are called (core's ``graph_names``): ``conditions``
#: ``[{name, node_id, label, cases: [{handle, name}]}]``, each block's cases in the order a message counts them (from
#: 1) and last the one for none of them (0); ``calculated`` ``[{name, node_id, label, unit, decimals}]``.
GraphNames = dict[str, list[dict[str, Any]]]


def no_graph() -> GraphNames:
    return {"conditions": [], "calculated": []}


def said_of(message: Mapping[str, Any], names: GraphNames) -> dict[str, Any]:
    """A frame's (or an event's) answers in a person's words: ``conditions`` ``{"Queue": "Long"}``, ``calculated``
    ``{"Fill": 66.7}`` - each only where the message has one of its workflow's."""
    cases, numbers = message.get("conditions"), message.get("calculated")
    said: dict[str, str] = {}
    for c in names["conditions"]:
        n = cases.get(c["name"]) if isinstance(cases, dict) else None
        if isinstance(n, int) and not isinstance(n, bool) and 0 <= n < len(c["cases"]):
            said[c["label"]] = c["cases"][n - 1]["name"]
    values: dict[str, float] = {}
    for c in names["calculated"]:
        v = numbers.get(c["name"]) if isinstance(numbers, dict) else None
        if isinstance(v, int | float) and not isinstance(v, bool):
            values[c["label"]] = v
    return {
        **({"conditions": said} if said else {}),
        **({"calculated": values} if values else {}),
    }


def news_of(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The annotations an event is about (its ``objects``: their places in its record): the objects that just became a
    Condition's case, just appeared, or whose text was just read."""
    record = message.get("pictograph")
    anns = record.get("annotations") if isinstance(record, dict) else None
    at = message.get("objects")
    if not isinstance(anns, list) or not isinstance(at, list):
        return []
    return [
        anns[i]
        for i in at
        if isinstance(i, int)
        and not isinstance(i, bool)
        and 0 <= i < len(anns)
        and isinstance(anns[i], dict)
    ]


def text_read(message: Mapping[str, Any]) -> str | None:
    """What a Read block's event says was read: its objects' texts, or the whole picture's (its record's caption)."""
    texts = [
        a["attributes"]["text"]
        for a in news_of(message)
        if isinstance(a.get("attributes"), dict)
        and isinstance(a["attributes"].get("text"), str)
        and a["attributes"]["text"]
    ]
    record = message.get("pictograph")
    if not texts and isinstance(record, dict):
        texts = [t for t in [record.get("caption")] if isinstance(t, str) and t]
    return " · ".join(dict.fromkeys(texts)) or None


@dataclass(frozen=True)
class LogNames:
    """A log's names for its events (core's ``LogNames``): each trigger's event (``{trigger: {name, kind}}``), each
    measure's name by its spec id, each trigger's own measure, and what its graph's Conditions and numbers are called
    (:data:`GraphNames`). A bundle carries them (its ``events``, ``measures``, ``conditions`` and ``calculated``, as an
    endpoint's build does); none, and an event reads by its kind."""

    events: dict[str, dict[str, str]] = field(default_factory=dict)
    measures: dict[str, str] = field(default_factory=dict)
    own_measure: dict[str, str] = field(default_factory=dict)
    graph: GraphNames = field(default_factory=no_graph)

    def words(self, record: Mapping[str, Any]) -> str | None:
        """A record's rule values as a person reads them; of a Read block's event, what was read."""
        trigger = str(record.get("trigger") or "")
        kind = (self.events.get(trigger) or {}).get("kind") or trigger.rsplit("-", 1)[0]
        if kind == "read" and record.get("texts"):
            return " · ".join(record["texts"])
        return describe_rule_values(
            record.get("rule_values"),
            {**self.measures, **{c["name"]: c["label"] for c in self.graph["calculated"]}},
            self.own_measure.get(trigger),
            self.units(),
            kind,
        )

    def units(self) -> dict[str, str]:
        return {c["name"]: c["unit"] for c in self.graph["calculated"] if c.get("unit")}

    def answered(self, page: Mapping[str, Any]) -> dict[str, Any]:
        """A frames or an events page with what its workflow's Conditions and Calculate blocks are called (a page of a
        workflow that has none is as it was)."""
        return {**page, **{k: v for k, v in self.graph.items() if v}}

    def case(self, asked: str) -> tuple[str, int]:
        """One case of one Condition as its messages count it: ``asked`` is ``<Condition>:<case>``, each by its name or
        its id. ValueError, in words, for one the workflow does not have."""
        block, _, wanted = asked.rpartition(":")
        for c in self.graph["conditions"]:
            if block not in (c["label"], c["node_id"]):
                continue
            for n, one in enumerate(c["cases"]):
                if wanted in (one["name"], one["handle"]):
                    return str(c["name"]), (n + 1) % len(c["cases"])
        known = [
            f"{c['label']}:{one['name']}" for c in self.graph["conditions"] for one in c["cases"]
        ]
        raise ValueError(
            f"case is one of: {', '.join(known)}."
            if known
            else "This workflow has no Condition whose cases its log can be read by."
        )

    @classmethod
    def of(
        cls, events: Any, measures: Any, conditions: Any = None, calculated: Any = None
    ) -> LogNames:
        """The names in a bundle's ``events`` ([{trigger, name, kind, measure}]), ``measures`` ([{id, name}]),
        ``conditions`` and ``calculated`` - read as core reads an endpoint's build (``endpoint_log_names``)."""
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
            graph={
                "conditions": [c for c in conditions or [] if isinstance(c, dict)],
                "calculated": [c for c in calculated or [] if isinstance(c, dict)],
            },
        )


__all__ = [
    "GraphNames",
    "LogNames",
    "describe_rule_values",
    "event_name",
    "news_of",
    "no_graph",
    "rule_value_text",
    "said_of",
    "text_read",
]
