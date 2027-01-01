"""Workflows for an agent: what one can be made of and how one stands (``workflow_look``), one made or changed
(``workflow``), and what a deployment or a workflow has recorded (``history``).

A graph travels as JSON with names where the platform keeps ids: a model's, an alert channel's. The platform checks the
whole of it before anything is saved, so an agent hears every mistake at once, each on its block.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import re
from collections import Counter
from itertools import islice
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import Field

from pictograph.exceptions import NotFoundError
from pictograph.mcp._desk import DOWN, ToldError, attempt
from pictograph.mcp._money import Plan, Started
from pictograph.mcp._say import count, letters, listed

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

    from pictograph.mcp._desk import Desk
    from pictograph.mcp._models import ModelTools
    from pictograph.models.live_log import LogRecord, LogSummary
    from pictograph.models.workflow import (
        Workflow,
        WorkflowIssue,
        WorkflowNodeCard,
        WorkflowNodeCatalog,
        WorkflowNodeField,
        WorkflowTemplate,
    )
    from pictograph.resources.deployments import Deployments
    from pictograph.resources.workflows import Workflows

#: The blocks that run a model, named in a graph as ``{"model": "dock-people"}``.
MODEL_BLOCKS = frozenset({"model", "read"})
#: The blocks Pictograph's servers do: silent in a run on this device.
SERVED = {"ask": "Ask", "alert": "Alert"}
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
#: Where the editor draws a block nobody placed: a row for each step from the Source.
_ROW, _COLUMN, _MIDDLE, _TOP = 125, 260, 280, 40
#: The most events read to name a log's triggers, and to count a log kept on this device.
_NAMED, _COUNTED = 200, 50_000
#: At most this many buckets of a history are written out.
_BUCKETS = 48
#: What an agent asks a log's events by, and how a log writes the same.
_KINDS = {
    "line_crossing": "crossing",
    "zone_entry": "entry",
    "zone_exit": "exit",
    "dwell": "dwell",
    "appearance": "appearance",
    "text_read": "read",
    "condition": "condition",
    "answer": "answer",
}

RecordedEvent = Literal[
    "line_crossing",
    "zone_entry",
    "zone_exit",
    "dwell",
    "appearance",
    "text_read",
    "condition",
    "answer",
]


class WorkflowTools:
    def __init__(self, desk: Desk, models: ModelTools) -> None:
        self._desk = desk
        self._models = models
        self._catalog: WorkflowNodeCatalog | None = None

    # ------------------------------------------------------------------------------------------------------- reading

    def workflow_look(
        self,
        name: Annotated[
            str | None,
            Field(description="A workflow, by name. Default: what one can be made of."),
        ] = None,
        block: Annotated[
            str | None,
            Field(description="One block's settings, such as measure, condition or alert."),
        ] = None,
    ) -> str:
        """See how a workflow is built, or what one can be built of: the ready-made ones, the blocks, one block's
        settings, and where alerts can go. In a workflow each block works on what is connected to it: a model finds, the
        next ones follow, count, read, decide, ask and alert. Read this before calling workflow."""
        if block is not None:
            return self._card(block)
        if name is None:
            return self._offer()
        flow = self._desk.client.workflows.get(name)
        issues = [i for i in flow.validation or () if i.severity == "error"]
        end = flow.endpoint
        place = "in the cloud" if end is not None and end.environment == "cloud" else "on the edge"
        said = [
            f"{flow.name} runs {place}. {'Ready to run.' if not issues else count(len(issues), 'thing') + ' to fix:'}",
            *_issues(issues),
            "",
            self._written(flow.graph),
            "",
            f"To change it: workflow({flow.name!r}, graph=..., replace=true), with the whole graph.",
        ]
        return "\n".join(said)

    def _nodes(self) -> WorkflowNodeCatalog:
        if self._catalog is None:
            self._catalog = self._desk.client.workflows.nodes()
        return self._catalog

    def _offer(self) -> str:
        """The ready-made workflows, the blocks, and the channels alerts can go to."""
        templates = [t for t in self._desk.client.workflows.templates() if t.graph.get("nodes")]
        ready = [t for t in templates if t.sample is not None]
        rest = [t for t in templates if t.sample is None]
        channels, unread = attempt(self._channels, "The alert channels")
        return "\n".join(
            [
                "Ready to run: workflow(name, use_case=...) makes one, its model included.",
                *(f"  {t.key}: {t.description}" for t in ready),
                "The same with a model of yours, still to name in the graph:",
                *(f"  {t.key}: {t.description}" for t in rest),
                "",
                "Blocks, for a graph of your own. workflow_look(block=...) has one's settings:",
                *(f"  {n.type}: {_first(n.summary)}" for n in self._nodes().nodes),
                "",
                'A graph: {"version": 2, "nodes": [{"id": "m", "type": "model", "config": {"model": "a model\'s name"}}, ...], '
                '"edges": [{"source": "s", "target": "m"}, ...]}. An edge out of a condition or an ask block also names '
                "the output it leaves by: "
                '"sourceHandle": "true", "case2" or "false"; "a1", "a2" or "unsure".',
                unread
                or (
                    f"Alert channels: {listed(f'{c.name} ({c.kind})' for c in channels)}."
                    if channels
                    else "No alert channel yet. The person adds one in Pictograph: Settings, Alerts."
                ),
            ]
        )

    def _card(self, block: str) -> str:
        """One block: what it does, what it goes after, its settings and its rules."""
        cards = {n.type: n for n in self._nodes().nodes}
        card = cards.get(block.strip().lower())
        if card is None:
            raise ToldError(f"There is no block {block!r}. The blocks: {listed(cards, 20)}.")
        after = f"Goes after: {', '.join(card.takes)}." if card.takes else "Goes first."
        return "\n".join(
            [
                f"{card.type}: {card.summary}",
                after,
                "Settings, in config:" if card.fields else "No settings.",
                *_settings(_named_fields(card)),
                *(["Rules:"] if card.rules else []),
                *(f"- {r}" for r in card.rules),
            ]
        )

    def _channels(self) -> list[Any]:
        return [c for c in self._desk.client.alert_channels.list() if c.enabled]

    def _written(self, graph: Mapping[str, Any]) -> str:
        """A graph as an agent reads and writes it: a block a line, names for ids, no drawing positions."""
        nodes = []
        channels: dict[str, str] | None = None
        for node in graph.get("nodes") or ():
            config = dict(node.get("config") or {})
            if node.get("type") in MODEL_BLOCKS and config.get("model_id"):
                model = self._called(str(config["model_id"]))
                if model:
                    del config["model_id"]
                    config.pop("model_name", None)  # the editor's own note of it, as it once was
                    config = {"model": model, **config}
            if node.get("type") == "alert" and config.get("channels"):
                if channels is None:
                    known, _ = attempt(self._channels, "They")
                    channels = {c.id: c.name for c in known or ()}
                config["channels"] = [channels.get(c, c) for c in config["channels"]]
            nodes.append({"id": node.get("id"), "type": node.get("type"), "config": config})
        edges = [
            {k: e[k] for k in ("source", "sourceHandle", "target") if e.get(k)}
            for e in graph.get("edges") or ()
        ]
        return "\n".join(
            [
                f'{{"version": {graph.get("version", 1)}, "nodes": [',
                ",\n".join(f"  {json.dumps(n, ensure_ascii=False)}" for n in nodes),
                '], "edges": [',
                ",\n".join(f"  {json.dumps(e, ensure_ascii=False)}" for e in edges),
                "]}",
            ]
        )

    def _called(self, model_id: str) -> str | None:
        """A model's name, from the id a graph keeps; None where it cannot be read."""
        name, _ = attempt(lambda: self._desk.client.models.get(model_id).name, "The model")
        return name if isinstance(name, str) else None

    # -------------------------------------------------------------------------------------------------------- making

    def workflow(
        self,
        name: Annotated[
            str, Field(description="The workflow's name: a new one, or one to change.")
        ],
        use_case: Annotated[
            str | None,
            Field(description="Start from a ready-made one, by its key in workflow_look()."),
        ] = None,
        graph: Annotated[
            dict[str, Any] | None,
            Field(
                description="The whole graph, as workflow_look(name) writes one. A model or read block names its model: "
                '{"model": "dock-people"}, a public one as explore names it. An alert names its channels.'
            ),
        ] = None,
        where: Annotated[
            Literal["edge", "cloud"] | None,
            Field(
                description="edge: this device, a browser or an iPhone, free. cloud: a hosted endpoint, paid while it "
                "runs. Default: edge. A workflow stays where it was first made."
            ),
        ] = None,
        replace: Annotated[
            bool, Field(description="Write over the workflow that has this name.")
        ] = False,
    ) -> Plan | str:
        """Make a workflow, or change one, for what a model with lines and zones (deploy) cannot do alone: read a
        plate, check each part with a second model, blur people, ask a question about what was found, alert somebody.
        The graph is checked first, and saved only when it can run. Then stream(name, source) runs the workflow on this
        device."""
        if (use_case is None) == (graph is None):
            raise ToldError(
                "Give one of use_case and graph. workflow_look() lists the use cases and the blocks."
            )
        client = self._desk.client
        there = self._there(name)
        made_for = (
            there.endpoint.environment if there is not None and there.endpoint is not None else None
        )
        if there is not None:
            if use_case is not None:
                raise ToldError(
                    f"{name} is a workflow already. Give the new one a name of its own."
                )
            if not replace:
                raise ToldError(
                    f"{name} is a workflow already: workflow_look({name!r}) shows it. replace=true writes this over it."
                )
            if where is not None and made_for is not None and made_for != where:
                raise ToldError(
                    f"{name} was made for the {made_for}, and that stays. Give this one another name."
                )
        cloud = (where or made_for or "edge") == "cloud"
        ready: dict[str, Any] | None = None
        if graph is not None:
            ready = self._platform(graph, there.graph if there is not None else {})
            self._checked(ready)
        else:
            self._template(use_case or "")

        def save() -> Workflow:
            if there is not None:
                return client.workflows.update(name, graph=ready)
            return client.workflows.create(
                name,
                graph=ready,
                template_key=use_case,
                environment="cloud" if cloud else "edge",
            )

        status = there.endpoint.status if there is not None and there.endpoint is not None else None
        if cloud and (status is None or status in DOWN):
            return self._cloud(name, save, status, _kinds_of(ready))
        flow = save()
        return self._made(flow, changed=there is not None, cloud=cloud)

    def _there(self, name: str) -> Workflow | None:
        try:
            return self._desk.client.workflows.get(name)
        except NotFoundError:
            return None

    def _template(self, key: str) -> WorkflowTemplate:
        templates = {
            t.key: t for t in self._desk.client.workflows.templates() if t.graph.get("nodes")
        }
        if key not in templates:
            raise ToldError(
                f"There is no use case {key!r}. The use cases: {listed(templates, 20)}."
            )
        return templates[key]

    def _platform(self, graph: Mapping[str, Any], before: Mapping[str, Any]) -> dict[str, Any]:
        """An agent's graph as the platform keeps one: ids for names, an id on each edge, a place for each block (the
        one it had, for a block that was there)."""
        out = copy.deepcopy(dict(graph))
        out.setdefault("version", 2)
        nodes, edges = out.get("nodes"), out.setdefault("edges", [])
        if not isinstance(nodes, list) or not nodes or not isinstance(edges, list):
            raise ToldError(
                'A graph is {"version": 2, "nodes": [...], "edges": [...]}, with a source block first.'
            )
        for node in nodes:
            if not isinstance(node, dict) or not node.get("id") or not node.get("type"):
                raise ToldError(f"Each block needs an id and a type: {json.dumps(node)[:200]}")
            config = node.setdefault("config", {})
            if node["type"] in MODEL_BLOCKS:
                self._with_model(node, config)
            elif node["type"] == "alert":
                config["channels"] = self._reached(config.get("channels") or [])
        for edge in edges:
            if not isinstance(edge, dict) or not edge.get("source") or not edge.get("target"):
                raise ToldError(f"Each edge needs a source and a target: {json.dumps(edge)[:200]}")
            edge.setdefault(
                "id", f"{edge['source']}-{edge.get('sourceHandle') or 'o'}-{edge['target']}"
            )
        kept = {n.get("id"): n.get("position") for n in before.get("nodes") or ()}
        for node, place in zip(nodes, _places(nodes, edges), strict=True):
            node["position"] = node.get("position") or kept.get(node["id"]) or place
        return out

    def _with_model(self, node: Mapping[str, Any], config: dict[str, Any]) -> None:
        """A model or read block with its model's id, from the name an agent gave. SAM 3 needs none."""
        called = config.pop("model", None) or config.get("model_id")
        if node["type"] == "model" and str(called or "").lower() in ("sam3", "sam 3"):
            config["model_kind"], called = "sam3", None
            config.pop("model_id", None)
        if not called:
            return
        if not _UUID.fullmatch(str(called)):
            config["model_id"] = self._models._model(str(called)).id
        if node["type"] == "model":
            config.setdefault("model_kind", "trained")

    def _reached(self, asked: Sequence[str]) -> list[str]:
        """Alert channels' ids, from their names."""
        known = self._channels()
        by = {c.id: c.id for c in known} | {c.name.lower(): c.id for c in known}
        lost = [a for a in asked if str(a) not in by and str(a).lower() not in by]
        if lost or not asked:
            there = f" The channels there are: {listed(c.name for c in known)}." if known else ""
            raise ToldError(
                f"{'No alert channel is named ' + listed(map(repr, lost)) if lost else 'An alert needs a channel'}.{there} "
                "The person adds one in Pictograph: Settings, Alerts."
            )
        return [by.get(str(a)) or by[str(a).lower()] for a in asked]

    def _checked(self, graph: Mapping[str, Any]) -> None:
        """What the platform says of a graph, before it is saved."""
        wrong = [
            i for i in self._desk.client.workflows.validate(graph).issues if i.severity == "error"
        ]
        if wrong:
            kinds = {n["id"]: n["type"] for n in graph["nodes"]}
            named = sorted({kinds[i.node_id] for i in wrong if i.node_id in kinds})
            raise ToldError(
                "\n".join(
                    [
                        "Not saved. The graph cannot run yet:",
                        *_issues(wrong),
                        f"workflow_look(block=...) has a block's settings{': ' + listed(named) if named else ''}.",
                    ]
                )
            )

    def _made(self, flow: Workflow, *, changed: bool, cloud: bool) -> str:
        """What came of saving a workflow, and how to run it."""
        issues = [i for i in flow.validation or () if i.severity == "error"]
        mine = flow.imported_models
        said = [f"{flow.name} is {'changed' if changed else 'made'}."]
        if mine:
            said.append(f"Added to this organization for it: {listed(mine)}.")
        if issues:
            return "\n".join(
                [
                    *said,
                    "Before the workflow can run:",
                    *_issues(issues),
                    f"workflow_look({flow.name!r}) shows the graph; workflow({flow.name!r}, graph=..., replace=true) sets it.",
                ]
            )
        if cloud:
            said.append(f"The endpoint follows the change: wait({flow.name!r}).")
            return "\n".join(said)
        again = self._brought_again(flow) if changed else None
        said.append(
            again
            or f"To run it on this device: stream({flow.name!r}, source='camera'), or a video file, or rtsp://... "
            "In a browser or on an iPhone, open Workflows in Pictograph."
        )
        silent = [SERVED[k] for k in SERVED if k in _kinds_of(flow.graph)]
        if silent:
            said.append(
                f"{' and '.join(silent)} blocks need Pictograph's servers: they work in a browser and in the cloud, and stay "
                "silent on this device, where monitor tells you what happens."
            )
        return "\n".join(said)

    def _brought_again(self, flow: Workflow) -> str | None:
        """A workflow kept on this device is brought here as it is now; an open stream of it goes on with it."""
        from pictograph.local import LocalInputError

        try:
            self._desk.home.bundle("workflow", flow.name)
        except (NotFoundError, LocalInputError):
            return None
        stamp = json.dumps(flow.graph, sort_keys=True)
        self._models.fetch("workflow", flow.name, stamp=stamp)
        return self._models.watch_again(flow.name)

    def _cloud(self, name: str, save: Any, status: str | None, kinds: frozenset[str]) -> Plan:
        """A workflow's endpoint in the cloud, charged by the hour it is up."""
        client = self._desk.client
        hour = client.deployments.quote().cost_per_hour_micro_usd

        def start() -> Started:
            flow = save()
            if status == "paused":
                flow = client.workflows.resume(name)
            elif status is not None:
                flow = client.workflows.deploy(name)
            key = flow.endpoint.id if flow.endpoint is not None else flow.name
            return Started(
                key,
                f"{flow.name} is starting on a cloud GPU: wait({flow.name!r}) says when it answers, or why it does not. "
                f"The endpoint is charged only while up, and sleeps a minute after the last request. stop({flow.name!r}) pauses it.",
                kind="deployment",
            )

        asks = "; each question of its Ask block is charged too" if "ask" in kinds else ""
        what = f"Run the workflow {name} on a cloud GPU, charged only while running{asks}"
        return Plan(what, hour, hour, start, unit=" an hour")

    # ------------------------------------------------------------------------------------------------- what happened

    def history(
        self,
        name: Annotated[
            str, Field(description="A deployment or a workflow, by name, wherever it runs.")
        ],
        since: Annotated[
            str,
            Field(
                description="today, yesterday, a time ago (30m, 24h, 7d), or a date or time (2026-12-30, 2026-12-30T14:00)."
            ),
        ] = "today",
        until: Annotated[
            str | None,
            Field(description="Where the time ends, written the same way. Default: now."),
        ] = None,
        by: Annotated[
            Literal["hour", "day"] | None, Field(description="Also count each hour or day.")
        ] = None,
        events: Annotated[
            list[RecordedEvent] | None, Field(description="Only these. Default: all.")
        ] = None,
        text: Annotated[
            str | None,
            Field(description="Only what was read with this in it, such as a part of a plate."),
        ] = None,
        most: Annotated[
            int, Field(ge=0, le=100, description="How many of the latest events to list.")
        ] = 10,
    ) -> str:
        """What a camera's deployment or workflow recorded, today or long ago: how often each thing happened, hour by
        hour if you ask, the texts that were read, and the latest events with their times. For what happens from now on
        use monitor."""
        now = dt.datetime.now().astimezone()
        start, end = _window(since, until, now)
        kinds = [_KINDS[e] for e in events or ()]
        kept = self._kept_here(name, start, end)
        if kept is not None:
            told = _Told.of_records(kept, kinds, text, by)
            where = "on this device"
        else:
            told = self._of_platform(name, start, end, kinds, text, by, most)
            where = "in Pictograph's log"
        span = (
            f"since {_when(start, now)}"
            if end is None
            else f"{_when(start, now)} to {_when(end, now)}"
        )
        return told.words(name, span, where, by, most)

    def _of_platform(
        self,
        name: str,
        since: dt.datetime | str,
        until: dt.datetime | str | None,
        kinds: list[str],
        text: str | None,
        by: str | None,
        most: int,
    ) -> _Told:
        """The platform's log of a deployment or a workflow: counted by it, and its latest events."""
        client = self._desk.client
        source: Deployments | Workflows = client.deployments
        named: dict[str, str] = {}
        try:
            title = self._desk.deployment(name).name
        except NotFoundError:
            flow = self._there(name)
            if flow is None:
                raise ToldError(
                    f"Nothing is named {name!r}. overview() lists the deployments and the workflows."
                ) from None
            title, source = flow.name, client.workflows
            if flow.endpoint is not None:
                named = {e.trigger: e.name for e in flow.endpoint.live.events}
        window: dict[str, Any] = {"since": since, "until": until, "text": text}
        interval = {"hour": "1h", "day": "1d"}.get(by or "", "1d")
        summary = source.logs_summary(title, interval=interval, **window)
        wanted = bool(kinds) or most > 0 or any(t not in named for t in summary.totals.triggers)
        latest = (
            islice(
                source.logs(title, kinds=["event"], order="newest", annotations=False, **window),
                _NAMED,
            )
            if wanted and summary.totals.events
            else ()
        )
        return _Told.of_summary(summary, list(latest), named, kinds)

    def _kept_here(
        self, name: str, since: dt.datetime | str, until: dt.datetime | str | None
    ) -> Iterator[LogRecord] | None:
        """The events of the runs on this device in that time, the oldest first; None when it has not run here then."""
        from pictograph.local import LocalInputError
        from pictograph.local._records import iter_records, query_of
        from pictograph.models.live_log import LogRecord

        home = self._desk.home
        for kind in ("deployment", "workflow"):
            try:
                bundle = home.bundle(kind, name)
            except (NotFoundError, LocalInputError):
                continue
            query = query_of(
                kinds=["event"],
                since=_iso(since),
                until=_iso(until) if until is not None else None,
                limit=1000,
            )
            rows = [
                LogRecord.model_validate(r)
                for folder in reversed(home.runs(kind, bundle.name))
                for r in islice(iter_records(folder, query, bundle.context()), _COUNTED)
            ]
            if rows:
                return iter(rows)
        return None


class _Told:
    """What a log holds of a time: each event's count, in all and by bucket, and the latest ones."""

    def __init__(self) -> None:
        self.totals: Counter[str] = Counter()
        self.buckets: dict[dt.datetime, Counter[str]] = {}
        self.latest: list[LogRecord] = []
        self.captures = 0
        self.partial = False

    @classmethod
    def of_records(
        cls, rows: Iterable[LogRecord], kinds: list[str], text: str | None, by: str | None
    ) -> _Told:
        told = cls()
        wanted = letters(text) if text else None
        for r in rows:
            e = r.event
            if e is None or (kinds and e.kind not in kinds):
                continue
            read = " ".join([e.text or "", *(o.text or "" for o in e.objects)])
            if wanted and wanted not in letters(read):
                continue
            title = e.name or e.kind or "event"
            told.totals[title] += 1
            told.captures += e.captured
            if r.time is not None:
                told.buckets.setdefault(_bucket(r.time, by), Counter())[title] += 1
            told.latest.append(r)
        told.latest.reverse()
        return told

    @classmethod
    def of_summary(
        cls,
        summary: LogSummary,
        latest: list[LogRecord],
        named: Mapping[str, str],
        kinds: list[str],
    ) -> _Told:
        told = cls()
        names = dict(named)
        sorts: dict[str, str] = {}
        for r in latest:
            if r.event is not None and r.event.trigger:
                # an answer's event names the answer, and its trigger is the question's
                title = r.event.answer.question if r.event.answer is not None else r.event.name
                names.setdefault(r.event.trigger, title or r.event.kind or r.event.trigger)
                sorts[r.event.trigger] = r.event.kind or ""

        def told_of(triggers: Mapping[str, int]) -> Counter[str]:
            out: Counter[str] = Counter()
            for t, n in triggers.items():
                if n and (not kinds or (sorts.get(t) or t.rpartition("-")[0]) in kinds):
                    out[names.get(t, t.rpartition("-")[0].capitalize() or t)] += n
            return out

        told.totals = told_of(summary.totals.triggers)
        told.captures = summary.totals.captures
        for b in summary.buckets:
            if found := told_of(b.triggers):
                told.buckets[b.start.astimezone()] = found
        told.latest = [
            r for r in latest if r.event is not None and (not kinds or r.event.kind in kinds)
        ]
        return told

    def words(self, name: str, span: str, where: str, by: str | None, most: int) -> str:
        total = sum(self.totals.values())
        if not total:
            return f"{name}, {span}, {where}: nothing happened that was logged."
        saved = f", {count(self.captures, 'picture')} saved" if self.captures else ""
        said = [f"{name}, {span}, {where}: {count(total, 'event')}{saved}."]
        said += [f"  {title}: {n:,}" for title, n in self.totals.most_common(20)]
        if by is not None and self.buckets:
            form = "%a %b %-d, %H:00" if by == "hour" else "%a %b %-d"
            said.append(f"By {by}:")
            rows = sorted(self.buckets.items())
            if len(rows) > _BUCKETS:
                said.append(f"  (the last {_BUCKETS} of {len(rows)})")
            said += [
                f"  {_stamp(at, form)}: {listed(f'{t} {n:,}' for t, n in c.most_common(8))}"
                for at, c in rows[-_BUCKETS:]
            ]
        if most and self.latest:
            said.append("Latest:")
            said += [f"  {_event_line(r)}" for r in self.latest[:most]]
        return "\n".join(said)


# ------------------------------------------------------------------------------------------------------------- wording


def _issues(issues: Iterable[WorkflowIssue]) -> list[str]:
    return [f"- {f'[{i.node_id}] ' if i.node_id else ''}{i.message}" for i in issues]


def _first(text: str, most: int = 110) -> str:
    """A text's first sentence; of a long one, what comes before its colon."""
    first = re.split(r"(?<=[.])\s", text, maxsplit=1)[0].rstrip(".")
    return (first if len(first) <= most else re.split(r": ", first, maxsplit=1)[0]) + "."


def _named_fields(card: WorkflowNodeCard) -> list[WorkflowNodeField]:
    """A block's settings as an agent writes them: a model and a channel by name."""
    out = []
    for f in card.fields:
        if f.key == "model_id":
            f = f.model_copy(
                update={
                    "key": "model",
                    "note": "The model's name; a public one as explore names it.",
                }
            )
        elif f.key == "channels" and card.type == "alert":
            f = f.model_copy(
                update={
                    "note": "Where the alert goes: alert channels by name, as workflow_look() lists them."
                }
            )
        out.append(f)
    return out


def _settings(fields: Iterable[WorkflowNodeField], depth: int = 0) -> list[str]:
    said = []
    for f in fields:
        facts = [f.type]
        if f.required:
            facts.append("required" if f.required is True else f"required if {f.required}")
        if f.values:
            facts.append("one of " + ", ".join(map(str, f.values)))
        elif f.min is not None and f.max is not None:
            facts.append(f"{f.min:g} to {f.max:g}")
        elif f.min is not None or f.max is not None:
            facts.append(f"at least {f.min:g}" if f.min is not None else f"at most {f.max:g}")
        if f.default not in (None, "", [], {}):
            facts.append(f"default {json.dumps(f.default)}")
        said.append(f"{'  ' * depth}- {f.key} ({'; '.join(facts)}): {f.note}".rstrip(": "))
        if f.fields and depth < 3:
            said += _settings(f.fields, depth + 1)
    return said


def _kinds_of(graph: Mapping[str, Any] | None) -> frozenset[str]:
    return frozenset(str(n.get("type")) for n in (graph or {}).get("nodes") or ())


def _places(
    nodes: Sequence[Mapping[str, Any]], edges: Sequence[Mapping[str, Any]]
) -> list[dict[str, int]]:
    """Where the editor draws each block: a row for each step from the Source, side by side within one."""
    depth = {str(n["id"]): 0 for n in nodes}
    for _ in nodes:  # (a graph that loops is refused by the platform; here it only stops)
        for e in edges:
            a, b = str(e["source"]), str(e["target"])
            if a in depth and b in depth and depth[b] <= depth[a] < len(nodes):
                depth[b] = depth[a] + 1
    rows = Counter(depth.values())
    seen: Counter[int] = Counter()
    out = []
    for n in nodes:
        row = depth[str(n["id"])]
        x = _MIDDLE + round((seen[row] - (rows[row] - 1) / 2) * _COLUMN)
        out.append({"x": x, "y": _TOP + _ROW * row})
        seen[row] += 1
    return out


def _window(
    since: str, until: str | None, now: dt.datetime
) -> tuple[dt.datetime | str, dt.datetime | str | None]:
    """A time as a person says it. ``yesterday`` is the whole day, and ends with it."""
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    words = {"today": today, "yesterday": today - dt.timedelta(days=1), "now": now}
    start = words.get(since.strip().lower(), since.strip())
    if until is None:
        return start, today if since.strip().lower() == "yesterday" else None
    return start, words.get(until.strip().lower(), until.strip())


def _iso(at: dt.datetime | str) -> str:
    return at.isoformat() if isinstance(at, dt.datetime) else at


def _when(at: dt.datetime | str, now: dt.datetime) -> str:
    if isinstance(at, str):
        return f"{at} ago" if re.fullmatch(r"(\d+[smhdw])+", at) else at
    if at.date() == now.date():
        return at.strftime("%H:%M today")
    return _stamp(at, "%a %b %-d, %H:%M")


def _stamp(at: dt.datetime, form: str) -> str:
    """A time in words; Windows has no way to leave out a day's leading zero."""
    return at.strftime(form.replace("%-d", str(at.day)))


def _bucket(at: dt.datetime, by: str | None) -> dt.datetime:
    here = at.astimezone().replace(minute=0, second=0, microsecond=0)
    return here if by == "hour" else here.replace(hour=0)


def _event_line(r: LogRecord) -> str:
    """One event: when, what, and what was counted, read or answered."""
    e = r.event
    if e is None:
        return ""
    at = _stamp(r.time.astimezone(), "%a %b %-d, %H:%M:%S") if r.time is not None else "?"
    read = e.text or listed(o.text for o in e.objects if o.text)
    who = listed((f"{o.name} #{o.track_id}" if o.track_id else o.name) for o in e.objects if o.name)
    more = "; ".join(x for x in (read, who) if x)
    return f"{at} {e.name or e.kind}{f': {more}' if more else ''}"


__all__ = ["RecordedEvent", "WorkflowTools"]
