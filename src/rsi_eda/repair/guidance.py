"""W00: read-only, parent-scoped text retrieval for R99."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from rsi_eda.actor.request import Phase
from rsi_eda.actor.session import ApiBudget, RecordedDecision
from rsi_eda.memory.binding import Binding, BindingRequest, bind
from rsi_eda.memory.match import LocalFacts, Target
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.retrieval import SUPPORTED_STRATEGIES, PendingItem, Retrieval, retrieve
from rsi_eda.repair.diagnose import Actor, MeteredTools, Opening, RepairBudget
from rsi_eda.repair.initial import InitialReport
from rsi_eda.repair.run import Backend, Delivered, RepairBinding, RepairResult, run_repair
from rsi_eda.runtime.binding import Verification
from rsi_eda.runtime.budget import Charge, Ledger, Permit
from rsi_eda.tools.expand import Candidate, Condition
from rsi_eda.tools.preview import Parent, may_edit


@dataclass(frozen=True)
class Observation:
    fact: str
    kind: str
    groups: tuple[tuple[str, ...], ...]
    action_object: str


@dataclass(frozen=True)
class Focus:
    marker_key: str
    target: Target
    facts: LocalFacts
    observations: tuple[Observation, ...] = ()


@dataclass(frozen=True)
class GuidanceBinding:
    repair: RepairBinding
    request: BindingRequest
    store: ObjectStore
    locate: Callable[[Opening, tuple[str, ...]], Focus | None]
    query_limit: int


class _Tracking:
    """Observe only openings returned to R11. Do not re-open after acceptance."""

    def __init__(self, backend: Backend) -> None:
        self.backend = backend
        self.current: Opening

    def opening(self) -> Opening:
        self.current = self.backend.opening()
        return self.current

    def settles(self, candidate: Candidate) -> frozenset[Condition]:
        return self.backend.settles(candidate)

    def check(self, candidate: Candidate) -> Verification:
        return self.backend.check(candidate)

    def read_back(self, candidate: Candidate, verification: Verification) -> Opening:
        self.current = self.backend.read_back(candidate, verification)
        return self.current

    def deliver(self, parent: Parent, report: InitialReport, out: Path) -> Delivered:
        return self.backend.deliver(parent, report, out)


class _MeteredTracking(_Tracking):
    """Keep R11's physical launch and budget path intact."""

    def __init__(self, backend: Backend, metered: MeteredTools) -> None:
        super().__init__(backend)
        self.metered = metered
        self.charge: Charge = metered.charge
        self.ledger: Ledger = metered.ledger

    def check_with_permit(self, candidate: Candidate, permit: Permit) -> Verification:
        return self.metered.check_with_permit(candidate, permit)


def _permitted(opening: Opening, name: str) -> bool:
    objects = opening.parent.objects
    shape = objects.get(name)
    return bool(shape and may_edit(shape) and (
        shape.source is None or all(may_edit(o) for o in objects.values() if o.source == shape.source)
    ))


def _observed(
    opening: Opening, focus: Focus, calls: Sequence[dict[str, Any]]
) -> dict[str, int | bool]:
    observations: dict[str, int | bool] = {}
    for call in calls:
        reply = call["reply"]
        if call["tool"] != "measure" or reply["outcome"] != "done":
            continue
        value = reply["value"]
        if (value["parent_digest"] != opening.parent.digest or value["revision"] is not None
                or value["status"] != "MEASURED" or value["uncovered"]
                or type(value["value"]) is not int):
            continue
        args = dict(zip(("kind", "interval", "targets"), call["arguments"]))
        args.update(call["keywords"])
        if tuple(args["interval"]) != focus.target.interval:
            continue
        for item in focus.observations:
            if (item.kind != args["kind"]
                    or item.groups != tuple(map(tuple, args["targets"]))):
                continue
            if not any(e["object_id"] == item.action_object for e in value["contributors"]):
                continue
            observations[item.fact] = value["value"]
            observations["proposed_edit_side_is_editable"] = _permitted(opening, item.action_object)
    return observations


@dataclass(frozen=True)
class FocusResult:
    result: Retrieval
    observations: dict[str, int | bool]


def query_focus(
    locked: Binding, opening: Opening, targets: tuple[str, ...], focus: Focus, budget: int,
    calls: Sequence[dict[str, Any]] = (),
) -> FocusResult:
    """Use only Runtime-issued observations for this accepted parent and focus."""
    if locked.status != "LOADED" or locked.retrieval_strategy not in SUPPORTED_STRATEGIES:
        raise ValueError("INVALID guidance binding or strategy")
    if type(budget) is not int or budget < 0:
        raise ValueError("invalid query budget")
    target, facts = focus.target, focus.facts
    if (opening.report.status != "VERIFIED" or not opening.report.report_sha256
            or not any(m.rule == target.rule_id and m.key == focus.marker_key
                       for m in opening.report.markers or ())
            or (facts.parent_digest, facts.report_digest, facts.revision, facts.rule_id)
            != (target.parent_digest, target.report_digest, target.revision, target.rule_id)
            or target.parent_digest != opening.parent.digest
            or target.report_digest != opening.report.report_sha256
            or target.rule_id not in opening.rules.entries
            or facts.rule_bundle != opening.rules.version
            or f"{target.rule_id}@{focus.marker_key}" not in targets
            or target.interval[0] >= target.interval[1]):
        raise ValueError("guidance target is not on the current formal report")
    observations = _observed(opening, focus, calls)
    allowed = all(_permitted(opening, item.action_object) for item in focus.observations)
    combined = replace(
        facts, values={**facts.values, **observations},
        placements_modifiable=facts.placements_modifiable and allowed,
    )
    result = retrieve(locked, target, combined, budget)
    if result.suggestions and observations.get("proposed_edit_side_is_editable") is not True:
        pending = PendingItem("Q-side", "observe proposed_edit_side_is_editable")
        result = replace(
            result, status="miss", suggestions=(), pending=(pending, *result.pending[:1]),
            miss_reason="unconfirmed action side", follow_up=(pending.question,),
        )
    return FocusResult(result, observations)


class _Guide:
    def __init__(
        self, plan: GuidanceBinding, locked: Binding, tools: _Tracking, actor: Actor,
    ) -> None:
        self.plan, self.locked, self.tools, self.actor = plan, locked, tools, actor
        self.left = plan.query_limit
        self.turns: list[dict[str, Any]] = []
        self.active: Focus | None = None
        self.calls: list[dict[str, Any]] = []
        self.observations: dict[str, int | bool] = {}
        self.visible: set[str] = set()
        self.cached: Retrieval | None = None

    def _query(self, data: dict[str, Any]) -> Retrieval | None:
        opening = self.tools.current
        targets = tuple(data["task"]["targets"])
        focus = self.plan.locate(opening, targets)
        if focus != self.active:
            self.calls.clear()
            self.observations.clear()
            self.visible.clear()
            self.cached = None
            self.active = focus
        if (focus is None or data["now"]["revision"] is not None
                or self.locked.status == "DEGRADED"):
            return None
        calls = data.get("last", {}).get("program", {}).get("calls", [])
        self.calls.extend(c for c in calls if c["tool"] == "measure" and c["reply"]["outcome"] == "done")
        # A turn that adds no new observation for this focus reuses the last
        # retrieval instead of spending the task's query budget again.
        if (self.cached is not None
                and _observed(opening, focus, self.calls) == self.observations):
            return self.cached
        found = query_focus(self.locked, opening, targets, focus, self.left, self.calls)
        self.observations = found.observations
        self.left = found.result.budget_left
        self.cached = found.result
        return found.result

    def __call__(
        self, visible_input: str, budget: ApiBudget, *, phase: Phase = "act",
    ) -> RecordedDecision:
        if phase == "submit":
            decision = self.actor(visible_input, budget, phase=phase)
            cited = decision.decision.references if decision.decision else ()
            self.turns[-1].update(
                submit_cited=[x for x in cited if x in self.visible],
                submit_unavailable=[x for x in cited if x not in self.visible],
                submit_event_id=decision.event_id,
            )
            return decision
        data = json.loads(visible_input)
        found = self._query(data)
        row: dict[str, Any] = {
            "parent": data["now"]["parent"],
            "marker": self.active.marker_key if self.active else None,
            "observations": dict(self.observations),
            "query": asdict(found) if found else None,
        }
        if found is not None and (found.suggestions or found.pending or found.reminders):
            data["guidance"] = {
                "suggestions": [asdict(x) for x in found.suggestions],
                "pending": [asdict(x) for x in found.pending],
                "reminders": [asdict(x) for x in found.reminders],
            }
            for item in found.suggestions:
                self.visible.update((item.short_id, item.experience_id))
            self.visible.update(item.experience_id for item in found.reminders)
            visible_input = json.dumps(data, sort_keys=True, ensure_ascii=False)
        answer = self.actor(visible_input, budget, phase=phase)
        refs = answer.decision.references if answer.decision else ()
        row.update(
            event_id=answer.event_id, input_sha256=sha256(visible_input.encode()).hexdigest(),
            cited=[x for x in refs if x in self.visible],
            unavailable=[x for x in refs if x not in self.visible],
        )
        self.turns.append(row)
        return answer

    def record(self, result: RepairResult) -> None:
        for turn, row in zip(result.trace.rounds, self.turns, strict=True):
            calls = turn.program.exchanges if turn.program else ()
            row.update(
                edits=[dict(zip(("id", "side", "delta"), call.arguments), **call.keywords)
                       for call in calls
                       if call.tool == "edit" and call.reply.outcome == "done"],
                skills=[dict(zip(("id", "targets"), call.arguments), **call.keywords)
                        for call in calls
                        if call.tool == "run_experience" and call.reply.outcome == "done"],
                advanced=turn.verdict is not None and turn.verdict.advance,
                accepted=turn.accepted,
            )
        audit = {
            "binding": {k: v for k, v in vars(self.locked).items() if k != "entries"},
            "queries_used": self.plan.query_limit - self.left, "budget_left": self.left,
            "turns": self.turns, "repair_sha256": sha256(result.archive.read_bytes()).hexdigest(),
        }
        with result.archive.with_name("guidance.json").open("x", encoding="utf-8") as stream:
            json.dump(audit, stream, sort_keys=True, ensure_ascii=False)


def repair_with_guidance(
    binding: GuidanceBinding, actor: Actor, backend: Backend, budget: RepairBudget, out: Path,
) -> RepairResult:
    """L23 owns the text binding. R99 still grants no skills or write access."""
    if type(binding.query_limit) is not int or binding.query_limit < 0:
        raise ValueError("invalid task query budget")
    if (out / "guidance.json").exists():
        raise FileExistsError("guidance already exists")
    request = binding.request
    if request.mode == "repair" and (request.view_id or request.view_sha256):
        raise ValueError("INVALID: a frozen view requires explicit acceptance or evaluation")
    locked = bind(request, binding.store, previous=None)
    if locked.status == "INVALID" or locked.retrieval_strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"INVALID guidance binding: {locked.reason}")
    tools = (_MeteredTracking(backend, backend)
             if isinstance(backend, MeteredTools) else _Tracking(backend))
    guide = _Guide(binding, locked, tools, actor)
    result = run_repair(binding.repair, guide, tools, budget, out)
    guide.record(result)
    return result
