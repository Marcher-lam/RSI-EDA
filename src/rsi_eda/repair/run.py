"""R99: run a repair from an empty store and deliver the nearest accepted draft.

One call does a whole task from the empty store: it classifies the task on
the layout's own report (R01), runs the loop (R11), delivers what
stands—the nearest accepted candidate, or the original when none was
accepted—and writes down everything that happened. The physical side is
injected: a backend that opens the layout, checks and reads back
candidates, and delivers bytes. So is the Actor, and the run is told
whether its decisions are a recording or live calls to a model: the cost
says which. Nothing is handed to any experience store: development
backflow is off.

The record lets the conclusion be replayed offline (``replay``): it keeps
each answer as it came, each program's source and calls, the evidence each
formal check gave, each report as it was read, and every booking. The
replay classifies the task again, judges each check again and works out
what could be accepted. It calls no model and no tool, and names the first
place the record fails to agree with itself.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Protocol, cast

from rsi_eda.actor.interpreter import Exchange
from rsi_eda.actor.request import EditBasis, decode
from rsi_eda.core.geometry import Rect
from rsi_eda.gates.g2 import Policy, Verdict, judge
from rsi_eda.gates.locations import Location
from rsi_eda.memory.view import ExcludedEntry, FrozenView, ViewError, verify_frozen_view
from rsi_eda.repair.diagnose import (
    Actor,
    Opening,
    Outcome,
    RepairBudget,
    RepairTrace,
    Round,
    diagnose,
)
from rsi_eda.repair.initial import (
    Assignment,
    InitialReport,
    TaskTarget,
    classify_task,
)
from rsi_eda.runtime.budget import Ledger, Resource
from rsi_eda.runtime.binding import CheckStatus, MarkerFact, Verification
from rsi_eda.tools.expand import Candidate, Condition
from rsi_eda.tools.preview import Parent, draft_identity
from rsi_eda.tools.rules import RuleBundle

Decisions = Literal["recorded", "live"]
Delivery = Literal["DELIVERED", "ORIGINAL", "INVALID"]
Conclusion = Outcome | Literal["INVALID"]
Spent = Literal["charged", "completed", "failed", "not_started"]

_SCHEMA = "rsi-eda-repair-record-v1"
_RECORD = "repair-record.json"
_DELIVERS = "final.gds"
_JUDGED = ("decision", "reason", "removed", "added", "retained")
_READY = ("COMPLETED", "PARTIAL", "UNREPAIRED", "UNVERIFIED", "INVALID")
_SPENT = ("charged", "completed", "failed", "not_started")


@dataclass(frozen=True, kw_only=True)
class RepairBinding:
    """What one repair run is bound to.

    The task's identity, which every booking is made under; what the task
    fixes (R01's ``assignment``, from the empty store); where the Actor's
    decisions come from; the locked view of experience L22 exported. Only
    its empty kind is read: the view must verify and exclude everything,
    and text advice is refused until it can be read. ``backflow`` can only
    be off: there is nowhere yet to hand a development trajectory to.
    """

    run_id: str
    task_id: str
    revision: int
    attempt_id: int
    assignment: Assignment
    decisions: Decisions
    view: FrozenView
    backflow: bool = False

    def __post_init__(self) -> None:
        for name in ("run_id", "task_id"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError(f"the binding's {name} is a nonblank string")
        for name in ("revision", "attempt_id"):
            number = getattr(self, name)
            if type(number) is not int or number < 0:
                raise ValueError(f"the binding's {name} is a nonnegative integer")
        if self.decisions not in ("recorded", "live"):
            raise ValueError("decisions are recorded or live")
        if self.backflow:
            raise ValueError(
                "development backflow is off: there is nowhere to hand a trajectory to"
            )
        problem = _view_problem(self.view)
        if problem:
            raise ValueError(problem)


@dataclass(frozen=True, kw_only=True)
class Delivered:
    """What the backend delivered, as it read the delivered bytes back."""

    status: Delivery
    digest: str
    report_sha256: str | None
    reason: str = ""


class Backend(Protocol):
    """The physical side of a repair, with the delivery of what stands.

    The four methods of the loop's ``Tools`` (R11), and ``deliver``: put the
    bytes of ``parent`` under ``out`` as ``out/final.gds``, read them back,
    and say what was read. The digest of what was read must be the parent's
    digest, or the status is ``INVALID``; the original image is delivered as
    ``ORIGINAL``. ``opening`` is asked for more than once in a run—the task
    is classified on it, then the loop opens it again—and must answer the
    same each time. ``opening`` only reads the initial state the caller
    already established: D12's ``begin_block`` books the initial check on
    the caller's ledger as one ``drc`` charge before a repair starts, so
    ``opening`` runs no DRC of its own and books nothing; a run's ``cost``
    counts only the bookings this run makes.
    """

    def opening(self) -> Opening: ...

    def settles(self, candidate: Candidate) -> frozenset[Condition]: ...

    def check(self, candidate: Candidate) -> Verification: ...

    def read_back(self, candidate: Candidate, verification: Verification) -> Opening: ...

    def deliver(self, parent: Parent, report: InitialReport, out: Path) -> Delivered: ...


@dataclass(frozen=True, kw_only=True)
class Cost:
    """What the run used, per resource, and where the Actor's decisions came from.

    A resource is listed when the run booked it at all. ``model_calls`` and
    ``replays`` split the ``api`` charge: a recording replays answers and
    calls no model; live decisions are model calls.
    """

    charged: Mapping[Resource, int]
    completed: Mapping[Resource, int]
    failed: Mapping[Resource, int]
    not_started: Mapping[Resource, int]
    model_calls: int
    replays: int

    def __post_init__(self) -> None:
        for name in ("charged", "completed", "failed", "not_started"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


@dataclass(frozen=True, kw_only=True)
class RepairResult:
    """How a repair run ended, what was delivered, and what it cost.

    ``outcome`` is the loop's conclusion, or ``INVALID`` when what was
    delivered is not what stands: then nothing older is delivered in its
    place. ``parent_digest`` and ``report_sha256`` name what stands: the
    nearest accepted candidate, or the original when none was accepted.
    ``decisions`` says whether the Actor's answers were a recording or live
    calls, and ``backflow`` is always off.
    """

    outcome: Conclusion
    reason: str
    decisions: Decisions
    parent_digest: str
    report_sha256: str | None
    trace: RepairTrace
    delivered: Delivered
    cost: Cost
    archive: Path
    backflow: bool = False


@dataclass(frozen=True, kw_only=True)
class RepairReplay:
    """What an offline replay of a run's record found.

    ``difference`` names the first place the record fails to agree with
    itself, with what was recorded against what was worked out again.
    """

    ok: bool
    reason: str
    difference: str = ""


@dataclass(frozen=True)
class _Original:
    """The identity of the image a task starts from."""

    sha256: str


@dataclass(frozen=True)
class _Marker:
    """One position of a report, as the record tells it."""

    rule: str
    key: str
    multiplicity: int
    bounds: Rect | None
    layer: int | None
    datatype: int | None


@dataclass(frozen=True)
class _Told:
    """A report as the record tells it, to be read again."""

    verification_id: str
    report_sha256: str | None
    status: str
    reason: str
    markers: tuple[_Marker, ...]


def _violations_left(policy: Policy | None, report: InitialReport) -> list[str]:
    """The violations still to clear, as the Actor is told them: "rule@key" each.

    Under ``block_progress``, and for a task that never stood ready to be
    repaired, every position of the report counts; otherwise only the
    declared targets do.
    """
    markers = report.markers or ()
    if policy is None or policy.strategy in ("block_progress", "repair_progress"):
        return [f"{marker.rule}@{marker.key}" for marker in markers]
    declared = {(spot.rule, spot.key) for spot in policy.targets}
    return [
        f"{marker.rule}@{marker.key}"
        for marker in markers
        if (marker.rule, marker.key) in declared
    ]


def _counts(ledger: Ledger, spent: Spent, since: int = 0) -> dict[Resource, int]:
    """How often each resource booked from ``since`` on ended in that state of account."""
    found: dict[Resource, int] = {}
    for event in ledger.events[since:]:
        if event.state == spent:
            resource = event.request.resource
            found[resource] = found.get(resource, 0) + 1
    return {resource: found[resource] for resource in sorted(found)}


def _cost(ledger: Ledger, decisions: Decisions, since: int = 0) -> Cost:
    """What the run used, from ``since`` on. An api charge is a replay or a model call."""
    charged = _counts(ledger, "charged", since)
    calls = charged.get("api", 0)
    return Cost(
        charged=charged,
        completed=_counts(ledger, "completed", since),
        failed=_counts(ledger, "failed", since),
        not_started=_counts(ledger, "not_started", since),
        model_calls=calls if decisions == "live" else 0,
        replays=calls if decisions == "recorded" else 0,
    )


def _sealed_cost(cost: Cost) -> dict[str, object]:
    said: dict[str, object] = {"model_calls": cost.model_calls, "replays": cost.replays}
    for name in _SPENT:
        said[name] = dict(getattr(cost, name))
    return said


def _view_problem(view: FrozenView) -> str:
    """Why a repair cannot read this view, or "" when it is the empty one L22 exported."""
    try:
        verify_frozen_view(view)
    except ViewError as wrong:
        return f"the view does not verify: {wrong}"
    if view.kind != "empty" or (
        view.entries or view.permitted_revisions or view.skill_whitelist
    ):
        return "text experience is not connected: the view must be the empty one"
    return ""


def _sealed_view(view: FrozenView) -> dict[str, object]:
    """The view a run read, as plain data: the parts of L22's frozen view.

    Only the empty view is read, whose visible entries are none; the audit
    of what it excluded goes in the record, the view identity covering it.
    """
    return {
        "view_id": view.view_id,
        "kind": view.kind,
        "source_snapshot_id": view.source_snapshot_id,
        "source_snapshot_sha256": view.source_snapshot_sha256,
        "policy_version": view.policy_version,
        "permitted_revisions": [[one[0], one[1]] for one in view.permitted_revisions],
        "entries": [],
        "visible_sha256": view.visible_sha256,
        "skill_whitelist": list(view.skill_whitelist),
        "excluded": [
            [one.experience_id, one.revision, one.reason] for one in view.excluded
        ],
    }


def _recorded_view(told: dict[str, Any]) -> FrozenView:
    """The view a record tells of, rebuilt from its parts to be verified again."""
    if told["entries"] != []:
        raise ValueError("a recorded view shows entries")
    excluded = tuple(
        ExcludedEntry(str(one[0]), int(one[1]), str(one[2])) for one in told["excluded"]
    )
    permitted = tuple((str(one[0]), int(one[1])) for one in told["permitted_revisions"])
    return FrozenView(
        view_id=told["view_id"],
        kind=told["kind"],
        source_snapshot_id=told["source_snapshot_id"],
        source_snapshot_sha256=told["source_snapshot_sha256"],
        policy_version=told["policy_version"],
        permitted_revisions=permitted,
        entries=(),
        visible_sha256=told["visible_sha256"],
        skill_whitelist=tuple(str(one) for one in told["skill_whitelist"]),
        excluded=excluded,
    )


def _view_in(told: dict[str, Any]) -> str:
    """Why the recorded view cannot be read by a repair, or "" when it can."""
    try:
        return _view_problem(_recorded_view(told))
    except (KeyError, TypeError, ValueError, IndexError) as wrong:
        return f"{type(wrong).__name__}: {wrong}"


def _call(exchange: Exchange) -> dict[str, object]:
    """One call a program made, and what came back, as plain data."""
    reply: dict[str, object] = {"outcome": exchange.reply.outcome}
    if exchange.reply.value is not None:
        reply["value"] = exchange.reply.value
    if exchange.reply.reason:
        reply["reason"] = exchange.reply.reason
    return {
        "tool": exchange.tool,
        "arguments": exchange.arguments,
        "keywords": dict(exchange.keywords),
        "reply": reply,
    }


def _markers(report: InitialReport) -> list[list[object]]:
    """The positions a report shows, as plain data."""
    told: list[list[object]] = []
    for marker in report.markers or ():
        box = marker.bounds
        told.append(
            [
                marker.rule,
                marker.key,
                marker.multiplicity,
                None if box is None else [box.x0, box.y0, box.x1, box.y1],
                marker.layer,
                marker.datatype,
            ]
        )
    return told


def _report(told: dict[str, Any]) -> _Told:
    """The report of the start or of an acceptance, read again from the record."""
    return _Told(
        verification_id=told["verification_id"],
        report_sha256=told["report"],
        status=told["status"],
        reason=told["reason"],
        markers=tuple(
            _Marker(rule, key, count, None if box is None else Rect(*box), layer, datatype)
            for rule, key, count, box, layer, datatype in told["markers"]
        ),
    )


def _of_policy(policy: Policy | None) -> dict[str, object] | None:
    """The policy a task was bound by, as plain data."""
    if policy is None:
        return None
    return {
        "strategy": policy.strategy,
        "targets": [[spot.rule, spot.key] for spot in policy.targets],
    }


def _of_basis(basis: EditBasis | None) -> dict[str, object] | None:
    """What the Actor said an edit was for, as plain data.

    A program that only reads has no basis to state.
    """
    if basis is None:
        return None
    return {
        "target": basis.target,
        "checkpoint": basis.checkpoint,
        "parameters": dict(basis.parameters),
        "expected": basis.expected,
        "recheck": list(basis.recheck),
    }


def _policy(told: dict[str, Any]) -> Policy:
    """The policy a task was bound by, read again from the record."""
    return Policy(
        told["strategy"],
        targets=tuple(Location(rule, key) for rule, key in told["targets"]),
    )


def _assignment(told: dict[str, Any]) -> Assignment:
    """The task's assignment, read again from the record."""
    return Assignment(
        experience="empty",
        strategy=told["strategy"],
        targets=tuple(
            TaskTarget(target_id, rule, None if box is None else Rect(*box), count)
            for target_id, rule, box, count in told["targets"]
        ),
    )


def _evidence(said: Verification) -> dict[str, object]:
    """What a formal check answered, as plain data: all a verdict is judged on."""
    return {
        "status": said.status,
        "reason": said.reason,
        "parent_digest": said.parent_digest,
        "revision": said.revision,
        "hard_status": said.hard_status,
        "hard_items": None
        if said.hard_items is None
        else [list(one) for one in said.hard_items],
        "candidate_facts": _told_facts(said.candidate_facts),
        "parent_facts": _told_facts(said.parent_facts),
    }


def _told_facts(told: tuple[MarkerFact, ...] | None) -> list[list[object]] | None:
    if told is None:
        return None
    return [[one.rule, one.key, one.multiplicity] for one in told]


def _answered(told: dict[str, Any]) -> Verification:
    """A formal check's answer, read again from the record."""
    items = told["hard_items"]
    return Verification(
        status=told["status"],
        reason=told["reason"],
        parent_digest=told["parent_digest"],
        revision=told["revision"],
        hard_status=told["hard_status"],
        hard_items=None if items is None else tuple(_hard(one) for one in items),
        candidate_facts=_read_facts(told["candidate_facts"]),
        parent_facts=_read_facts(told["parent_facts"]),
    )


def _hard(one: list[Any]) -> tuple[str, CheckStatus, tuple[str, ...]]:
    return (str(one[0]), cast(CheckStatus, one[1]), tuple(str(said) for said in one[2]))


def _read_facts(told: list[Any] | None) -> tuple[MarkerFact, ...] | None:
    if told is None:
        return None
    return tuple(MarkerFact(str(one[0]), str(one[1]), int(one[2])) for one in told)


def _turn(turn: Round, policy: Policy | None) -> list[dict[str, object]]:
    """What one turn of the loop did, as events in order."""
    decided = turn.decision
    asked = decided.decision
    program = None if asked is None else asked.program
    events: list[dict[str, object]] = [
        {
            "kind": "ask",
            "round": turn.number,
            "parent": turn.parent,
            "event_id": decided.event_id,
            "outcome": decided.outcome,
            "decision": None if asked is None else asked.kind,
            "submit": None if asked is None else asked.submit,
            "reason": decided.reason,
            "response": decided.response,
            "frozen": decided.frozen,
            "usage": dict(decided.usage),
            "seconds": decided.seconds,
        }
    ]
    if turn.program is not None:
        events.append(
            {
                "kind": "program",
                "round": turn.number,
                "source": None if program is None else program.source,
                "basis": None if program is None else _of_basis(program.basis),
                "outcome": turn.program.outcome,
                "reason": turn.program.reason,
                "calls": [_call(one) for one in turn.program.exchanges],
            }
        )
    if turn.expansion is not None:
        looked = turn.expansion
        events.append(
            {
                "kind": "expansion",
                "round": turn.number,
                "outcome": looked.outcome,
                "exit_reason": looked.exit_reason,
                "gaps": list(looked.gaps),
                "unsettled": list(looked.unsettled),
                "blockers": [one.kind for one in looked.blockers],
                "looks": [
                    [
                        one.gap,
                        one.side,
                        one.reach_dbu,
                        len(one.objects_added),
                        len(one.ranges_added),
                        len(one.relations_added),
                        list(one.gaps_left),
                    ]
                    for one in looked.rounds
                ],
            }
        )
    if turn.verification is not None:
        said, verdict, candidate = turn.verification, turn.verdict, turn.candidate
        events.append(
            {
                "kind": "check",
                "round": turn.number,
                "parent": None if candidate is None else candidate.parent.digest,
                "draft_revision": None if candidate is None else candidate.draft.revision,
                "draft": None if candidate is None else draft_identity(candidate.draft),
                "lineage": [
                    [one.parent_digest, one.revision, draft_identity(one)]
                    for one in turn.lineage
                ],
                "evidence": _evidence(said),
                "decision": None if verdict is None else verdict.decision,
                "reason": None if verdict is None else verdict.reason,
                "removed": None if verdict is None else verdict.removed,
                "added": None if verdict is None else verdict.added,
                "retained": None if verdict is None else verdict.retained,
            }
        )
    if turn.submit is not None:
        deciding = turn.submit
        answer = deciding.decision
        events.append(
            {
                "kind": "submit",
                "round": turn.number,
                "event_id": deciding.event_id,
                "outcome": deciding.outcome,
                "decision": None if answer is None else answer.kind,
                "reason": deciding.reason,
                "response": deciding.response,
                "usage": dict(deciding.usage),
            }
        )
    if turn.accepted and turn.read is not None:
        read = turn.read
        events.append(
            {
                "kind": "accept",
                "round": turn.number,
                "parent": read.parent.digest,
                "report": read.report.report_sha256,
                "verification_id": read.report.verification_id,
                "status": read.report.status,
                "reason": read.report.reason,
                "markers": _markers(read.report),
                "left": _violations_left(policy, read.report),
            }
        )
    return events


def _problem(delivered: Delivered, trace: RepairTrace, original: str) -> str | None:
    """Why what was delivered is not what stands, or None when it is."""
    if delivered.status == "INVALID":
        return delivered.reason or "nothing was delivered"
    if delivered.report_sha256 != trace.report.report_sha256:
        return "the delivered report is not the report of what stands"
    if trace.accepted == 0:
        if delivered.status != "ORIGINAL" or delivered.digest != original:
            return "the delivered bytes are not the original image"
        return None
    if delivered.status != "DELIVERED" or delivered.digest != trace.parent.digest:
        return (
            "the delivered bytes are not the nearest accepted candidate: "
            "nothing older is delivered in its place"
        )
    return None


def _withdrawn(out: Path) -> None:
    """Put a delivery that is not what stands out of the way of the next reader.

    A run that is ``INVALID`` leaves nothing under ``out/final.gds``: what
    the backend put there is kept beside the record as ``invalid.gds``, for
    whoever looks into what went wrong.
    """
    final = out / _DELIVERS
    if final.exists():
        final.replace(out / "invalid.gds")


def _named(wrong: BaseException) -> str:
    """The exception, named. A broken ``__str__`` must not hide it."""
    try:
        message = str(wrong)
    except BaseException:
        message = ""
    return f"{type(wrong).__name__}: {message}"


def run_repair(
    binding: RepairBinding,
    actor: Actor,
    backend: Backend,
    budget: RepairBudget,
    out: Path,
) -> RepairResult:
    """Repair one task from the empty store and deliver the nearest accepted draft.

    Every booking is made under ``binding``'s identity; ``budget`` gives the
    quotas and limits. ``budget.edits`` is the loop's gate on model edits
    (R09): it stays closed until isolated execution has been shown to hold,
    and is opened only on a controlled backend. ``out`` is the run's own
    workspace: the backend delivers into it and the record is written
    there, once. A caller's error raises before anything is booked: a view
    that is not the verified empty one L22 exported, a binding that is
    malformed, a record already in ``out``.
    ``budget.ledger`` may already hold the caller's earlier bookings, such
    as the initial check D12 ``begin_block`` charged; the run's ``cost``
    and its spend events count only what this run booked from the moment
    it was called.
    So does a backend that cannot open the layout: nothing has then been
    booked or written. A backend that cannot deliver, or delivers other
    bytes than what stands, makes the run ``INVALID``: nothing older is
    delivered in its place, and nothing is left looking delivered.
    """
    archive = out / _RECORD
    if archive.exists():
        raise FileExistsError(f"this workspace already holds a record: {archive}")
    charge = replace(
        budget.charge,
        run_id=binding.run_id,
        task_id=binding.task_id,
        revision=binding.revision,
        attempt_id=binding.attempt_id,
    )
    budget = replace(budget, charge=charge)
    opened = len(budget.ledger.events)
    opening = backend.opening()
    original = opening.parent.digest
    state = classify_task(
        _Original(original), opening.report, binding.assignment
    )
    trace = diagnose(state, actor, backend, budget)
    try:
        delivered = backend.deliver(trace.parent, trace.report, out)
    except (Exception, SystemExit) as wrong:
        delivered = Delivered(
            status="INVALID",
            digest="",
            report_sha256=None,
            reason=f"the backend could not deliver: {_named(wrong)}",
        )
    why = _problem(delivered, trace, original)
    outcome: Conclusion = trace.outcome if why is None else "INVALID"
    reason = trace.reason if why is None else why
    if why is not None:
        _withdrawn(out)
    policy = state.policy
    cost = _cost(budget.ledger, binding.decisions, opened)
    left = _violations_left(policy, trace.report)
    events: list[dict[str, object]] = []
    for turn in trace.rounds:
        events.extend(_turn(turn, policy))
    events.extend(
        {
            "kind": "spend",
            "run_id": event.request.run_id,
            "task_id": event.request.task_id,
            "revision": event.request.revision,
            "attempt_id": event.request.attempt_id,
            "event_id": event.request.event_id,
            "resource": event.request.resource,
            "purpose": event.request.purpose,
            "state": event.state,
            "reason": event.reason,
            "seconds": event.elapsed_seconds,
            "at": event.timestamp.isoformat(),
        }
        for event in budget.ledger.events[opened:]
    )
    for number, event in enumerate(events, 1):
        event["seq"] = number
    rules: RuleBundle = opening.rules
    record: dict[str, object] = {
        "schema": _SCHEMA,
        "binding": {
            "run_id": binding.run_id,
            "task_id": binding.task_id,
            "revision": binding.revision,
            "attempt_id": binding.attempt_id,
            "assignment": {
                "experience": binding.assignment.experience,
                "strategy": binding.assignment.strategy,
                "targets": [
                    [
                        one.target_id,
                        one.rule,
                        None
                        if one.window is None
                        else [one.window.x0, one.window.y0, one.window.x1, one.window.y1],
                        one.count,
                    ]
                    for one in binding.assignment.targets
                ],
            },
        },
        "decisions": binding.decisions,
        "edits": budget.edits,
        "backflow": binding.backflow,
        "view": _sealed_view(binding.view),
        "task": {
            "status": state.status,
            "policy": _of_policy(policy),
            "rules": {"bundle_sha256": rules.bundle_sha256, "version": rules.version},
        },
        "start": {
            "parent": original,
            "report": opening.report.report_sha256,
            "verification_id": opening.report.verification_id,
            "status": opening.report.status,
            "reason": opening.report.reason,
            "markers": _markers(opening.report),
            "left": _violations_left(policy, opening.report),
        },
        "attempts": [
            [one.parent_digest, one.revision, draft_identity(one)] for one in trace.attempts
        ],
        "events": events,
        "delivery": {
            "status": delivered.status,
            "digest": delivered.digest,
            "report_sha256": delivered.report_sha256,
            "reason": delivered.reason,
        },
        "cost": _sealed_cost(cost),
        "result": {
            "outcome": outcome,
            "reason": reason,
            "parent": trace.parent.digest,
            "report": trace.report.report_sha256,
            "accepted": trace.accepted,
            "formal_checks": trace.formal_checks,
            "left": left,
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    scratch = archive.with_name(archive.name + ".writing")
    with scratch.open("w", encoding="utf-8") as stream:
        json.dump(record, stream, sort_keys=True, ensure_ascii=False, indent=1)
    scratch.replace(archive)
    return RepairResult(
        outcome=outcome,
        reason=reason,
        decisions=binding.decisions,
        parent_digest=trace.parent.digest,
        report_sha256=trace.report.report_sha256,
        trace=trace,
        delivered=delivered,
        cost=cost,
        archive=archive,
        backflow=binding.backflow,
    )


def replay(out: Path) -> RepairReplay:
    """Work a run's conclusion out again from its record, calling no model and no tool.

    Reads the record ``run_repair`` wrote under ``out``: the task and its
    start report, the decisions, the programs, what each formal check
    answered, the acceptances, every booking and the delivery. Classifies
    the task again, judges each check again, works out which acceptances
    the events allow, counts the cost again, and compares each with what
    was recorded; the first place the two disagree is named. A record that
    cannot be read as one is said so, whatever is wrong with it.
    """
    try:
        record = json.loads((out / _RECORD).read_text(encoding="utf-8"))
        return _replayed(cast(dict[str, Any], record))
    except (
        OSError,
        ValueError,
        LookupError,
        TypeError,
        AttributeError,
        RecursionError,
    ) as wrong:
        return RepairReplay(
            ok=False,
            reason="the record cannot be read as one",
            difference=f"{_RECORD}: {type(wrong).__name__}",
        )


def _judged(found: Verdict) -> tuple[object, ...]:
    return (found.decision, found.reason, found.removed, found.added, found.retained)


def _ordered_decisions(events: list[dict[str, Any]]) -> bool:
    """Check the original sequence before accepting the grouped reconstruction."""
    phases = ("ask", "program", "expansion", "check", "submit", "accept")
    number, previous = 0, -1
    expected: dict[str, tuple[str, str]] = {}
    actual: dict[str, list[str]] = {}
    prefix: str | None = None
    billing = False
    for seq, event in enumerate(events, 1):
        if type(event["seq"]) is not int or event["seq"] != seq:
            return False
        kind = event["kind"]
        if kind == "spend":
            billing = True
            if event["resource"] == "api":
                key = event["event_id"]
                if key not in expected or event["purpose"] != expected[key][0]:
                    return False
                actual.setdefault(key, []).append(event["state"])
            continue
        if billing or type(event["round"]) is not int or kind not in phases:
            return False
        if kind == "ask":
            number += 1
            previous = -1
        current = phases.index(kind)
        if not number or number != event["round"] or current <= previous:
            return False
        previous = current
        if kind in ("ask", "submit"):
            phase = "act" if kind == "ask" else "submit"
            key = event["event_id"]
            suffix = f":{number}.{phase}"
            if prefix is None:
                prefix = key.removesuffix(suffix)
            if key != prefix + suffix or key in expected:
                return False
            expected[key] = (phase, event["outcome"])
    completed = ["reserved", "charged", "started", "completed"]
    failed = ["reserved", "charged", "started", "failed"]
    allowed = {
        "ANSWERED": [completed],
        "FAILED": [failed, ["reserved", "charged", "not_started"]],
        "EXPIRED": [failed],
        "TIMED_OUT": [failed],
        "NOT_BOOKED": [["denied"]],
        "NOT_STARTED": [["reserved", "cancelled"], ["reserved", "charged", "not_started"]],
    }
    return list(actual) == list(expected) and all(
        actual[key] in allowed.get(outcome, []) for key, (_, outcome) in expected.items()
    )


def _replayed(record: dict[str, Any]) -> RepairReplay:
    """The replay of one record that could be read."""
    differs: list[str] = []

    def same(what: str, recorded: object, worked_out: object) -> None:
        if recorded != worked_out:
            differs.append(f"{what}: recorded {recorded!r}, worked out {worked_out!r}")

    if record.get("schema") != _SCHEMA:
        schema = record.get("schema")
        return RepairReplay(
            ok=False, reason="the record is not one of this kind", difference=repr(schema)
        )
    events = record["events"]
    result, start = record["result"], record["start"]
    binding, task = record["binding"], record["task"]
    delivery, cost = record["delivery"], record["cost"]
    outcome = result["outcome"]
    same("backflow", record["backflow"], False)
    same("the experience the run read", _view_in(record["view"]), "")
    same("where the decisions came from", record["decisions"] in ("recorded", "live"), True)

    # The task, classified again on the report the run started from.
    opening = _report(start)
    again = classify_task(
        _Original(start["parent"]), opening, _assignment(binding["assignment"])
    )
    policy = None if task["policy"] is None else _policy(task["policy"])
    same("how the task stood at the start", task["status"], again.status)
    same("the policy the task was bound by", task["policy"], _of_policy(again.policy))
    same("what was left at the start", start["left"], _violations_left(policy, opening))

    # Each turn in order: what was asked, what the check found, what was accepted.
    turns: dict[int, dict[str, dict[str, Any]]] = {}
    for one in events:
        if one["kind"] != "spend":
            current = turns.setdefault(one["round"], {})
            if one["kind"] == "submit" and "submit" in current:
                raise ValueError("duplicate submit decision")
            current[one["kind"]] = one
    parent, report, left = start["parent"], start["report"], start["left"]
    drafts = [list(one) for one in record["attempts"]]
    asks = checks = takes = 0
    for number in sorted(turns):
        turn = turns[number]
        asked = turn.get("ask")
        same(f"the ask of round {number}", asked is not None, True)
        if asked is None:
            continue
        asks += 1
        same(f"the parent of round {number}", asked["parent"], parent)
        advance = False
        looked = turn.get("check")
        if looked is not None:
            checks += 1
            same("a formal check on a task that was never ready", policy is None, False)
            if policy is not None:
                answer = _answered(looked["evidence"])
                # The loop judges only an answer that is verified and names the
                # standing parent and the draft's revision.
                names = answer.status != "VERIFIED" or (
                    answer.parent_digest == parent
                    and answer.revision == looked["draft_revision"]
                )
                found = judge(answer, policy) if names else None
                same(
                    f"the verdict of round {number}",
                    tuple(looked[name] for name in _JUDGED),
                    (None,) * len(_JUDGED) if found is None else _judged(found),
                )
                advance = found is not None and found.advance
                same(
                    f"the history the check of round {number} was sent with",
                    [one for one in looked["lineage"] if one not in drafts],
                    [],
                )
                same(
                    f"the draft the check of round {number} names",
                    looked["lineage"][-1:],
                    [[looked["parent"], looked["draft_revision"], looked["draft"]]],
                )
        put = turn.get("submit")
        applied = asked["submit"] is True
        if advance:
            edit = decode(json.loads(asked["response"]), "act")
            same(f"the application of round {number}",
                 (asked["outcome"], asked["decision"], asked["submit"] is edit.submit),
                 ("ANSWERED", edit.kind, True))
            program = turn.get("program")
            same(f"the program of round {number}",
                 edit.program is not None and program is not None, True)
            if edit.program and program:
                same(f"the edited source of round {number}",
                     (program["source"], program["basis"]),
                     (edit.program.source, _of_basis(edit.program.basis)))
        if put is not None:
            # The submit is asked for only when no application came with the program.
            same(
                f"the submit asked for in round {number}",
                (advance, applied),
                (True, False),
            )
            if advance and not applied:
                # Both yes and no are submit decisions. Recover the original
                # choice without changing the format of existing records.
                if put["outcome"] == "ANSWERED":
                    raw = put["response"]
                    if not isinstance(raw, str):
                        raise ValueError("missing submit response")
                    try:
                        body = json.loads(raw)
                    except (ValueError, RecursionError):
                        body = None  # R10 treats a non-JSON answer as refused.
                    choice = decode(body, "submit")
                    same(f"the submit decision of round {number}", put["decision"], choice.kind)
                    if choice.kind == "stop":
                        same(f"stop at round {number}", number, max(turns))
                    applied = choice.kind == "submit" and choice.submit
                else:
                    same(f"the unanswered submit of round {number}", put["decision"], None)
        due = advance and applied
        read = turn.get("accept")
        if due and read is None:
            # Due and not come: the accepted candidate could not be read back as
            # the new parent, which ends the run unverified.
            same(
                f"the acceptance that did not come in round {number}",
                outcome in ("UNVERIFIED", "INVALID"),
                True,
            )
            same(f"end after failed read-back in round {number}", number, max(turns))
        else:
            same(f"the acceptance of round {number}", read is not None, due)
        if advance and asked["submit"] is False:
            same(f"the submit reply of round {number}", put is not None, True)
        if read is not None:
            takes += 1
            parent, report, left = read["parent"], read["report"], read["left"]
            same(f"what round {number} left", left, _violations_left(policy, _report(read)))
    same("accepted", result["accepted"], takes)
    same("formal checks", result["formal_checks"], checks)
    same("the parent that stands", result["parent"], parent)
    same("the report that stands", result["report"], report)
    same("what is left", result["left"], left)

    # The conclusion, as far as the start and the events decide it.
    stood = again.status
    if stood != "READY":
        # A task that never started has its own conclusion, or an invalid delivery.
        same(
            f"the outcome of a task that stood {stood} at the start",
            outcome in (stood, "INVALID"),
            True,
        )
        same(f"asks of a task that stood {stood} at the start", asks, 0)
    else:
        same("the outcome of a task that was ready", outcome in _READY, True)
        if outcome in ("COMPLETED", "PARTIAL"):
            same(f"acceptances of a {outcome} task", result["accepted"] > 0, True)
            same(f"violations left by a {outcome} task", bool(left), outcome == "PARTIAL")
        elif outcome == "UNREPAIRED":
            same("acceptances of an unrepaired task", result["accepted"], 0)
        elif outcome == "UNVERIFIED":
            same("asks of an unverified task", asks > 0, True)

    # The cost, counted again from the bookings, each made under the binding.
    spends = [one for one in events if one["kind"] == "spend"]
    identity = (
        binding["run_id"],
        binding["task_id"],
        binding["revision"],
        binding["attempt_id"],
    )
    for one in spends:
        under = (one["run_id"], one["task_id"], one["revision"], one["attempt_id"])
        same(f"the booking {one['event_id']}", under, identity)
    counted: dict[str, dict[str, int]] = {
        name: {} for name in _SPENT
    }
    for one in spends:
        if one["state"] in counted:
            numbers = counted[one["state"]]
            resource = one["resource"]
            numbers[resource] = numbers.get(resource, 0) + 1
    for name, numbers in counted.items():
        same(name, cost[name], numbers)
    calls = counted["charged"].get("api", 0)
    same(
        "what the api charge was",
        (cost["model_calls"], cost["replays"]),
        (calls, 0) if record["decisions"] == "live" else (0, calls),
    )

    # The delivery: what stands, read back, said to be what it is.
    status = "ORIGINAL" if result["accepted"] == 0 else "DELIVERED"
    delivered = (delivery["digest"], delivery["report_sha256"], delivery["status"])
    if delivery["status"] == "INVALID":
        same("the outcome of a run nothing was delivered for", outcome, "INVALID")
    elif delivered != (result["parent"], result["report"], status):
        # Not what stands, or not said to be what it is: the only conclusion
        # that delivers nothing older.
        said = "the outcome of a run whose delivery is not what stands"
        same(said, outcome, "INVALID")
    else:
        same("the outcome of a run that delivered", outcome != "INVALID", True)
    if not differs:
        same("decision sequence and API bookings", _ordered_decisions(events), True)
    if differs:
        return RepairReplay(
            ok=False, reason="the record does not agree with itself", difference=differs[0]
        )
    return RepairReplay(ok=True, reason="the record agrees with itself")
