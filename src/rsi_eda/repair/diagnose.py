"""R11: run one loop of diagnosis from no experience at all.

Each turn shows the Actor what is known, runs the program it sends through
the dispatcher (R09), and, when the program locked a draft for verification,
looks further where the preview fell short (R06), books one formal check
for the candidate if the evidence allows one, and lets G2 judge it. A
candidate is accepted only when G2 lets it advance and the Actor asked for
the submit; the parent moves then and only then, and afterwards the targets
are located again on the new report. The Runtime proposes no repair of its
own: it keeps the evidence flowing and stops when nothing new can be
learned or when a necessary resource runs out.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Literal, Protocol, TypeVar, cast, runtime_checkable

from rsi_eda.actor.dispatch import Binding, Context, ToolChannel, Workspace
from rsi_eda.actor.interpreter import Exchange, Limits as ProgramLimits
from rsi_eda.actor.interpreter import ProgramResult, execute
from rsi_eda.actor.request import Phase
from rsi_eda.actor.session import ApiBudget, RecordedDecision
from rsi_eda.core.geometry import Rect
from rsi_eda.gates.g2 import Policy, Verdict, judge
from rsi_eda.repair.initial import InitialReport, InitialState, LocatedTarget
from rsi_eda.runtime.budget import (
    BudgetExhausted,
    Charge,
    Ledger,
    Permit,
    Resource,
    reserve,
)
from rsi_eda.runtime.binding import Verification
from rsi_eda.tools.expand import Budget as Expansion
from rsi_eda.tools.expand import Candidate, Condition, Observation, Query, expand
from rsi_eda.tools.preview import Draft, Limits, Parent, draft_identity
from rsi_eda.tools.rules import RuleBundle

T = TypeVar("T")

Outcome = Literal[
    "NO_REPAIR",
    "COMPLETED",
    "PARTIAL",
    "UNREPAIRED",
    "TARGET_UNCLEAR",
    "UNVERIFIED",
]


@dataclass(frozen=True, kw_only=True)
class Opening:
    """What a workspace is made of: the accepted parent and what belongs to it."""

    parent: Parent
    report: InitialReport
    rules: RuleBundle
    bounds: Rect | None = None


class Tools(Protocol):
    """The physical side of a repair, as the loop needs it."""

    def opening(self) -> Opening: ...

    def settles(self, candidate: Candidate) -> frozenset[Condition]: ...

    def check(self, candidate: Candidate) -> Verification: ...

    def read_back(self, candidate: Candidate, verification: Verification) -> Opening: ...


@runtime_checkable
class MeteredTools(Protocol):
    """A process-backed check consumes R11's reservation at actual launch."""

    @property
    def ledger(self) -> Ledger: ...

    @property
    def charge(self) -> Charge: ...

    def check_with_permit(self, candidate: Candidate, permit: Permit) -> Verification: ...


class Actor(Protocol):
    """The model, as the loop may ask it."""

    def __call__(
        self, visible_input: str, budget: ApiBudget, *, phase: Phase = "act"
    ) -> RecordedDecision: ...


@dataclass(frozen=True, kw_only=True)
class RepairBudget:
    """What one run of the loop may use, and under what limits."""

    ledger: Ledger
    charge: Charge
    program: ProgramLimits
    view: Limits
    reach_dbu: int = 2000
    step_dbu: int = 200
    edits: bool = False

    def __post_init__(self) -> None:
        for name in ("reach_dbu", "step_dbu"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} is a nonnegative integer")
        if self.step_dbu < 1:
            raise ValueError("step_dbu is how far one look goes: a positive integer")


@dataclass(frozen=True, kw_only=True)
class Round:
    """One turn of the loop: what was asked, what ran, and what came of it.

    ``lineage`` is the edit history a locked candidate was sent with: the
    drafts that lead from the parent to it. ``verification`` is what the
    formal check answered for it, kept as it came whether or not it became
    the ``verdict``. ``read`` is what the backend read back once the
    candidate was accepted: the parent from then on, with its report.
    ``parent`` is the parent the Actor was shown under ``shown``.
    """

    number: int
    shown: str
    parent: str
    decision: RecordedDecision
    program: ProgramResult | None = None
    candidate: Candidate | None = None
    lineage: tuple[Draft, ...] = ()
    expansion: Observation | None = None
    verification: Verification | None = None
    verdict: Verdict | None = None
    submit: RecordedDecision | None = None
    accepted: bool = False
    read: Opening | None = None


@dataclass(frozen=True, kw_only=True)
class RepairTrace:
    """How a repair ended, and every turn that led there.

    ``parent`` with its ``report`` is what stands: the nearest accepted
    candidate, or the original when none was. ``left`` names the declared
    targets its report still shows; under ``block_progress`` there are none,
    and what is left is in ``report``. ``attempts`` holds every draft made,
    on every parent, undone ones included.
    """

    outcome: Outcome
    reason: str
    parent: Parent
    report: InitialReport
    rounds: tuple[Round, ...] = ()
    left: tuple[LocatedTarget, ...] = ()
    accepted: int = 0
    formal_checks: int = 0
    attempts: tuple[Draft, ...] = ()


def _digest(content: object) -> str:
    """Identity of ``content``, as canonical JSON sees it."""
    body = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(body.encode()).hexdigest()


def _left(
    targets: tuple[LocatedTarget, ...], report: InitialReport
) -> tuple[LocatedTarget, ...]:
    """The targets a report still shows, located on that report."""
    markers = report.markers or ()
    present = {(marker.rule, marker.key) for marker in markers}
    return tuple(
        target
        for target in targets
        if any((spot.rule, spot.key) in present for spot in target.locations)
    )


def _done(
    policy: Policy, targets: tuple[LocatedTarget, ...], report: InitialReport
) -> bool:
    """Whether a report leaves nothing to do under the task's strategy."""
    if policy.strategy in ("block_progress", "repair_progress"):
        return not (report.markers or ())
    return not _left(targets, report)


def _remaining(
    policy: Policy, targets: tuple[LocatedTarget, ...], report: InitialReport
) -> list[str]:
    """The violations still to clear, as the Actor is told them: "rule@key" each."""
    markers = report.markers or ()
    if policy.strategy in ("block_progress", "repair_progress"):
        return [f"{marker.rule}@{marker.key}" for marker in markers]
    declared = {(spot.rule, spot.key) for target in targets for spot in target.locations}
    return [
        f"{marker.rule}@{marker.key}"
        for marker in markers
        if (marker.rule, marker.key) in declared
    ]


def _answered(exchange: object) -> dict[str, object]:
    """One call of a program as the model may read it again."""
    kept = cast(Exchange, exchange)
    reply = kept.reply
    said: dict[str, object] = {"outcome": reply.outcome}
    if reply.value is not None:
        said["value"] = reply.value
    if reply.reason:
        said["reason"] = reply.reason
    return {
        "tool": kept.tool,
        "arguments": kept.arguments,
        "keywords": dict(kept.keywords),
        "reply": said,
    }


def _last(turn: Round) -> dict[str, object]:
    """What the previous turn taught, as plain data."""
    said: dict[str, object] = {"accepted": turn.accepted}
    asked = turn.decision.decision
    if asked is not None and asked.kind == "refused":
        said["refused"] = asked.reason
    if turn.program is not None:
        said["program"] = {
            "outcome": turn.program.outcome,
            "reason": turn.program.reason,
            "calls": [_answered(call) for call in turn.program.exchanges],
        }
    if turn.expansion is not None:
        said["expansion"] = {
            "outcome": turn.expansion.outcome,
            "reason": turn.expansion.reason,
            "exit_reason": turn.expansion.exit_reason,
            "gaps": list(turn.expansion.gaps),
            "unsettled": list(turn.expansion.unsettled),
            "blockers": [blocker.kind for blocker in turn.expansion.blockers],
        }
    if turn.verdict is not None:
        said["check"] = {
            "decision": turn.verdict.decision,
            "reason": turn.verdict.reason,
            "removed": turn.verdict.removed,
            "added": turn.verdict.added,
            "retained": turn.verdict.retained,
            "by_rule": {
                rule: [counts.removed, counts.added, counts.retained]
                for rule, counts in turn.verdict.by_rule.items()
            },
            "residual": [
                [spot.rule, spot.key, count] for spot, count in turn.verdict.residual
            ],
        }
    if turn.submit is not None:
        submit = turn.submit.decision
        said["submit"] = {
            "outcome": turn.submit.outcome,
            "kind": None if submit is None else submit.kind,
        }
    return said


_SHOWN_TARGETS = 16


def _shown(
    work: Workspace,
    policy: Policy,
    targets: tuple[LocatedTarget, ...],
    last: Round | None,
) -> str:
    """What the model is shown this turn, as text.

    The visible task lists at most ``_SHOWN_TARGETS`` remaining violations;
    when more remain, ``targets_total`` gives their count. The full target
    set stays in the policy and record; only the model-visible facts are
    trimmed so the prompt stays inside the external input budget.
    """
    remaining = _remaining(policy, targets, work.report)
    task: dict[str, object] = {
        "strategy": policy.strategy,
        "targets": remaining[:_SHOWN_TARGETS],
    }
    if len(remaining) > _SHOWN_TARGETS:
        task["targets_total"] = len(remaining)
    facts: dict[str, object] = {
        "task": task,
        "now": {
            "parent": work.parent.digest,
            "revision": None if work.draft is None else work.draft.revision,
        },
    }
    if last is not None:
        facts["last"] = _last(last)
    return json.dumps(facts, sort_keys=True, ensure_ascii=False)


_PAGES = ("objects_truncated", "relations_truncated")


def _queries(gaps: Sequence[str], step_dbu: int) -> list[Query]:
    """The looks there are for these gaps: farther out by a step, or one more page.

    A gap with no look, as a relation that could not be measured, is left
    to the formal check, which covers it.
    """
    return [
        Query(gap, reach_dbu=step_dbu)
        if gap.startswith("reaches_window_")
        else Query(gap)
        for gap in gaps
        if gap.startswith("reaches_window_") or gap in _PAGES
    ]


def _ran(permit: Permit, run: Callable[[], T]) -> tuple[T | None, str]:
    """Run one call inside its booked permit.

    Returns what the call found and "", or None and why nothing came of it:
    the task's time ran out, or the call could not start. A call that raises
    is not a verdict on the geometry, and is not reported as one.
    """
    try:
        found = permit.start(lambda timeout: run())
    except BudgetExhausted as exc:
        return None, f"the task ran out of time before it: {exc}"
    except (Exception, SystemExit) as wrong:
        return None, f"it could not start: {_said(wrong)}"
    try:
        permit.complete()
    except BudgetExhausted as exc:
        return None, f"it ran out of the task's time: {exc}"
    return found, ""


def diagnose(
    state: InitialState, actor: Actor, tools: Tools, budget: RepairBudget
) -> RepairTrace:
    """Run the loop until the task is done or nothing more can be learned.

    Each turn asks the Actor, runs what it sent through the dispatcher, and,
    when a draft was locked for verification, books a formal check for it if
    the evidence allows one. A candidate is accepted only when G2 lets it
    advance and the Actor asked for the submit; the parent never moves
    otherwise, and after an acceptance the targets are located again on the
    new report. The Runtime proposes no repair of its own. Nothing a model,
    a program or the backend does makes this raise; only a backend that
    cannot open the layout or has conflicting ledger bindings does.
    """
    if isinstance(tools, MeteredTools):
        if tools.ledger is not budget.ledger or tools.charge != budget.charge:
            raise ValueError("backend ledger or charge does not match the repair task")
    opening = tools.opening()
    work = Workspace(opening.parent, opening.report, opening.rules, bounds=opening.bounds)
    rounds: list[Round] = []
    attempts: list[Draft] = []
    noted = 0
    accepted = 0
    checks = 0

    def end(outcome: Outcome, reason: str, left: tuple[LocatedTarget, ...]) -> RepairTrace:
        return RepairTrace(
            outcome=outcome,
            reason=reason,
            parent=work.parent,
            report=work.report,
            rounds=tuple(rounds),
            left=left,
            accepted=accepted,
            formal_checks=checks,
            attempts=tuple(attempts),
        )

    if state.status != "READY":
        return end(cast(Outcome, state.status), state.reason, ())
    policy = state.policy
    if policy is None:
        raise ValueError("a task that is ready carries its acceptance policy")
    targets = state.targets
    if (
        opening.parent.digest != state.original_sha256
        or opening.report.report_sha256 != state.report_sha256
    ):
        # Not the image, or not the report, that R01 classified: nothing here counts.
        return end(
            "UNVERIFIED",
            "the opened layout or its report is not the one that was classified",
            (),
        )

    def unverified(reason: str) -> RepairTrace:
        return end("UNVERIFIED", reason, _left(targets, work.report))

    def progress(reason: str) -> RepairTrace:
        """How a repair stopped here stands. A report changes only on an acceptance."""
        left = _left(targets, work.report)
        if accepted:
            return end("PARTIAL", reason, left)
        return end("UNREPAIRED", reason, left)

    def booked(
        resource: Resource, what: str, purpose: str, event: str, digest: str
    ) -> Permit | str:
        """Hold one slot of ``resource`` for ``what``, or say why the task cannot pay."""
        try:
            return reserve(
                budget.ledger,
                replace(
                    budget.charge,
                    resource=resource,
                    purpose=purpose,
                    event_id=event,
                    input_digest=digest,
                ),
            )
        except BudgetExhausted as exc:
            return f"no budget for {what}: {exc}"

    # The task's identity, checked once, before anything is booked under it.
    identically = Binding(
        run_id=budget.charge.run_id,
        task_id=budget.charge.task_id,
        revision=budget.charge.revision,
        attempt_id=budget.charge.attempt_id,
        event_id=budget.charge.event_id,
        parent_digest=opening.parent.digest,
    )
    seen: set[tuple[str, str]] = set()
    checked: set[str] = set()
    while True:
        # Nothing can be learned or mended without a program to run, and
        # nothing accepted without a formal check: stop before paying for an ask.
        needs: tuple[tuple[Resource, str], ...] = (
            ("program", "a program"),
            ("drc", "the formal check"),
        )
        for resource, what in needs:
            if budget.ledger.balance(resource).remaining <= 0:
                return progress(f"no budget for {what}: none left")
        number = len(rounds) + 1
        tag = f"{budget.charge.event_id}:{number}"
        shown = _shown(work, policy, targets, rounds[-1] if rounds else None)
        asking = ApiBudget(
            budget.ledger, replace(budget.charge, purpose="act", event_id=f"{tag}.act")
        )
        decision = actor(shown, asking)
        rounds.append(
            Round(number=number, shown=shown, parent=work.parent.digest, decision=decision)
        )
        if decision.outcome != "ANSWERED":
            return progress(f"the model did not answer: {decision.reason}")
        request = decision.decision
        if request is None:
            return progress("the model answered nothing that could be read")
        if request.kind == "stop":
            return progress(f"the Actor stopped: {request.reason}")
        program = request.program
        if request.kind == "refused" or program is None:
            # The answer was refused. Shown why, the Actor may answer again;
            # the same refused answer again brings nothing new.
            mark = ("refused", decision.response or "")
            if mark in seen:
                return progress("no new evidence: the same refused answer came twice")
            seen.add(mark)
            continue

        # Running the same program on the same draft teaches nothing new.
        basis = program.basis
        source = _digest(
            [
                program.source,
                None
                if basis is None
                else [
                    basis.target,
                    basis.checkpoint,
                    dict(basis.parameters),
                    basis.expected,
                    list(basis.recheck),
                ],
            ]
        )
        mark = (
            work.parent.digest if work.draft is None else draft_identity(work.draft),
            source,
        )
        if mark in seen:
            return progress("no new evidence: this program already ran on this draft")
        seen.add(mark)
        context = Context(
            binding=replace(
                identically, event_id=tag, parent_digest=work.parent.digest
            ),
            ledger=budget.ledger,
            work=work,
            limits=budget.view,
            basis=basis,
            edits=budget.edits,
        )
        held = booked("program", "a program", request.kind, f"{tag}.program", source)
        if isinstance(held, str):
            return progress(held)
        found, why = _ran(
            held,
            lambda: execute(program.source, budget.program, ToolChannel(context)),
        )
        if found is None:
            return progress(f"the program did not finish: {why}")
        rounds[-1] = replace(rounds[-1], program=found)
        attempts.extend(work.attempts[noted:])
        noted = len(work.attempts)
        if not found.exchanges:
            return progress("no new evidence: the program called no tool")

        locked = work.locked
        if locked is None:
            continue
        try:
            candidate = Candidate(
                locked.parent, locked.draft, locked.first, tools.settles(locked)
            )
        except (Exception, SystemExit) as wrong:
            work.reopen()
            return unverified(
                f"the backend's word on the candidate could not be taken: {_said(wrong)}"
            )
        identity = draft_identity(locked.draft)
        rounds[-1] = replace(rounds[-1], candidate=candidate, lineage=work.lineage)
        if identity in checked:
            # The same draft was already sent: the same report would come back.
            work.reopen()
            already = "no new evidence: this draft was already sent for a formal check"
            return progress(already)
        expansion = expand(
            candidate,
            _queries(candidate.first.gaps, budget.step_dbu),
            Expansion(
                budget.ledger, replace(budget.charge, event_id=tag), budget.reach_dbu
            ),
        )
        rounds[-1] = replace(rounds[-1], expansion=expansion)
        if expansion.outcome != "READY_TO_VERIFY":
            # Out, or not seen enough: no formal check is spent on it.
            work.reopen()
            continue
        held = booked("drc", "the formal check", "formal", f"{tag}.drc", identity)
        if isinstance(held, str):
            work.reopen()
            return progress(held)
        verification: Verification | None
        if isinstance(tools, MeteredTools):
            try:
                verification = tools.check_with_permit(candidate, held)
                why = ""
            except (Exception, SystemExit) as wrong:
                verification, why = None, _said(wrong)
        else:
            verification, why = _ran(held, lambda: tools.check(candidate))
        if verification is None or why:
            work.reopen()
            came = why or "it answered nothing that is a verification"
            return unverified(f"the formal check came to nothing: {came}")
        rounds[-1] = replace(rounds[-1], verification=verification)
        checked.add(identity)
        checks += 1
        if verification.status == "VERIFIED" and (
            verification.parent_digest != work.parent.digest
            or verification.revision != locked.draft.revision
        ):
            work.reopen()
            return unverified(
                "the formal check names another parent or revision than the candidate's"
            )
        try:
            verdict = judge(verification, policy)
        except (Exception, SystemExit) as wrong:
            work.reopen()
            return unverified(
                f"the formal check's evidence could not be judged: {_said(wrong)}"
            )
        rounds[-1] = replace(rounds[-1], verdict=verdict)
        if verdict.decision not in ("ADVANCE", "REJECTED"):
            # Neither accepted nor refused on the geometry: the evidence did not
            # decide, and asking again would not change that.
            work.reopen()
            return unverified(
                f"the formal check did not decide the candidate: "
                f"{verdict.decision}: {verdict.reason}"
            )
        if not verdict.advance:
            work.reopen()
            continue

        apply = request.submit
        if not apply:
            # No application came with the program: ask for the submit decision.
            shown = _shown(work, policy, targets, rounds[-1])
            deciding = actor(
                shown,
                ApiBudget(
                    budget.ledger,
                    replace(budget.charge, purpose="submit", event_id=f"{tag}.submit"),
                ),
                phase="submit",
            )
            rounds[-1] = replace(rounds[-1], submit=deciding)
            answer = deciding.decision if deciding.outcome == "ANSWERED" else None
            apply = answer is not None and answer.kind == "submit" and answer.submit
            if not apply and answer is not None and answer.kind == "stop":
                work.reopen()
                return progress(f"the Actor stopped: {answer.reason}")
        if not apply:
            work.reopen()
            continue

        try:
            read = tools.read_back(candidate, verification)
        except (Exception, SystemExit) as wrong:
            work.reopen()
            return unverified(
                f"the accepted candidate could not be read back: {_said(wrong)}"
            )
        if read.report.markers is None or read.report.status != "VERIFIED":
            # An accepted candidate whose read-back cannot be counted as a
            # report is not accepted: None is never "no violation".
            work.reopen()
            return unverified(
                "the read-back of the accepted candidate is not a verified report: "
                f"{read.report.status} {read.report.reason}".rstrip()
            )
        if read.parent.digest == work.parent.digest:
            work.reopen()
            return unverified(
                "the read-back of the accepted candidate did not move the parent"
            )
        if dict(read.parent.objects) != dict(locked.draft.objects):
            # Whatever stands under a new digest, it is not the candidate that
            # was checked: nothing is accepted on the backend's word alone.
            work.reopen()
            return unverified(
                "the read-back of the accepted candidate is not the candidate"
            )
        work.accept(read.parent, read.report)
        accepted += 1
        noted = 0
        rounds[-1] = replace(rounds[-1], accepted=True, read=read)
        if _done(policy, targets, work.report):
            return end("COMPLETED", "every target is gone from the accepted report", ())


def _said(wrong: BaseException) -> str:
    """A tool's exception, named. A broken ``__str__`` must not hide it."""
    try:
        message = str(wrong)
    except BaseException:
        message = ""
    return f"{type(wrong).__name__}: {message}"
