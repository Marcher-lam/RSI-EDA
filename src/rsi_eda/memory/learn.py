"""L03: Learn proposals from one sealed task record."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from rsi_eda.memory.eligibility import SealedSource, provenance_problem

Operation = Literal["add", "refine", "merge", "dispute", "no_update"]
ClaimKind = Literal["positive", "negative", "counterexample", "general_fix", "causal"]

_OPERATIONS = frozenset({"add", "refine", "merge", "dispute", "no_update"})
_CLAIM_KINDS = frozenset({"positive", "negative", "counterexample", "general_fix", "causal"})


@dataclass(frozen=True)
class Claim:
    text: str
    kind: ClaimKind = "positive"
    scope: str = ""
    uses_deletion: bool = False
    uses_fixed_coordinate: bool = False
    causal_without_control: bool = False


@dataclass(frozen=True)
class LearnBinding:
    task_id: str
    revision: int
    origin: str
    split: str
    view_id: str
    view: tuple[str, ...]


@dataclass(frozen=True)
class TaskRecord:
    task_id: str
    revision: int
    terminal: str
    inputs: tuple[str, ...]
    actions: tuple[str, ...]
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class SealedTask:
    task_id: str
    run_id: str
    revision: int
    origin: str
    split: str
    sealed: bool
    terminal: str | None
    inputs: tuple[str, ...]
    actions: tuple[str, ...]
    evidence: tuple[str, ...]
    scope: str
    prohibitions: tuple[str, ...]
    recheck: tuple[str, ...]
    siblings: tuple[TaskRecord, ...] = ()
    session_summaries: tuple[str, ...] = ()


@dataclass(frozen=True)
class LearnContext:
    """Frozen view handed to the proposer: only this task's authorized facts."""

    task_id: str
    run_id: str
    revision: int
    origin: str
    split: str
    terminal: str
    inputs: tuple[str, ...]
    actions: tuple[str, ...]
    evidence: tuple[str, ...]
    view_id: str
    view: tuple[str, ...]
    scope: str
    prohibitions: tuple[str, ...]
    recheck: tuple[str, ...]


@dataclass(frozen=True)
class ProposerDecision:
    operation: Operation
    reason: str
    citations: tuple[str, ...]
    claims: tuple[Claim, ...] = ()


@dataclass(frozen=True)
class Proposal:
    admitted: bool
    operation: Operation
    reason: str
    task_id: str
    run_id: str
    revision: int
    scope: str
    prohibitions: tuple[str, ...]
    recheck: tuple[str, ...]
    citations: tuple[str, ...]
    claims: tuple[Claim, ...]
    calls: int
    budget: int
    view_id: str
    publish_request: None = None


Proposer = Callable[[LearnContext], ProposerDecision]


def _blocked(
    binding: LearnBinding,
    sealed_task: SealedTask,
    budget: int,
    reason: str,
    *,
    calls: int = 0,
) -> Proposal:
    return Proposal(
        admitted=False,
        operation="no_update",
        reason=reason,
        task_id=sealed_task.task_id,
        run_id=sealed_task.run_id,
        revision=sealed_task.revision,
        scope=sealed_task.scope,
        prohibitions=sealed_task.prohibitions,
        recheck=sealed_task.recheck,
        citations=(),
        claims=(),
        calls=calls,
        budget=budget,
        view_id=binding.view_id,
    )


def propose(
    binding: LearnBinding,
    sealed_task: SealedTask,
    proposer: Proposer,
    budget: int,
) -> Proposal:
    if binding.task_id != sealed_task.task_id or binding.revision != sealed_task.revision:
        return _blocked(binding, sealed_task, budget, "binding does not match the task record")
    if binding.origin != sealed_task.origin or binding.split != sealed_task.split:
        return _blocked(binding, sealed_task, budget, "binding provenance does not match")
    if not sealed_task.sealed or sealed_task.terminal is None:
        return _blocked(binding, sealed_task, budget, "task terminal is not sealed")
    source = SealedSource(
        seal_id=sealed_task.task_id,
        origin=sealed_task.origin,
        split=sealed_task.split,
        sealed=sealed_task.sealed,
    )
    problem = provenance_problem(source)
    if problem is not None:
        return _blocked(binding, sealed_task, budget, problem)
    if budget < 1:
        return _blocked(binding, sealed_task, budget, "learn budget exhausted")

    context = LearnContext(
        task_id=sealed_task.task_id,
        run_id=sealed_task.run_id,
        revision=sealed_task.revision,
        origin=sealed_task.origin,
        split=sealed_task.split,
        terminal=sealed_task.terminal,
        inputs=sealed_task.inputs,
        actions=sealed_task.actions,
        evidence=sealed_task.evidence,
        view_id=binding.view_id,
        view=binding.view,
        scope=sealed_task.scope,
        prohibitions=sealed_task.prohibitions,
        recheck=sealed_task.recheck,
    )
    decision = proposer(context)
    if decision.operation not in _OPERATIONS:
        return _blocked(
            binding, sealed_task, budget,
            f"unknown operation {decision.operation!r}", calls=1,
        )
    if any(claim.kind not in _CLAIM_KINDS for claim in decision.claims):
        return _blocked(binding, sealed_task, budget, "unknown claim kind", calls=1)
    if any(ref not in sealed_task.evidence for ref in decision.citations):
        return _blocked(
            binding, sealed_task, budget, "citation outside sealed evidence", calls=1
        )
    return Proposal(
        admitted=True,
        operation=decision.operation,
        reason=decision.reason,
        task_id=sealed_task.task_id,
        run_id=sealed_task.run_id,
        revision=sealed_task.revision,
        scope=sealed_task.scope,
        prohibitions=sealed_task.prohibitions,
        recheck=sealed_task.recheck,
        citations=decision.citations,
        claims=decision.claims,
        calls=1,
        budget=budget,
        view_id=binding.view_id,
    )
