"""L20: resolve the effective recommended range during a dispute."""

from dataclasses import dataclass, replace
from typing import Literal

from rsi_eda.memory.dispute import Dispute, DisputeScope, credible, polarity
from rsi_eda.memory.evidence import EvidenceFact, EvidenceReview
from rsi_eda.memory.overlap import Scope
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.revision import Revision, Status

ResolutionOperation = Literal[
    "keep", "merge", "narrow", "split", "defer", "reject"
]
ResolutionOutcome = Literal["split", "pause"]


@dataclass(frozen=True)
class ResolutionProposal:
    """Learn's suggestion for handling a dispute; Runtime decides the plan."""

    operation: ResolutionOperation
    reason: str = ""


@dataclass(frozen=True)
class DisputeProposition:
    """DRS-selectable proposition and open facts kept while a range is paused."""

    statement: str
    scope: DisputeScope
    open_facts: tuple[str, ...]
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class PlannedEntry:
    experience_id: str
    revision: Revision
    status: Status
    interval: tuple[int, int] | None
    source_experience_id: str
    source_revision: int


@dataclass(frozen=True)
class RevisionPlan:
    outcome: ResolutionOutcome
    entries: tuple[PlannedEntry, ...]
    proposition: DisputeProposition
    reason: str
    retired: tuple[tuple[str, int], ...] = ()


def _proposition(dispute: Dispute) -> DisputeProposition:
    scope = dispute.key.scope
    facts = sorted(
        {
            observation.fact
            for item in dispute.revisions
            for observation in item.match.required_observations
        }
    )
    statement = (
        f"DRS proposition: under {scope.rule_bundle}, {scope.action} on interval "
        f"({scope.interval[0]}, {scope.interval[1]}) has conflicting credible "
        "results; which local condition determines the outcome?"
    )
    return DisputeProposition(
        statement=statement,
        scope=scope,
        open_facts=tuple(facts),
        evidence=dispute.key.evidence,
    )


def _entry_id(
    source_id: str,
    source_revision: int,
    status: Status,
    interval: tuple[int, int] | None,
    excluded: set[str],
) -> str:
    number = int(
        canonical_digest(
            {
                "source": source_id,
                "revision": source_revision,
                "status": status,
                "interval": None if interval is None else list(interval),
            }
        )[:8],
        16,
    ) % 1_000_000
    while True:
        candidate = f"exp-{number:06d}"
        if candidate not in excluded:
            return candidate
        number = (number + 1) % 1_000_000


def _fact_scope(fact: EvidenceFact) -> DisputeScope | None:
    if fact.interval is None or not fact.action:
        return None
    low, high = fact.interval
    return DisputeScope(
        action=fact.action,
        interval=(low, high) if low <= high else (high, low),
        rule_bundle=fact.rule_bundle,
        unit=fact.unit,
    )


def _evidence_verified(dispute: Dispute, evidence: EvidenceReview) -> bool:
    if evidence.problems or not evidence.publishable or not evidence.facts:
        return False
    by_id = {fact.evidence_id: fact for fact in evidence.facts}
    scope = dispute.key.scope
    polarities: set[str] = set()
    for ref in dispute.key.evidence:
        fact = by_id.get(ref)
        if fact is None or not credible(fact):
            return False
        if _fact_scope(fact) != scope:
            return False
        polarities.add(polarity(fact))
    return {"positive", "negative"} <= polarities


def _boundary(
    current: Scope, dispute: Dispute
) -> tuple[tuple[int, int], tuple[tuple[int, int], ...]] | None:
    scope = dispute.key.scope
    revision = current.revision
    if current.action != scope.action:
        return None
    # The comparable scope from L17 is incomplete without the action object and
    # protections; a missing field prevents proving a separable boundary.
    if (
        current.action_object is None
        or current.protections is None
        or current.interval is None
    ):
        return None
    if revision.match.rule_bundle != scope.rule_bundle:
        return None
    if any(
        observation.unit != scope.unit
        for observation in revision.match.required_observations
    ):
        return None
    cur_low, cur_high = sorted(current.interval)
    dispute_low, dispute_high = scope.interval
    low = max(cur_low, dispute_low)
    high = min(cur_high, dispute_high)
    if low >= high:
        return None
    pieces: list[tuple[int, int]] = []
    if cur_low < low:
        pieces.append((cur_low, low))
    if high < cur_high:
        pieces.append((high, cur_high))
    if not pieces:
        return None
    return (low, high), tuple(pieces)


def _pause(
    source: Revision,
    interval: tuple[int, int] | None,
    proposition: DisputeProposition,
    reason: str,
) -> RevisionPlan:
    paused = replace(
        source,
        revision=source.revision + 1,
        previous_revision=source.revision,
        status="pending",
        match=replace(source.match, interval=interval),
        change_reason=f"pause disputed range: {reason}",
    )
    entry = PlannedEntry(
        experience_id=source.experience_id,
        revision=paused,
        status="pending",
        interval=interval,
        source_experience_id=source.experience_id,
        source_revision=source.revision,
    )
    return RevisionPlan(
        outcome="pause",
        entries=(entry,),
        proposition=proposition,
        reason=reason,
    )


def _clone(
    source: Revision,
    new_id: str,
    status: Status,
    interval: tuple[int, int] | None,
    reason: str,
) -> Revision:
    return replace(
        source,
        experience_id=new_id,
        revision=1,
        previous_revision=None,
        status=status,
        match=replace(source.match, interval=interval),
        change_reason=(
            f"split from {source.experience_id}@{source.revision}: {reason}"
        ),
    )


def _entry(
    source: Revision,
    entry_id: str,
    status: Status,
    interval: tuple[int, int],
    reason: str,
) -> PlannedEntry:
    return PlannedEntry(
        experience_id=entry_id,
        revision=_clone(source, entry_id, status, interval, reason),
        status=status,
        interval=interval,
        source_experience_id=source.experience_id,
        source_revision=source.revision,
    )


def resolve_dispute(
    dispute: Dispute,
    current: Scope,
    proposal: ResolutionProposal,
    evidence: EvidenceReview,
) -> RevisionPlan:
    proposition = _proposition(dispute)
    source = current.revision
    if source.status == "retired":
        return RevisionPlan(
            outcome="pause",
            entries=(),
            proposition=proposition,
            reason="current revision is retired; retired entries are not revived",
        )
    if proposal.operation != "split":
        return _pause(
            source,
            current.interval,
            proposition,
            f"proposal operation {proposal.operation!r} does not authorize an "
            "automatic split; disputed range paused",
        )
    if source.status != "recommended":
        return _pause(
            source,
            current.interval,
            proposition,
            "current revision is not recommended; nothing to split",
        )
    if not _evidence_verified(dispute, evidence):
        return _pause(
            source,
            current.interval,
            proposition,
            "evidence is insufficient to verify the dispute boundary",
        )
    boundary = _boundary(current, dispute)
    if boundary is None:
        return _pause(
            source,
            current.interval,
            proposition,
            "cannot prove a separable boundary; pausing the whole experience",
        )
    overlap, remainders = boundary
    excluded: set[str] = {source.experience_id} | {
        item.split("@")[0] for item in dispute.key.revisions
    }
    entries: list[PlannedEntry] = []
    pending_id = _entry_id(
        source.experience_id, source.revision, "pending", overlap, excluded
    )
    excluded.add(pending_id)
    entries.append(
        _entry(source, pending_id, "pending", overlap, proposal.reason)
    )
    for piece in remainders:
        entry_id = _entry_id(
            source.experience_id,
            source.revision,
            "recommended",
            piece,
            excluded,
        )
        excluded.add(entry_id)
        entries.append(
            _entry(source, entry_id, "recommended", piece, proposal.reason)
        )
    return RevisionPlan(
        outcome="split",
        entries=tuple(entries),
        proposition=proposition,
        reason="split the disputed overlap into a pending entry and kept the "
        "remainder recommended",
        retired=((source.experience_id, source.revision),),
    )
