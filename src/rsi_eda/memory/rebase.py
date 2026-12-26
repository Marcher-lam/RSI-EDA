"""L18: three-way comparison of a stale proposal against the current set."""

from dataclasses import dataclass, replace
from typing import Literal

from rsi_eda.memory.evidence import EvidenceFact, EvidenceReview
from rsi_eda.memory.overlap import Scope, compare_scopes
from rsi_eda.memory.revision import (
    FactRegistry,
    FactSpec,
    Match,
    Observation,
    Revision,
    ValueKind,
)
from rsi_eda.memory.snapshot import Snapshot

MergeOutcome = Literal["apply", "merge_evidence", "no_update", "coordinate", "reject"]

Bounds = tuple[int | None, int | None]


@dataclass(frozen=True)
class MergeDecision:
    outcome: MergeOutcome
    reason: str
    revision: Revision | None = None
    added_evidence: tuple[str, ...] = ()


def _condition_bounds(condition: Observation) -> Bounds | None:
    """Closed inclusive bounds for one observation; None when no proof rule exists."""
    value = condition.value
    operator = condition.operator
    if type(value) is bool:
        if operator != "eq":
            return None
        number = int(value)
        return (number, number)
    if type(value) is not int:
        return None
    if operator == "eq":
        return (value, value)
    if operator == "gt":
        return (value + 1, None)
    if operator == "gte":
        return (value, None)
    if operator == "lt":
        return (None, value - 1)
    if operator == "lte":
        return (None, value)
    return None


def _fact_bounds(match: Match) -> dict[str, Bounds] | None:
    bounds: dict[str, Bounds] = {}
    for condition in match.required_observations:
        current = _condition_bounds(condition)
        if current is None:
            return None
        low, high = current
        previous = bounds.get(condition.fact)
        if previous is not None:
            prev_low, prev_high = previous
            if prev_low is not None:
                low = prev_low if low is None else max(prev_low, low)
            if prev_high is not None:
                high = prev_high if high is None else min(prev_high, high)
            if low is not None and high is not None and low > high:
                return None
        bounds[condition.fact] = (low, high)
    return bounds


def _narrowed(current: Match, original: Match) -> bool:
    if (
        current.rule_bundle != original.rule_bundle
        or current.physical_relation != original.physical_relation
        or current.topology != original.topology
    ):
        return False
    current_bounds = _fact_bounds(current)
    original_bounds = _fact_bounds(original)
    if current_bounds is None or original_bounds is None:
        return False
    for fact, (orig_low, orig_high) in original_bounds.items():
        if fact not in current_bounds:
            return False
        cur_low, cur_high = current_bounds[fact]
        if orig_low is not None and (cur_low is None or cur_low < orig_low):
            return False
        if orig_high is not None and (cur_high is None or cur_high > orig_high):
            return False
    return current_bounds != original_bounds


def _merge_refs(
    existing: tuple[str, ...], incoming: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    added = tuple(dict.fromkeys(ref for ref in incoming if ref not in existing))
    return existing + added, added


def _candidate(
    previous: Revision, intent: Revision, evidence_refs: tuple[str, ...]
) -> Revision:
    return replace(
        previous,
        revision=previous.revision + 1,
        previous_revision=previous.revision,
        evidence_refs=evidence_refs,
        change_reason=intent.change_reason,
    )


def _evidence_problem(intent: Revision, evidence: EvidenceReview) -> str | None:
    if evidence.problems or not evidence.publishable or not evidence.facts:
        return "evidence is not sealed for publication"
    cited = {fact.evidence_id: fact for fact in evidence.facts}
    if not set(intent.evidence_refs) <= set(cited):
        return "revision cites evidence outside the sealed review"
    if any(
        cited[ref].rule_bundle != intent.match.rule_bundle
        for ref in intent.evidence_refs
    ):
        return "cited evidence belongs to an incompatible rule bundle"
    return None


def _same_core(left: Revision, right: Revision) -> bool:
    return (
        left.status == right.status
        and left.match == right.match
        and left.guidance == right.guidance
        and left.skill_refs == right.skill_refs
    )


def _fact_negative(fact: EvidenceFact) -> bool:
    return fact.outcome == "failed" or fact.hard_status == "REJECTED"


def _fact_positive(fact: EvidenceFact) -> bool:
    return fact.hard_status == "PASSED" and fact.outcome != "failed"


def _polarity(
    refs: tuple[str, ...], evidence: EvidenceReview
) -> tuple[bool, bool]:
    by_id = {fact.evidence_id: fact for fact in evidence.facts}
    positive = False
    negative = False
    for ref in refs:
        fact = by_id.get(ref)
        if fact is None:
            continue
        if _fact_positive(fact):
            positive = True
        if _fact_negative(fact):
            negative = True
    return positive, negative


def _evidence_conflict(
    current: Revision, intent: Revision, evidence: EvidenceReview
) -> bool:
    cur_pos, cur_neg = _polarity(current.evidence_refs, evidence)
    in_pos, in_neg = _polarity(intent.evidence_refs, evidence)
    if in_pos and in_neg:
        return True
    if cur_pos and in_neg:
        return True
    if cur_neg and in_pos:
        return True
    return False


def _overlap_registry(left: Revision, right: Revision) -> FactRegistry:
    facts: dict[str, FactSpec] = {}
    for revision in (left, right):
        for observation in revision.match.required_observations:
            value_type: ValueKind = (
                "bool" if type(observation.value) is bool else "int"
            )
            existing = facts.get(observation.fact)
            operators = (
                (observation.operator,)
                if existing is None
                else tuple(dict.fromkeys((*existing.operators, observation.operator)))
            )
            facts[observation.fact] = FactSpec(
                fact=observation.fact,
                value_type=value_type,
                unit=observation.unit,
                operators=operators,
                source="memory",
                scope="interval",
            )
    return FactRegistry(
        facts=facts,
        rule_bundles=frozenset(
            {left.match.rule_bundle, right.match.rule_bundle}
        ),
    )


def _scope_overlap(left: Revision, right: Revision) -> str:
    registry = _overlap_registry(left, right)
    left_scope = Scope(
        revision=left,
        action="",
        action_object="",
        interval=(0, 1),
        protections=(),
    )
    right_scope = Scope(
        revision=right,
        action="",
        action_object="",
        interval=(0, 1),
        protections=(),
    )
    return compare_scopes(left_scope, right_scope, registry).outcome


def _conflicts_with(
    peer: Revision, candidate: Revision, evidence: EvidenceReview
) -> bool:
    if peer.experience_id == candidate.experience_id:
        return False
    if peer.guidance == candidate.guidance and peer.status == candidate.status:
        return False
    if peer.match == candidate.match:
        return True
    if (
        peer.match.rule_bundle != candidate.match.rule_bundle
        or peer.match.physical_relation != candidate.match.physical_relation
        or peer.match.topology != candidate.match.topology
    ):
        return False
    if _scope_overlap(peer, candidate) == "disjoint":
        return False
    cand_pos, cand_neg = _polarity(candidate.evidence_refs, evidence)
    peer_pos, peer_neg = _polarity(peer.evidence_refs, evidence)
    return bool((cand_pos and peer_neg) or (cand_neg and peer_pos))


def conflicting_peers(
    current: Snapshot, candidate: Revision, evidence: EvidenceReview
) -> tuple[Revision, ...]:
    return tuple(
        entry.value
        for entry in current.entries
        if _conflicts_with(entry.value, candidate, evidence)
    )


def _peer_conflict(
    current: Snapshot, candidate: Revision, evidence: EvidenceReview
) -> str | None:
    peers = conflicting_peers(current, candidate, evidence)
    return peers[0].experience_id if peers else None


def _apply(
    current: Snapshot,
    intent: Revision,
    reason: str,
    evidence: EvidenceReview,
) -> MergeDecision:
    peer = _peer_conflict(current, intent, evidence)
    if peer is not None:
        return MergeDecision(
            "coordinate",
            f"cross-entry conflict with {peer} on the same scope; coordination required",
        )
    return MergeDecision("apply", reason, revision=intent)


def rebase(
    original: Snapshot,
    current: Snapshot,
    intent: Revision,
    evidence: EvidenceReview,
) -> MergeDecision:
    problem = _evidence_problem(intent, evidence)
    if problem is not None:
        return MergeDecision("reject", problem)
    experience_id = intent.experience_id
    old = original.revision_for(experience_id)
    cur = current.revision_for(experience_id)

    if cur is not None and cur.status == "retired" and intent.status != "retired":
        return MergeDecision(
            "reject", "current revision is retired; retired conditions are not restored"
        )
    if cur is not None and intent.match.rule_bundle != cur.match.rule_bundle:
        return MergeDecision(
            "reject",
            "rule bundle differs from the current revision; "
            "evidence is not migrated across incompatible rule configs",
        )
    if cur is None:
        if old is not None:
            return MergeDecision(
                "reject", "experience is absent from the current snapshot"
            )
        if intent.revision != 1 or intent.previous_revision is not None:
            return MergeDecision("reject", "new experience must start at revision 1")
        return _apply(
            current,
            intent,
            "applied new experience on the current set",
            evidence,
        )

    if old is not None and cur == old:
        if intent.previous_revision != cur.revision or intent.revision != cur.revision + 1:
            return MergeDecision(
                "reject", "intent does not continue the current revision"
            )
        return _apply(
            current,
            intent,
            "baseline unchanged for this experience; revalidated against the current set",
            evidence,
        )

    same_core = _same_core(intent, cur)
    narrowed_evidence_only = (
        old is not None
        and _narrowed(cur.match, old.match)
        and intent.match == old.match
        and intent.guidance == cur.guidance
        and intent.status == cur.status
    )
    if same_core or narrowed_evidence_only:
        if _evidence_conflict(cur, intent, evidence):
            return MergeDecision(
                "coordinate",
                "cited evidence conflicts with the current conclusion; "
                "coordination required",
            )
        merged, added = _merge_refs(cur.evidence_refs, intent.evidence_refs)
        if not added:
            detail = (
                "current narrowed revision already covers the intent"
                if narrowed_evidence_only
                else "current revision already covers the intent"
            )
            return MergeDecision("no_update", detail)
        candidate = _candidate(cur, intent, merged)
        peer = _peer_conflict(current, candidate, evidence)
        if peer is not None:
            return MergeDecision(
                "coordinate",
                f"cross-entry conflict with {peer} on the same scope; coordination required",
            )
        return MergeDecision(
            "merge_evidence",
            "appended deduplicated evidence on the narrowed sub-scope",
            revision=candidate,
            added_evidence=added,
        )

    if intent.guidance != cur.guidance or intent.status != cur.status:
        return MergeDecision(
            "coordinate",
            "conclusion, action, or recheck requirements changed; "
            "coordination required, no field-by-field merge",
        )
    return MergeDecision(
        "coordinate",
        "scope changed incompatibly with the current revision; coordination required",
    )
