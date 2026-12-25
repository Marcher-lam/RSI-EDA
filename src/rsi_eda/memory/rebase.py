"""L18: three-way comparison of a stale proposal against the current set."""

from dataclasses import dataclass, replace
from typing import Literal

from rsi_eda.memory.evidence import EvidenceReview
from rsi_eda.memory.revision import Match, Observation, Revision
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


def _peer_conflict(current: Snapshot, candidate: Revision) -> str | None:
    for entry in current.entries:
        peer = entry.value
        if peer.experience_id == candidate.experience_id:
            continue
        if peer.match == candidate.match and (
            peer.guidance != candidate.guidance
            or peer.status != candidate.status
        ):
            return peer.experience_id
    return None


def _apply(current: Snapshot, intent: Revision, reason: str) -> MergeDecision:
    peer = _peer_conflict(current, intent)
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
        return _apply(current, intent, "applied new experience on the current set")

    if old is not None and cur == old:
        if intent.previous_revision != cur.revision or intent.revision != cur.revision + 1:
            return MergeDecision(
                "reject", "intent does not continue the current revision"
            )
        return _apply(
            current,
            intent,
            "baseline unchanged for this experience; revalidated against the current set",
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
        merged, added = _merge_refs(cur.evidence_refs, intent.evidence_refs)
        if not added:
            detail = (
                "current narrowed revision already covers the intent"
                if narrowed_evidence_only
                else "current revision already covers the intent"
            )
            return MergeDecision("no_update", detail)
        candidate = _candidate(cur, intent, merged)
        peer = _peer_conflict(current, candidate)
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
