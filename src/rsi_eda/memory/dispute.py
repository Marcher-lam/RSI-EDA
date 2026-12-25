"""L19: register a reviewable dispute between conflicting experiences."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from rsi_eda.memory.evidence import EvidenceFact, EvidenceReview
from rsi_eda.memory.rebase import MergeDecision
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.revision import Revision

DisputeOutcome = Literal["registered", "duplicate", "no_dispute"]

# Fact polarity follows the G3 conventions in g3.py: a formal PASSED result that
# did not fail is positive; a failed outcome or REJECTED hard check is negative.
_CREDIBLE_HARD = frozenset({"PASSED", "REJECTED"})
_NON_CREDIBLE_OUTCOMES = frozenset(
    {"error", "tool_error", "timeout", "rehearsal", "guessed"}
)


@dataclass(frozen=True)
class DisputeScope:
    action: str
    interval: tuple[int, int]
    rule_bundle: str
    unit: str


@dataclass(frozen=True)
class DisputeKey:
    revisions: tuple[str, ...]
    scope: DisputeScope
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class Dispute:
    dispute_id: str
    key: DisputeKey
    revisions: tuple[Revision, ...]
    claims: tuple[str, ...]
    reason: str
    snapshot_id: str | None = None
    commit_id: str | None = None
    status: Literal["open"] = "open"


@dataclass(frozen=True)
class DisputeDecision:
    status: DisputeOutcome
    reason: str
    dispute: Dispute | None = None
    learn_coordination: bool = False


def credible(fact: EvidenceFact) -> bool:
    return (
        fact.hard_status in _CREDIBLE_HARD
        and fact.outcome not in _NON_CREDIBLE_OUTCOMES
    )


def polarity(fact: EvidenceFact) -> Literal["positive", "negative", "none"]:
    if _positive(fact):
        return "positive"
    if _negative(fact):
        return "negative"
    return "none"


def _positive(fact: EvidenceFact) -> bool:
    return fact.hard_status == "PASSED" and fact.outcome != "failed"


def _negative(fact: EvidenceFact) -> bool:
    return fact.outcome == "failed" or fact.hard_status == "REJECTED"


def _interval_key(fact: EvidenceFact) -> tuple[int, int] | None:
    if fact.interval is None:
        return None
    low, high = fact.interval
    return (low, high) if low <= high else (high, low)


def _scope_of(fact: EvidenceFact) -> DisputeScope | None:
    interval = _interval_key(fact)
    if interval is None or not fact.action:
        return None
    return DisputeScope(
        action=fact.action,
        interval=interval,
        rule_bundle=fact.rule_bundle,
        unit=fact.unit,
    )


def _scope_key(
    scope: DisputeScope,
) -> tuple[str, tuple[int, int], str, str]:
    return (scope.action, scope.interval, scope.rule_bundle, scope.unit)


def _cited(
    revision: Revision, evidence: EvidenceReview
) -> tuple[EvidenceFact, ...]:
    refs = set(revision.evidence_refs)
    return tuple(
        fact
        for fact in evidence.facts
        if fact.evidence_id in refs and credible(fact)
    )


def _opposing(
    left_fact: EvidenceFact, right_fact: EvidenceFact
) -> bool:
    left_scope = _scope_of(left_fact)
    if left_scope is None or _scope_of(right_fact) != left_scope:
        return False
    return (_positive(left_fact) and _negative(right_fact)) or (
        _negative(left_fact) and _positive(right_fact)
    )


def open_dispute(
    comparison: MergeDecision,
    revisions: Sequence[Revision],
    evidence: EvidenceReview,
    prior: Sequence[Dispute],
    *,
    snapshot_id: str | None = None,
    commit_id: str | None = None,
) -> DisputeDecision:
    if comparison.outcome != "coordinate":
        return DisputeDecision(
            "no_dispute",
            "auto-merge did not fail with a semantic conflict; "
            "retry or rejection alone does not trigger coordination",
        )
    if evidence.problems or not evidence.publishable:
        return DisputeDecision(
            "no_dispute",
            "evidence has gaps or is not sealed; not queryable for a dispute",
        )
    ordered = sorted(revisions, key=lambda item: (item.experience_id, item.revision))
    side_facts: dict[tuple[str, int], tuple[EvidenceFact, ...]] = {
        (item.experience_id, item.revision): _cited(item, evidence)
        for item in ordered
    }
    pairs: list[tuple[DisputeScope, Revision, Revision]] = []
    for index, left in enumerate(ordered):
        if left.status == "retired":
            continue
        for right in ordered[index + 1 :]:
            if right.status == "retired" or right.experience_id == left.experience_id:
                continue
            left_facts = side_facts[(left.experience_id, left.revision)]
            right_facts = side_facts[(right.experience_id, right.revision)]
            for left_fact in left_facts:
                scope = _scope_of(left_fact)
                if scope is None:
                    continue
                for right_fact in right_facts:
                    if _opposing(left_fact, right_fact):
                        pairs.append((scope, left, right))
    if not pairs:
        return DisputeDecision(
            "no_dispute", "no opposite credible results on the same action and interval"
        )
    scope = min((item[0] for item in pairs), key=_scope_key)
    involved: dict[tuple[str, int], Revision] = {}
    for item_scope, left, right in pairs:
        if _scope_key(item_scope) != _scope_key(scope):
            continue
        involved[(left.experience_id, left.revision)] = left
        involved[(right.experience_id, right.revision)] = right
    ordered_involved = [involved[key] for key in sorted(involved)]
    if not any(item.status == "recommended" for item in ordered_involved):
        return DisputeDecision(
            "no_dispute",
            "conflict does not affect a recommended experience",
        )
    revision_ids = tuple(
        f"{item.experience_id}@{item.revision}" for item in ordered_involved
    )
    evidence_ids = tuple(
        sorted(
            {
                fact.evidence_id
                for item in ordered_involved
                for fact in side_facts[(item.experience_id, item.revision)]
                if _scope_of(fact) == scope
            }
        )
    )
    key = DisputeKey(revisions=revision_ids, scope=scope, evidence=evidence_ids)
    for existing in prior:
        if existing.key == key:
            return DisputeDecision(
                "duplicate",
                "dispute already open for the same revisions, scope, and evidence",
                dispute=existing,
                learn_coordination=False,
            )
    dispute = Dispute(
        dispute_id=canonical_digest(key),
        key=key,
        revisions=tuple(ordered_involved),
        claims=tuple(item.guidance.claim for item in ordered_involved),
        reason=comparison.reason,
        snapshot_id=snapshot_id,
        commit_id=commit_id,
    )
    return DisputeDecision(
        "registered",
        "registered reviewable dispute",
        dispute=dispute,
        learn_coordination=True,
    )
