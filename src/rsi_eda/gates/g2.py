"""G2 judgment after bound hard conditions: strict target vs block progress."""

import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from rsi_eda.gates.locations import Delta, Location, RuleCounts, diff
from rsi_eda.runtime.binding import MarkerFact, Verification

Strategy = Literal["target_strict", "block_progress", "repair_progress"]
Decision = Literal["ADVANCE", "REJECTED", "UNVERIFIED", "INVALID"]
LocationStatus = tuple[Location, int]


@dataclass(frozen=True)
class Policy:
    """Task-frozen acceptance strategy with predeclared target locations.

    ``targets`` are the original task's pregrouped targets. ``assigned`` is
    the group assigned to this step; ``None`` assigns every original target.
    Targets may never be narrowed after seeing results.
    """

    strategy: Strategy
    targets: tuple[Location, ...] = ()
    assigned: tuple[Location, ...] | None = None

    def __post_init__(self) -> None:
        if self.strategy not in ("target_strict", "block_progress", "repair_progress"):
            raise ValueError("unknown acceptance strategy")
        if not isinstance(self.targets, tuple) or any(
            not isinstance(item, Location) for item in self.targets
        ):
            raise ValueError("targets must be normalized locations")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("duplicate targets")
        if self.assigned is not None:
            if not isinstance(self.assigned, tuple) or any(
                not isinstance(item, Location) for item in self.assigned
            ):
                raise ValueError("assigned targets must be normalized locations")
            if len(set(self.assigned)) != len(self.assigned):
                raise ValueError("duplicate assigned targets")
            if any(item not in self.targets for item in self.assigned):
                raise ValueError("assigned targets must come from original targets")


@dataclass(frozen=True)
class Verdict:
    """Reported progress, original-task completion and whole-image residue."""

    decision: Decision
    reason: str
    strategy: Strategy
    task_complete: bool
    delta: Delta | None = None
    removed: int = 0
    added: int = 0
    retained: int = 0
    residual: tuple[LocationStatus, ...] = ()
    target_status: tuple[LocationStatus, ...] = ()
    assigned_status: tuple[LocationStatus, ...] = ()

    @property
    def advance(self) -> bool:
        return self.decision == "ADVANCE"

    @property
    def by_rule(self) -> dict[str, RuleCounts]:
        return {} if self.delta is None else self.delta.by_rule


def _counts(facts: tuple[MarkerFact, ...]) -> Counter[Location] | None:
    counts: Counter[Location] = Counter()
    for fact in facts:
        if (
            not isinstance(fact, MarkerFact)
            or type(fact.multiplicity) is not int
            or fact.multiplicity < 1
        ):
            return None
        try:
            location = Location(fact.rule, fact.key)
        except ValueError:
            return None
        counts[location] += fact.multiplicity
    return counts


def judge(verification: Verification, policy: Policy) -> Verdict:
    """Judge one bound candidate. Never moves the parent pointer itself."""

    failure = _guard(verification, policy)
    if failure is not None:
        return failure
    if verification.candidate_facts is None or verification.parent_facts is None:
        return Verdict("UNVERIFIED", "missing marker facts", policy.strategy, False)
    parent = _counts(verification.parent_facts)
    candidate = _counts(verification.candidate_facts)
    if parent is None or candidate is None:
        return Verdict("INVALID", "invalid marker facts", policy.strategy, False)
    return _compare(parent, candidate, policy)


def _guard(verification: Verification, policy: Policy) -> Verdict | None:
    def stop(decision: Decision, reason: str) -> Verdict:
        return Verdict(
            decision=decision,
            reason=reason,
            strategy=policy.strategy,
            task_complete=False,
        )

    if verification.status == "UNVERIFIED":
        return stop("UNVERIFIED", verification.reason or "verification unverified")
    if verification.status == "INVALID":
        return stop("INVALID", verification.reason or "verification invalid")
    if verification.hard_status is None:
        return stop("UNVERIFIED", "missing hard checks")
    if verification.hard_status == "UNVERIFIED":
        return stop("UNVERIFIED", verification.reason or "hard checks UNVERIFIED")
    if verification.hard_status == "REJECTED":
        names = [
            name
            for name, state, _ in (verification.hard_items or ())
            if state == "REJECTED"
        ]
        reason = "hard_checks: " + ",".join(names) if names else "hard_checks"
        return stop("REJECTED", reason)
    if verification.hard_status != "PASSED":
        return stop("UNVERIFIED", "unknown hard status")
    return None


def compare_chain(first: Verification, second: Verification, policy: Policy) -> Verdict:
    """Audit two successive M11 results. Never issue a new verification.

    The caller supplies the two original bindings. A comparison is a policy
    diagnostic, not authority to submit a candidate or change a frozen parent.
    """
    def stop(decision: Decision, reason: str) -> Verdict:
        return Verdict(decision, reason, policy.strategy, False)

    for proof in (first, second):
        failure = _guard(proof, policy)
        if failure is not None:
            return failure
        if not proof.issued:
            return stop("INVALID", "unknown verification status")
        digests = (proof.parent_gds_sha256, proof.candidate_digest,
                   proof.parent_report_sha256, proof.report_sha256,
                   proof.parent_deck_sha256, proof.deck_sha256)
        ids = (proof.parent_verification_id, proof.verification_id)
        if (not proof.catalog or not all(isinstance(key, str) and key.strip() for key in ids)
                or not all(isinstance(d, str) and re.fullmatch("[0-9a-f]{64}", d) for d in digests)):
            return stop("UNVERIFIED", "incomplete chain identity")
        if proof.parent_deck_sha256 != proof.deck_sha256:
            return stop("INVALID", "different rule deck")
    if (first.parent_facts is None or first.candidate_facts is None
            or second.parent_facts is None or second.candidate_facts is None):
        return stop("UNVERIFIED", "missing marker facts")
    parent, candidate = _counts(first.parent_facts), _counts(second.candidate_facts)
    after_a, before_b = _counts(first.candidate_facts), _counts(second.parent_facts)
    if parent is None or candidate is None or after_a is None or before_b is None:
        return stop("INVALID", "invalid marker facts")
    if (len({first.parent_verification_id, first.verification_id, second.verification_id}) != 3
            or first.verification_id != second.parent_verification_id
            or first.candidate_digest != second.parent_gds_sha256
            or first.report_sha256 != second.parent_report_sha256
            or first.deck_sha256 != second.parent_deck_sha256
            or first.catalog != second.catalog or after_a != before_b):
        return stop("INVALID", "disconnected verification chain")
    return _compare(parent, candidate, policy)


def _compare(parent: Counter[Location], candidate: Counter[Location], policy: Policy) -> Verdict:
    delta = diff(parent, candidate)
    removed = sum(delta.removed.values())
    added = sum(delta.added.values())
    retained = sum(delta.retained.values())
    residual = tuple(
        sorted(candidate.items(), key=lambda item: (item[0].rule, item[0].key))
    )
    targets = policy.targets
    assigned = targets if policy.assigned is None else policy.assigned
    target_status = tuple((location, candidate.get(location, 0)) for location in targets)
    assigned_status = tuple(
        (location, candidate.get(location, 0)) for location in assigned
    )

    def verdict(
        decision: Decision,
        reason: str,
        *,
        complete: bool = False,
    ) -> Verdict:
        return Verdict(
            decision=decision,
            reason=reason,
            strategy=policy.strategy,
            task_complete=complete,
            delta=delta,
            removed=removed,
            added=added,
            retained=retained,
            residual=residual,
            target_status=target_status,
            assigned_status=assigned_status,
        )

    if policy.strategy == "repair_progress":
        if removed == 0:
            return verdict("REJECTED", "no_removed")
        complete = sum(candidate.values()) == 0
        return verdict("ADVANCE", "removed_progress", complete=complete)

    if added > 0:
        return verdict("REJECTED", "new_location")

    if policy.strategy == "target_strict":
        if not assigned:
            return verdict("REJECTED", "no_assigned_targets")
        for location in assigned:
            if parent.get(location, 0) == 0:
                return verdict(
                    "REJECTED",
                    f"target_not_in_parent: {location.rule} {location.key}",
                )
            if candidate.get(location, 0) > 0:
                return verdict("REJECTED", "target_retained")
        complete = all(candidate.get(location, 0) == 0 for location in targets)
        return verdict("ADVANCE", "target_removed", complete=complete)

    candidate_total = sum(candidate.values())
    parent_total = sum(parent.values())
    if candidate_total >= parent_total:
        return verdict("REJECTED", "count_not_decreased")
    return verdict("ADVANCE", "count_decreased", complete=candidate_total == 0)
