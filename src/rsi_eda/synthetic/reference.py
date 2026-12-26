"""Hidden same-permission reference solution qualification for G1."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from rsi_eda.core.geometry import Rect
from rsi_eda.gates.g1 import Admission, Scenario
from rsi_eda.gates.g2 import Policy, Verdict, judge
from rsi_eda.gates.locations import Location
from rsi_eda.runtime.binding import ActionRecord, Verification
from rsi_eda.synthetic.pair import Grant, Target

Status = Literal["ADMITTED", "REJECTED", "UNVERIFIED", "INVALID"]
_DIGEST = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class Action:
    """Reference action evidence produced independently from the same initial state."""

    role: str
    action: str
    dx: int
    verification: Verification
    fee: int


@dataclass(frozen=True)
class ActorView:
    """Only the admitted problem statement, permissions and authorization facts."""

    targets: tuple[Target, ...]
    grant: Grant | None
    max_dx: int | None
    fixed_roles: tuple[str, ...]
    bounds: Rect | None
    solvability: str
    groups: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class Qualification:
    """G1 completion after the hidden reference check, with its own cost."""

    status: Status
    reason: str
    solvable: bool
    reference_cost: int
    actor_view: ActorView
    verdict: Verdict | None = None


def _actor_view(case: Scenario) -> ActorView:
    return ActorView(
        targets=case.targets,
        grant=case.grant,
        max_dx=case.max_dx,
        fixed_roles=case.fixed_roles,
        bounds=case.bounds,
        solvability=case.solvability,
        groups=case.groups,
    )


def _target_counts(case: Scenario, admission: Admission) -> Counter[Location] | None:
    targets = {t.target_id: t for t in case.targets}
    if (not targets or len(targets) != len(case.targets)
            or len(admission.goals) != len(targets)
            or {g.target_id for g in admission.goals} != targets.keys()):
        return None
    counts: Counter[Location] = Counter()
    for goal in admission.goals:
        target = targets[goal.target_id]
        if (goal.reason or goal.expect != target.expect or type(goal.count) is not int
                or goal.count != len(goal.marker_keys)
                or not target.min_count <= goal.count <= target.max_count
                or goal.expect not in ("clean", "violation")
                or (goal.expect == "clean") != (goal.count == 0)):
            return None
        if not all(isinstance(k, str) and k.strip() for k in goal.marker_keys):
            return None
        owned = Counter(Location(target.rule, k) for k in goal.marker_keys)
        if counts.keys() & owned.keys():
            return None
        counts.update(owned)
    return counts


def _initial_counts(
    case: Scenario, admission: Admission, targets: Counter[Location]
) -> Counter[Location] | None:
    declarations = dict.fromkeys(item for t in case.targets for item in t.allowed_incidental)
    if len(declarations) != len(admission.incidental):
        return None
    counts = targets.copy()
    for declared, observed in zip(declarations, admission.incidental, strict=True):
        if (observed.rule != declared.rule or observed.region != declared.region
                or observed.must_clear is not declared.must_clear
                or type(observed.count) is not int or observed.count != len(observed.keys)
                or not declared.min_count <= observed.count <= declared.max_count
                or not all(isinstance(k, str) and k.strip() for k in observed.keys)):
            return None
        extra = Counter(Location(observed.rule, k) for k in observed.keys)
        if counts.keys() & extra.keys():
            return None
        counts.update(extra)
    return counts


def _same_parent(verification: Verification, counts: Counter[Location]) -> bool:
    if verification.parent_facts is None:
        return False
    observed: Counter[Location] = Counter()
    for fact in verification.parent_facts:
        if type(fact.multiplicity) is not int or fact.multiplicity <= 0:
            return False
        observed[Location(fact.rule, fact.key)] += fact.multiplicity
    return observed == counts


def _reference_gap(
    case: Scenario, admission: Admission, reference: Action, initial: Counter[Location]
) -> str | None:
    """Independently verified initial runs may have distinct IDs but must agree in content."""
    verification = reference.verification
    if (
        not isinstance(verification.parent_report_sha256, str)
        or not isinstance(verification.parent_gds_sha256, str)
    ):
        return "missing initial evidence digest"
    if (
        verification.parent_report_sha256 != admission.report_sha256
        or verification.parent_gds_sha256 != admission.gds_sha256
    ):
        return "reference initial state mismatch"
    if verification.status == "VERIFIED":
        required = {t.rule for t in case.targets} | {extra.rule for extra in admission.incidental}
        if not verification.catalog or not required.issubset(verification.catalog):
            return "incomplete reference catalog"
        if (not isinstance(verification.parent_digest, str)
                or not _DIGEST.fullmatch(verification.parent_digest)
                or not isinstance(verification.revision, str) or not verification.revision.strip()):
            return "missing reference action binding"
        if (not all(isinstance(d, str) and _DIGEST.fullmatch(d)
                    for d in (verification.candidate_digest, verification.report_sha256,
                              verification.deck_sha256))
                or verification.deck_sha256 != verification.parent_deck_sha256
                or not all(isinstance(v, str) and v.strip() for v in (
                    verification.verification_id, verification.parent_verification_id))
                or verification.verification_id in (
                    admission.verification_id, verification.parent_verification_id)):
            return "incomplete reference candidate evidence"
        inputs = json.dumps(
            {"role": reference.role, "action": reference.action, "dx": reference.dx},
            sort_keys=True,
        )
        expected = ActionRecord(verification.parent_digest, verification.revision, inputs)
        if verification.action_sha256 != expected.sha256:
            return "reference action digest mismatch"
        if not _same_parent(verification, initial):
            return "reference parent markers differ"
    return None


def qualify(
    case: Scenario, admission: Admission, reference: Action | None
) -> Qualification:
    """Admit a task only after its hidden reference passes an independent G2."""
    view = _actor_view(case)

    def refuse(
        status: Status,
        reason: str,
        *,
        cost: int = 0,
        verdict: Verdict | None = None,
    ) -> Qualification:
        return Qualification(
            status=status,
            reason=reason,
            solvable=False,
            reference_cost=cost,
            actor_view=view,
            verdict=verdict,
        )

    if admission.status != "ADMITTED":
        status: Status = (
            "UNVERIFIED" if admission.status == "UNVERIFIED" else "REJECTED"
        )
        return refuse(status, admission.reason or "admission refused")
    if reference is not None and (type(reference.fee) is not int or reference.fee <= 0):
        return refuse("UNVERIFIED", "missing separate reference fee")
    cost = reference.fee if reference is not None else 0
    if case.solvability not in ("open", "solvable"):
        return refuse("REJECTED", "unknown solvability", cost=cost)
    grant = case.grant
    if grant is None or not grant.placements:
        return refuse("UNVERIFIED", "missing permission grant", cost=cost)
    roles = {role for target in case.targets for role in target.object_roles}
    if (not grant.owner.strip() or grant.definition != "rect" or grant.action != "translate_x"
            or not set(grant.placements) <= roles or not set(grant.placements).difference(case.fixed_roles)
            or any((t.layer, t.datatype) != (grant.layer, grant.datatype) for t in case.targets)):
        return refuse("REJECTED", "reference action unauthorized by grant", cost=cost)
    if type(case.max_dx) is not int or case.max_dx <= 0:
        return refuse("UNVERIFIED", "missing displacement limit", cost=cost)
    if (not isinstance(admission.verification_id, str) or not admission.verification_id.strip()
            or not isinstance(admission.report_sha256, str) or not _DIGEST.fullmatch(admission.report_sha256)
            or not isinstance(admission.gds_sha256, str) or not _DIGEST.fullmatch(admission.gds_sha256)):
        return refuse("UNVERIFIED", "missing initial evidence digest", cost=cost)
    counts = _target_counts(case, admission)
    if counts is None:
        return refuse("UNVERIFIED", "missing reference targets", cost=cost)
    initial = _initial_counts(case, admission, counts)
    if initial is None:
        return refuse("UNVERIFIED", "reference incidental obligations mismatch", cost=cost)
    if reference is None:
        if case.solvability == "open":
            return Qualification("ADMITTED", "open: no reference", False, 0, view)
        return refuse("UNVERIFIED", "missing reference verification")
    authorized = (
        isinstance(reference.role, str)
        and reference.role in grant.placements
        and reference.action == grant.action
        and reference.role not in case.fixed_roles
        and type(reference.dx) is int
        and reference.dx != 0
        and abs(reference.dx) <= case.max_dx
    )
    if not authorized:
        return refuse("REJECTED", "reference action unauthorized", cost=cost)
    verification = reference.verification
    gap = _reference_gap(case, admission, reference, initial)
    if gap:
        return refuse("UNVERIFIED", gap, cost=cost)
    for extra in admission.incidental:
        if extra.must_clear:
            counts.update(Location(extra.rule, key) for key in extra.keys)
    locations = tuple(counts)
    if not locations:
        return refuse("UNVERIFIED", "missing reference targets", cost=cost)
    policy = Policy("target_strict", targets=locations)
    verdict = judge(verification, policy)
    if verdict.decision != "ADVANCE" or not verdict.task_complete:
        if verdict.decision == "UNVERIFIED":
            return refuse("UNVERIFIED", verdict.reason, cost=cost, verdict=verdict)
        if verdict.decision == "INVALID":
            return refuse("INVALID", verdict.reason, cost=cost, verdict=verdict)
        return refuse(
            "REJECTED",
            f"reference_failed: {verdict.reason}",
            cost=cost,
            verdict=verdict,
        )
    return Qualification(
        status="ADMITTED",
        reason="reference_verified",
        solvable=case.solvability == "solvable",
        reference_cost=cost,
        actor_view=view,
        verdict=verdict,
    )
