"""Hidden same-permission reference solution qualification for G1."""

import re
from dataclasses import dataclass
from typing import Literal

from rsi_eda.core.geometry import Rect
from rsi_eda.gates.g1 import Admission, Scenario
from rsi_eda.gates.g2 import Policy, Verdict, judge
from rsi_eda.gates.locations import Location
from rsi_eda.runtime.binding import Verification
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


def _target_locations(case: Scenario, admission: Admission) -> tuple[Location, ...]:
    rules = {target.target_id: target.rule for target in case.targets}
    locations: list[Location] = []
    for goal in admission.goals:
        if goal.expect != "violation":
            continue
        rule = rules.get(goal.target_id)
        if rule is None:
            continue
        for key in goal.marker_keys:
            location = Location(rule, key)
            if location not in locations:
                locations.append(location)
    return tuple(locations)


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
    if reference is None:
        if case.solvability == "open":
            return Qualification(
                status="ADMITTED",
                reason="open: no reference",
                solvable=False,
                reference_cost=0,
                actor_view=view,
            )
        return refuse("UNVERIFIED", "missing reference verification")
    if type(reference.fee) is not int or reference.fee <= 0:
        return refuse("UNVERIFIED", "missing separate reference fee")
    cost = reference.fee
    if case.grant is None:
        return refuse("UNVERIFIED", "missing permission grant", cost=cost)
    if type(case.max_dx) is not int or case.max_dx <= 0:
        return refuse("UNVERIFIED", "missing displacement limit", cost=cost)
    grant = case.grant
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
    if (
        not isinstance(admission.report_sha256, str)
        or not _DIGEST.fullmatch(admission.report_sha256)
        or not isinstance(admission.gds_sha256, str)
        or not _DIGEST.fullmatch(admission.gds_sha256)
        or not isinstance(verification.parent_report_sha256, str)
        or not isinstance(verification.parent_gds_sha256, str)
    ):
        return refuse("UNVERIFIED", "missing initial evidence digest", cost=cost)
    if (
        verification.parent_report_sha256 != admission.report_sha256
        or verification.parent_gds_sha256 != admission.gds_sha256
    ):
        return refuse("REJECTED", "reference initial state mismatch", cost=cost)
    locations = _target_locations(case, admission)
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
        solvable=True,
        reference_cost=cost,
        actor_view=view,
        verdict=verdict,
    )
