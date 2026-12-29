"""P07: independent measurement lower-bound challenge.

Start from a control layout that reaches a registered lower bound and passes
a formal check, change exactly one registered factor to bring the measured
value below that bound, submit the control and the endpoint separately, and
verify that the endpoint equals the pre-registered geometry.

Only P01's source qualification (``admit_learning``) is reused. This is an
independent auxiliary protocol: its quota is separate from the paired-DRS
reservation, its report stays separate, and it never adds a valid pair or
claims a process minimum from one successful task. Real KLayout verification
of both sides is provided by the caller's reports; ordinary tests use
controlled records only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from rsi_eda.drs.selection import Claim
from rsi_eda.memory.eligibility import LearningPermit, admit_learning

_DIGEST = re.compile(r"[0-9a-f]{64}")
BoundStatus = Literal["REFUTED", "CONSISTENT", "INVALID", "STALLED"]


@dataclass(frozen=True)
class BoundClaim:
    """A registered proposition together with its one-factor bound challenge."""

    claim: Claim
    factor: str
    control_factor: int
    endpoint_factor: int
    bound: int
    violation: str
    endpoint_geometry: str
    fixed_factors: str
    unit: str = "DBU"


@dataclass(frozen=True)
class BoundQuota:
    """Separate quota for the two bound-challenge submissions (control + endpoint)."""

    drc: int
    permits: tuple[LearningPermit, ...]
    owner: str = "bound_challenge"


@dataclass(frozen=True)
class BoundSide:
    """One submitted side of the challenge: verified report, geometry and measurement."""

    geometry: str
    report: str
    measurement: int
    factor_value: int
    fixed_factors: str
    passed: bool = True
    violations: tuple[str, ...] = ()
    verified: bool = True
    cost: int = 1


@dataclass(frozen=True)
class BoundVerdict:
    """Challenge verdict; it never increases the valid pair count."""

    status: BoundStatus
    reasons: tuple[str, ...]
    spent: tuple[int, int]
    reports: tuple[str, ...]
    measurement: int | None
    bound: int | None
    valid_pairs_added: Literal[0] = 0
    pair_counted: Literal[False] = False
    controlled: Literal[True] = True

    @property
    def total_spent(self) -> int:
        return sum(self.spent)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _digest(value: object) -> bool:
    return isinstance(value, str) and bool(_DIGEST.fullmatch(value))


def _integer(value: object) -> bool:
    return type(value) is int


def _spent(control: BoundSide, endpoint: BoundSide) -> tuple[int, int]:
    left = control.cost if _integer(control.cost) and control.cost >= 0 else 0
    right = endpoint.cost if _integer(endpoint.cost) and endpoint.cost >= 0 else 0
    return (left, right)


def _reports(control: BoundSide, endpoint: BoundSide) -> tuple[str, ...]:
    values = (control.report, endpoint.report)
    return values if all(_digest(item) for item in values) else ()


def _problem(claim: BoundClaim, control: BoundSide, endpoint: BoundSide) -> str:
    if (not _text(claim.factor) or not _text(claim.unit) or not _text(claim.violation)
            or not _integer(claim.bound) or not _integer(claim.control_factor)
            or not _integer(claim.endpoint_factor) or not _digest(claim.endpoint_geometry)
            or not _digest(claim.fixed_factors)
            or claim.control_factor == claim.endpoint_factor):
        return "invalid registered bound claim"
    for side in (control, endpoint):
        if (not _digest(side.geometry) or not _digest(side.report)
                or not _digest(side.fixed_factors) or not _integer(side.measurement)
                or not _integer(side.factor_value) or not _integer(side.cost)
                or side.cost < 1 or type(side.verified) is not bool
                or type(side.passed) is not bool
                or any(not _text(item) for item in side.violations)):
            return "invalid bound side record"
    if control.report == endpoint.report:
        return "both sides must keep separate reports"
    if control.fixed_factors != claim.fixed_factors or endpoint.fixed_factors != claim.fixed_factors:
        return "fixed factors or the registered factor differ"
    if (control.factor_value != claim.control_factor
            or endpoint.factor_value != claim.endpoint_factor):
        return "factor value differs from the registered factor"
    if not control.verified or not endpoint.verified:
        return "unverified formal report"
    if not control.passed or control.violations:
        return "control check failed"
    if control.measurement < claim.bound:
        return "control does not reach the registered lower bound"
    if endpoint.measurement >= claim.bound:
        return "endpoint is not below the lower bound"
    if endpoint.geometry != claim.endpoint_geometry:
        return "endpoint geometry differs from the registered geometry"
    return ""


def challenge_bound(claim: BoundClaim, control: BoundSide, endpoint: BoundSide,
                    quota: BoundQuota) -> BoundVerdict:
    """Judge one independently registered lower-bound challenge.

    The outcome is ``REFUTED`` only for the necessity of this bound when the
    endpoint measures below it and still satisfies the specified requirement;
    ``CONSISTENT`` when the specified violation reappears (one observation);
    ``INVALID`` when a record, factor, geometry or check fails; ``STALLED``
    when the separate quota cannot pay for both submissions. No outcome adds
    a valid DRS pair.
    """
    if (not isinstance(quota, BoundQuota) or quota.owner != "bound_challenge"
            or not _integer(quota.drc) or quota.drc < 0):
        raise ValueError("wrong bound challenge quota")
    spent = _spent(control, endpoint)
    reports = _reports(control, endpoint)
    problem = _problem(claim, control, endpoint)
    if problem:
        return BoundVerdict("INVALID", (problem,), spent, reports,
                            endpoint.measurement if _integer(endpoint.measurement) else None,
                            claim.bound if _integer(claim.bound) else None)
    decision = admit_learning(claim.claim.source, "selection", quota.permits)
    if not decision.admitted:
        return BoundVerdict("INVALID", (f"source: {decision.reason}",), spent, reports,
                            endpoint.measurement, claim.bound)
    if quota.drc < 2 or quota.drc < spent[0] + spent[1]:
        return BoundVerdict("STALLED", ("insufficient bound challenge quota",), (0, 0), (),
                            None, claim.bound)
    if claim.violation in endpoint.violations:
        return BoundVerdict(
            "CONSISTENT",
            ("specified violation reappeared; this observation is consistent with the claim",),
            spent, reports, endpoint.measurement, claim.bound,
        )
    if endpoint.passed and not endpoint.violations:
        return BoundVerdict(
            "REFUTED",
            ("measurement below the bound; specified requirement still satisfied; "
             "only the necessity of this bound is refuted",),
            spent, reports, endpoint.measurement, claim.bound,
        )
    return BoundVerdict(
        "INVALID",
        ("endpoint neither satisfies the requirement nor reports the specified violation",),
        spent, reports, endpoint.measurement, claim.bound,
    )
