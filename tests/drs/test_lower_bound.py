"""P07: independent measurement lower-bound challenge (controlled fixtures)."""
from hashlib import sha256

import pytest

from rsi_eda.drs.lower_bound import BoundClaim, BoundQuota, BoundSide
from rsi_eda.drs.selection import Claim
from rsi_eda.memory.eligibility import LearningPermit, SealedSource


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def source() -> tuple[SealedSource, tuple[LearningPermit, ...]]:
    seal = SealedSource("dev", "repair", "development", True)
    permit = LearningPermit("dev", ("selection",), async_transfer=True)
    return seal, (permit,)


def claim(**changes: object) -> BoundClaim:
    seal, _ = source()
    data: dict[str, object] = dict(
        claim=Claim("bound-via", "anomaly", seal, "measured lower bound", "exp-000001", 1,
                    ("observation",)),
        factor="cover_margin_dbu",
        control_factor=2,
        endpoint_factor=1,
        bound=16,
        violation="VIA.EN.2@edge",
        endpoint_geometry=digest("endpoint-geometry"),
        fixed_factors=digest("fixed-factors"),
        unit="DBU",
    )
    data.update(changes)
    return BoundClaim(**data)  # type: ignore[arg-type]


def sides(**changes: object) -> tuple[BoundSide, BoundSide]:
    control = BoundSide(
        geometry=digest("control-geometry"), report=digest("control-report"),
        measurement=16, factor_value=2, fixed_factors=digest("fixed-factors"),
        passed=True, violations=(), verified=True, cost=1,
    )
    endpoint = BoundSide(
        geometry=digest("endpoint-geometry"), report=digest("endpoint-report"),
        measurement=12, factor_value=1, fixed_factors=digest("fixed-factors"),
        passed=True, violations=(), verified=True, cost=1,
    )
    if "control" in changes:
        control = changes["control"]  # type: ignore[assignment]
    if "endpoint" in changes:
        endpoint = changes["endpoint"]  # type: ignore[assignment]
    return control, endpoint


def quota(drc: int = 2, **changes: object) -> BoundQuota:
    _, permits = source()
    values: dict[str, object] = dict(drc=drc, permits=permits, owner="bound_challenge")
    values.update(changes)
    return BoundQuota(**values)  # type: ignore[arg-type]


def test_drs_bound_refutation() -> None:
    from rsi_eda.drs.lower_bound import challenge_bound

    control, endpoint = sides()
    verdict = challenge_bound(claim(), control, endpoint, quota())
    assert verdict.status == "REFUTED"
    assert verdict.measurement == 12 and verdict.bound == 16
    assert verdict.reports == (control.report, endpoint.report)
    assert verdict.spent == (1, 1) and verdict.total_spent == 2
    assert verdict.valid_pairs_added == 0 and verdict.pair_counted is False
    assert any("necessity" in reason for reason in verdict.reasons)
    assert verdict.controlled


def test_drs_bound_limit() -> None:
    from dataclasses import replace

    from rsi_eda.drs.lower_bound import challenge_bound

    control, endpoint = sides()
    recurred = replace(endpoint, violations=("VIA.EN.2@edge",), passed=False)
    observed = challenge_bound(claim(), control, recurred, quota())
    assert observed.status == "CONSISTENT"
    assert observed.reports == (control.report, recurred.report)
    assert observed.spent == (1, 1) and observed.total_spent == 2
    assert observed.valid_pairs_added == 0 and observed.pair_counted is False
    assert any("observation" in reason for reason in observed.reasons)

    # 终点偏离登记几何：无效，且不增加有效配对数。
    moved = replace(endpoint, geometry=digest("other-geometry"),
                    violations=("VIA.EN.2@edge",), passed=False)
    bad = challenge_bound(claim(), control, moved, quota())
    assert bad.status == "INVALID"
    assert any("geometry" in reason for reason in bad.reasons)
    assert bad.reports == (control.report, moved.report)
    assert bad.spent == (1, 1) and bad.valid_pairs_added == 0
    assert bad.pair_counted is False


def test_drs_bound_requires_qualified_source_and_separate_quota() -> None:
    from dataclasses import replace

    from rsi_eda.drs.lower_bound import BoundClaim, challenge_bound

    control, endpoint = sides()
    seal = SealedSource("dev", "evaluation", "development", True)
    denied = challenge_bound(
        claim(claim=replace(claim().claim, source=seal)), control, endpoint, quota())
    assert denied.status == "INVALID"
    assert any("source" in reason for reason in denied.reasons)
    assert denied.valid_pairs_added == 0

    short = challenge_bound(claim(), control, endpoint, quota(drc=1))
    assert short.status == "STALLED"
    assert short.spent == (0, 0) and short.reports == ()
    assert short.valid_pairs_added == 0

    with pytest.raises(ValueError, match="quota"):
        challenge_bound(claim(), control, endpoint, quota(owner="paired_drs"))
    assert isinstance(claim(), BoundClaim)


def test_drs_bound_invalid_control_or_factor() -> None:
    from dataclasses import replace

    from rsi_eda.drs.lower_bound import challenge_bound

    control, endpoint = sides()
    below = replace(control, measurement=15)
    assert challenge_bound(claim(), below, endpoint, quota()).status == "INVALID"
    failed = replace(control, passed=False)
    assert challenge_bound(claim(), failed, endpoint, quota()).status == "INVALID"
    changed = replace(endpoint, fixed_factors=digest("other-fixed"))
    verdict = challenge_bound(claim(), control, changed, quota())
    assert verdict.status == "INVALID"
    assert any("fixed" in reason for reason in verdict.reasons)
    not_below = replace(endpoint, measurement=16)
    assert challenge_bound(claim(), control, not_below, quota()).status == "INVALID"
    unverified = replace(endpoint, verified=False)
    assert challenge_bound(claim(), control, unverified, quota()).status == "INVALID"
