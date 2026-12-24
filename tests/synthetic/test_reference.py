"""M14 contract: hidden same-permission reference qualification."""

import dataclasses
import json
from collections import Counter
from dataclasses import replace
from typing import Any, Literal

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g1 import Admission, GoalResult, Scenario
from rsi_eda.gates.locations import Location
from rsi_eda.runtime.binding import CheckStatus, MarkerFact, Verification
from rsi_eda.synthetic.pair import Grant, Target
from rsi_eda.synthetic.reference import Action, ActorView, qualify

KEY = "((10, 2, 6), (14, 2, 6))"
TARGET = Target(
    target_id="t-a",
    rule="TEST.S.1",
    layer=71,
    datatype=3,
    window=Rect(10, 2, 14, 6),
    interval=Interval(2, 6),
    min_count=1,
    max_count=1,
    tolerance_dbu=0,
    allowed_incidental=(),
    object_roles=("left_route", "right_route"),
    expect="violation",
)
GRANT = Grant(
    owner="PAIR",
    definition="rect",
    layer=71,
    datatype=3,
    action="translate_x",
    placements=("right_route",),
)
SCENARIO = Scenario(
    targets=(TARGET,),
    grant=GRANT,
    max_dx=8,
    fixed_roles=("left_route",),
    bounds=Rect(0, 0, 40, 20),
    solvability="solvable",
)
ADMISSION = Admission(
    status="ADMITTED",
    reason="",
    verification_id="1" * 32,
    report_sha256="b" * 64,
    gds_sha256="c" * 64,
    goals=(GoalResult("t-a", "violation", (KEY,), 1),),
)


def _verification(
    candidate_facts: tuple[MarkerFact, ...],
    *,
    status: Literal["VERIFIED", "UNVERIFIED", "INVALID"] = "VERIFIED",
    reason: str = "",
    parent_report_sha256: str | None = "b" * 64,
    parent_gds_sha256: str | None = "c" * 64,
    hard_status: CheckStatus | None = "PASSED",
) -> Verification:
    return Verification(
        status=status,
        reason=reason,
        parent_digest="p" * 64,
        revision="rev-1",
        candidate_digest="d" * 64,
        parent_report_sha256=parent_report_sha256,
        parent_gds_sha256=parent_gds_sha256,
        parent_facts=(MarkerFact("TEST.S.1", KEY, 1),),
        candidate_facts=candidate_facts,
        hard_status=hard_status,
    )


def _keys(value: object) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            found.add(str(key))
            found.update(_keys(item))
    elif isinstance(value, list | tuple):
        for item in value:
            found.update(_keys(item))
    return found


def test_private_solution() -> None:
    action = Action(
        role="right_route",
        action="translate_x",
        dx=5,
        verification=_verification(()),
        fee=3,
    )

    result = qualify(SCENARIO, ADMISSION, action)

    assert result.status == "ADMITTED" and result.reason == "reference_verified"
    assert result.solvable and result.reference_cost == 3
    assert result.verdict is not None and result.verdict.decision == "ADVANCE"
    assert result.verdict.reason == "target_removed" and result.verdict.task_complete
    assert result.verdict.delta is not None
    assert result.verdict.delta.removed == Counter({Location("TEST.S.1", KEY): 1})

    view = result.actor_view
    assert isinstance(view, ActorView)
    payload: dict[str, Any] = dataclasses.asdict(view)
    assert set(payload) == {
        "targets", "grant", "max_dx", "fixed_roles", "bounds", "solvability",
        "groups",
    }
    assert payload["max_dx"] == 8 and payload["solvability"] == "solvable"
    text = json.dumps(payload, sort_keys=True, default=str)
    for forbidden in (
        "baseline", "perturb", "reference", "answer", "report", ".gds",
        "verification_id",
    ):
        assert forbidden not in text
    keys = _keys(payload)
    assert not ({"dx", "move", "path", "initial", "verification"} & keys)

    zero_fee = qualify(SCENARIO, ADMISSION, replace(action, fee=0))
    assert zero_fee.status == "UNVERIFIED" and not zero_fee.solvable
    assert zero_fee.reference_cost == 0


def test_bad_reference() -> None:
    good = Action(
        role="right_route",
        action="translate_x",
        dx=5,
        verification=_verification(()),
        fee=3,
    )
    for bad in (
        replace(good, role="left_route"),
        replace(good, action="move_y"),
        replace(good, dx=9),
        replace(good, dx=0),
        replace(good, dx=True),
    ):
        refused = qualify(SCENARIO, ADMISSION, bad)
        assert refused.status == "REJECTED"
        assert "unauthorized" in refused.reason
        assert not refused.solvable and refused.verdict is None

    retained = replace(
        good,
        verification=_verification((MarkerFact("TEST.S.1", KEY, 1),)),
    )
    failed = qualify(SCENARIO, ADMISSION, retained)
    assert failed.status == "REJECTED"
    assert "reference_failed" in failed.reason and "target_retained" in failed.reason
    assert not failed.solvable and failed.verdict is not None
    assert failed.verdict.decision == "REJECTED"
    assert failed.reference_cost == 3

    missing = replace(
        good,
        verification=_verification(
            (),
            status="UNVERIFIED",
            reason="candidate report unverified: missing regular report",
            hard_status=None,
        ),
    )
    unavailable = qualify(SCENARIO, ADMISSION, missing)
    assert unavailable.status == "UNVERIFIED"
    assert "missing regular report" in unavailable.reason
    assert not unavailable.solvable

    other_initial = replace(
        good, verification=_verification((), parent_report_sha256="e" * 64)
    )
    mismatch = qualify(SCENARIO, ADMISSION, other_initial)
    assert mismatch.status == "REJECTED" and "initial state mismatch" in mismatch.reason
    other_gds = replace(
        good, verification=_verification((), parent_gds_sha256="e" * 64)
    )
    assert qualify(SCENARIO, ADMISSION, other_gds).status == "REJECTED"

    fixed_grant = Grant(
        owner="PAIR", definition="rect", layer=71, datatype=3,
        action="translate_x", placements=("left_route", "right_route"),
    )
    fixed_case = replace(SCENARIO, grant=fixed_grant, fixed_roles=("left_route",))
    fixed_refusal = qualify(fixed_case, ADMISSION, replace(good, role="left_route"))
    assert fixed_refusal.status == "REJECTED"
    assert "unauthorized" in fixed_refusal.reason

    blank_admission = replace(ADMISSION, report_sha256=None, gds_sha256=None)
    blank_verification = replace(
        good,
        verification=_verification(
            (), parent_report_sha256=None, parent_gds_sha256=None
        ),
    )
    missing_digest = qualify(SCENARIO, blank_admission, blank_verification)
    assert missing_digest.status == "UNVERIFIED"
    assert "initial evidence digest" in missing_digest.reason
    no_targets = qualify(SCENARIO, replace(ADMISSION, goals=()), good)
    assert no_targets.status == "UNVERIFIED"
    assert "missing reference targets" in no_targets.reason

    no_grant = qualify(replace(SCENARIO, grant=None), ADMISSION, good)
    assert no_grant.status == "UNVERIFIED" and "permission grant" in no_grant.reason
    no_limit = qualify(replace(SCENARIO, max_dx=None), ADMISSION, good)
    assert no_limit.status == "UNVERIFIED" and "displacement limit" in no_limit.reason

    rejected_admission = replace(ADMISSION, status="REJECTED", reason="incidental")
    assert qualify(SCENARIO, rejected_admission, good).status == "REJECTED"
    unverified_admission = replace(
        ADMISSION, status="UNVERIFIED", reason="missing complete report"
    )
    assert qualify(SCENARIO, unverified_admission, good).status == "UNVERIFIED"

    open_case = replace(SCENARIO, solvability="open")
    opened = qualify(open_case, ADMISSION, None)
    assert opened.status == "ADMITTED" and opened.reason == "open: no reference"
    assert not opened.solvable and opened.verdict is None
    assert opened.reference_cost == 0 and opened.actor_view.solvability == "open"
    absent = qualify(SCENARIO, ADMISSION, None)
    assert absent.status == "UNVERIFIED" and "reference" in absent.reason
    assert not absent.solvable

    invalid = replace(
        good,
        verification=_verification(
            (), status="INVALID", reason="candidate report changed"
        ),
    )
    assert qualify(SCENARIO, ADMISSION, invalid).status == "INVALID"

