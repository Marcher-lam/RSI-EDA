"""M14 contract: hidden same-permission reference qualification."""

import dataclasses
import json
from collections import Counter
from dataclasses import replace
from typing import Any, Literal

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g1 import Admission, GoalResult, IncidentalObligation, Scenario
from rsi_eda.gates.locations import Location
from rsi_eda.runtime.binding import ActionRecord, CheckStatus, MarkerFact, Verification
from rsi_eda.synthetic.pair import Grant, Incidental, Target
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
    measured = ActionRecord("a" * 64, "rev-1",
                            '{"action": "translate_x", "dx": 5, "role": "right_route"}')
    return Verification(
        status=status,
        reason=reason,
        parent_digest=measured.parent_digest,
        action_sha256=measured.sha256,
        verification_id="2" * 32,
        parent_verification_id="3" * 32,
        report_sha256="f" * 64,
        deck_sha256="0" * 64,
        parent_deck_sha256="0" * 64,
        catalog=("TEST.S.1", "TEST.S.2"),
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
    assert mismatch.status == "UNVERIFIED" and "initial state mismatch" in mismatch.reason
    other_gds = replace(
        good, verification=_verification((), parent_gds_sha256="e" * 64)
    )
    assert qualify(SCENARIO, ADMISSION, other_gds).status == "UNVERIFIED"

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



def test_reference_must_be_the_verified_move() -> None:
    actual = Action("right_route", "translate_x", 5, _verification(()), 3)
    assert qualify(SCENARIO, ADMISSION, actual).solvable
    claimed = replace(actual, dx=1)
    result = qualify(replace(SCENARIO, max_dx=1), ADMISSION, claimed)
    assert result.status == "UNVERIFIED" and "action" in result.reason
    assert result.reference_cost == 3 and not result.solvable and result.verdict is None


def test_reference_requires_its_own_complete_candidate_binding() -> None:
    verified = _verification(())
    for unbound in (
        replace(verified, action_sha256=None),
        replace(verified, report_sha256=None),
        replace(verified, report_sha256="not a digest"),
        replace(verified, candidate_digest=""),
        replace(verified, verification_id=None),
        replace(verified, parent_verification_id=None),
        replace(verified, verification_id=verified.parent_verification_id),
        replace(verified, verification_id=ADMISSION.verification_id),
        replace(verified, deck_sha256="4" * 64),
        replace(verified, deck_sha256=None, parent_deck_sha256=None),
    ):
        action = Action("right_route", "translate_x", 5, unbound, 3)
        result = qualify(SCENARIO, ADMISSION, action)
        assert result.status == "UNVERIFIED" and not result.solvable, unbound
        assert result.reference_cost == 3 and result.verdict is None


def test_open_only_waives_the_reference() -> None:
    opened = replace(SCENARIO, solvability="open")
    for incomplete in (
        replace(opened, grant=None),
        replace(opened, max_dx=None),
        replace(opened, max_dx=True),
        replace(opened, grant=replace(GRANT, placements=())),
    ):
        result = qualify(incomplete, ADMISSION, None)
        assert result.status == "UNVERIFIED" and not result.solvable
    for missing in (
        replace(ADMISSION, gds_sha256=None),
        replace(ADMISSION, report_sha256=""),
        replace(ADMISSION, verification_id=" "),
        replace(ADMISSION, goals=()),
    ):
        result = qualify(opened, missing, None)
        assert result.status == "UNVERIFIED" and not result.solvable
    assert qualify(replace(opened, solvability="other"), ADMISSION, None).status == "REJECTED"


def test_reference_cannot_drop_a_goal_or_change_its_count() -> None:
    b = replace(TARGET, target_id="b", window=Rect(10, 7, 14, 11), interval=Interval(7, 11))
    key_b = "((10, 7, 11), (14, 7, 11))"
    fact_b = MarkerFact(b.rule, key_b, 1)
    goal_b = GoalResult(b.target_id, b.expect, (key_b,), 1)
    case = replace(SCENARIO, targets=(TARGET, b))
    admitted = replace(ADMISSION, goals=(*ADMISSION.goals, goal_b))
    verification = replace(_verification((fact_b,)), parent_facts=(MarkerFact(TARGET.rule, KEY, 1), fact_b))
    action = Action("right_route", "translate_x", 5, verification, 3)
    assert qualify(case, admitted, action).status == "REJECTED"
    for statement, initial in (
        (SCENARIO, admitted),
        (case, ADMISSION),
        (case, replace(admitted, goals=ADMISSION.goals * 2)),
        (case, replace(admitted, goals=(*ADMISSION.goals, replace(goal_b, count=2)))),
        (case, replace(admitted, goals=(*ADMISSION.goals, replace(goal_b, expect="clean")))),
        (SCENARIO, ADMISSION),
    ):
        result = qualify(statement, initial, action)
        assert result.status == "UNVERIFIED" and not result.solvable


def test_must_clear_is_checked_in_the_same_g2_as_the_reference() -> None:
    region = Rect(20, 7, 26, 11)
    old = MarkerFact("TEST.S.2", "extra", 2)
    proof = replace(_verification((old,)), parent_facts=(MarkerFact(TARGET.rule, KEY, 1), old))
    action = Action("right_route", "translate_x", 5, proof, 3)
    extra = Incidental(rule=old.rule, region=region, min_count=1, max_count=2, must_clear=False)
    obligation = IncidentalObligation(old.rule, region, 2, (old.key, old.key), False)

    def statement(item: Incidental) -> Scenario:
        return replace(SCENARIO, targets=(replace(TARGET, allowed_incidental=(item,)),))

    retain = replace(ADMISSION, incidental=(obligation,))
    assert qualify(statement(extra), retain, action).solvable
    strict = statement(replace(extra, must_clear=True))
    clear = replace(ADMISSION, incidental=(replace(obligation, must_clear=True),))
    failed = qualify(strict, clear, action)
    assert failed.status == "REJECTED" and failed.verdict is not None
    assert failed.verdict.reason == "target_retained"
    assert qualify(strict, retain, action).status == "UNVERIFIED"
    assert qualify(strict, ADMISSION, action).status == "UNVERIFIED"
    removed = replace(action, verification=replace(proof, candidate_facts=()))
    assert qualify(strict, clear, removed).solvable


def test_permission_must_cover_the_registered_layer_and_placement() -> None:
    action = Action("right_route", "translate_x", 5, _verification(()), 3)
    for grant in (
        replace(GRANT, layer=72),
        replace(GRANT, datatype=4),
        replace(GRANT, action="translate_y"),
        replace(GRANT, definition="other"),
        replace(GRANT, placements=("unrelated",)),
    ):
        case = replace(SCENARIO, grant=grant)
        assert qualify(case, ADMISSION, action).status == "REJECTED"
        assert qualify(replace(case, solvability="open"), ADMISSION, None).status == "REJECTED"


def test_open_with_a_reference_keeps_the_open_classification() -> None:
    action = Action("right_route", "translate_x", 5, _verification(()), 3)
    result = qualify(replace(SCENARIO, solvability="open"), ADMISSION, action)
    assert result.status == "ADMITTED" and not result.solvable
    assert result.reference_cost == action.fee


def test_hard_failures_and_missing_checks_never_prove_a_solution() -> None:
    for status, expected in (("REJECTED", "REJECTED"), ("UNVERIFIED", "UNVERIFIED")):
        proof = replace(_verification(()), hard_status="REJECTED" if status == "REJECTED" else "UNVERIFIED")
        result = qualify(SCENARIO, ADMISSION, Action("right_route", "translate_x", 5, proof, 3))
        assert result.status == expected and not result.solvable
        assert result.verdict is not None and result.verdict.decision == expected
        assert result.reference_cost == 3


def test_reference_cannot_claim_the_wrong_catalog() -> None:
    proof = replace(_verification(()), catalog=("OTHER",))
    result = qualify(SCENARIO, ADMISSION, Action("right_route", "translate_x", 5, proof, 3))
    assert result.status == "UNVERIFIED" and "catalog" in result.reason
