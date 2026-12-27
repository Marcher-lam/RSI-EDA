from pathlib import Path

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.drs.admission import Event, PairAdmission, Runtime, admit_pair
from rsi_eda.drs.derive import Baseline, derive_arms
from rsi_eda.drs.protocol import Ledger, PairPlan, Policy, register_pair
from rsi_eda.gates.pair_checks import Endpoint
from rsi_eda.physical.full_drc import Marker
from .test_admission import spacing
from .test_derive import design, scene
from .test_protocol import selected


POINTS = tuple(Endpoint(role, x, y) for role, x in (("left", 3), ("right", 28), ("blocker", 52))
               for y in (2, 7))


def recorded(e: Event) -> tuple[Marker, ...]:
    if e.stage == "initial":
        return spacing()
    if e.side == "T":
        return (Marker("VIA", 2, 0, "controlled", "enclosure", Rect(16, 4, 17, 6),
                       Interval(4, 6), (("via", "right"),), 1),)
    return ()


def ready(root: Path) -> tuple[PairPlan, PairAdmission, Ledger]:
    plan_ledger = Ledger(4)
    plan = register_pair(selected(root), design(), Policy(), plan_ledger)
    arms = derive_arms(plan, Baseline("via-family", scene()))
    return plan, admit_pair(plan, arms, Runtime(root, recorded), plan_ledger), plan_ledger


def test_drs_action_equivalence(tmp_path: Path) -> None:
    from rsi_eda.drs.intervention import Intervention, apply_pair

    plan, admission, ledger = ready(tmp_path)
    result = apply_pair(plan, admission, Intervention(tmp_path, recorded, POINTS), ledger)
    assert not result.mismatches and ledger.spent == 4
    c, t = result.ends
    assert c.object_id != t.object_id and c.action.role == t.action.role == "right"
    assert [c.verdict.decision, t.verdict.decision] == ["ADVANCE", "REJECTED"]
    assert t.verdict.reason == "new_location"
    for end in result.ends:
        assert not end.committed and end.verification.issued
        assert end.verification.hard_status == "PASSED" and len(end.verification.hard_items or ()) == 6
        assert end.report.gds.path.is_file() and end.report.report.is_file()
        assert end.gap == 7 and end.action.delta == 3


def test_drs_action_mismatch(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.intervention import Intervention, apply_pair, Draft

    plan, admission, ledger = ready(tmp_path)

    def change(side: str, draft: Draft) -> Draft:
        if side == "C":
            return draft
        a = replace(draft.action, delta=2, number=2, role="left")
        return replace(draft, action=a, interval=Interval(1, 10))

    result = apply_pair(plan, admission, Intervention(tmp_path, recorded, POINTS, change), ledger)
    assert set(result.mismatches) == {"T:delta", "T:number", "T:role", "T:interval"}
    assert not result.ends and ledger.spent == 2


def test_clean_start_keeps_own_g2(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.intervention import Intervention, apply_pair

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), replace(design(), expected=("violation", "clean")),
                         Policy(), ledger)
    pair = derive_arms(plan, Baseline("via-family", scene()))
    opening = admit_pair(plan, pair, Runtime(tmp_path, lambda e: () if e.side == "T" else spacing()), ledger)
    proof = apply_pair(plan, opening, Intervention(tmp_path, recorded, POINTS), ledger)
    assert ledger.spent == 4 and len(proof.ends) == 2
    assert proof.ends[1].verification.parent_facts == ()


def test_swapped_memory_markers_do_not_launch(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.intervention import Intervention, apply_pair

    plan, admission, ledger = ready(tmp_path)
    c, t = admission.starts
    altered = replace(t, report=replace(t.report, markers=(replace(spacing()[0], key="wrong"),)))
    result = apply_pair(plan, replace(admission, starts=(c, altered)),
                        Intervention(tmp_path, recorded, POINTS), ledger)
    assert result.mismatches == ("T:initial_binding",) and not result.ends and ledger.spent == 2


def joint_trial(root: Path, *, y: int = 0, tolerance: int = 1,
                counterexample: bool = False) -> tuple[PairPlan, PairAdmission, Ledger]:
    from dataclasses import replace

    ledger = Ledger(4)
    margins = (6, 2) if counterexample else (7, 4)
    d = replace(design(), minimum=5, tolerance=tolerance, margins=margins)
    plan = register_pair(selected(root), d, Policy(), ledger)
    s = scene()
    under = replace(s.features[1], role="under", source="under", protected=True, actions=(),
                    points=((15, y), (24, y), (24, y + 2), (15, y + 2)))
    s = replace(s, features=(*s.features, under), bounds=Rect(0, 0, 64, 12))
    pair = derive_arms(plan, Baseline("via-family", s))
    return plan, admit_pair(plan, pair, Runtime(root, recorded), ledger), ledger


def no_via_error(event: Event) -> tuple[Marker, ...]:
    return spacing() if event.stage == "initial" else ()


def test_end_gap_follows_joint_metal_in_registered_projection(tmp_path: Path) -> None:
    from rsi_eda.drs.intervention import Intervention, apply_pair

    for y, gap in ((0, 5), (10, 7)):
        root = tmp_path / str(y)
        plan, opening, ledger = joint_trial(root, y=y)
        evidence = apply_pair(plan, opening, Intervention(root, no_via_error, POINTS), ledger)
        assert evidence.spent == 4 and not evidence.mismatches
        assert tuple(end.gap for end in evidence.ends) == (gap, gap)
        assert all(end.action.delta == 3 and end.verdict.advance for end in evidence.ends)


def test_intervention_rechecks_both_starts_after_mapping(tmp_path: Path) -> None:
    from rsi_eda.drs.intervention import Draft, Intervention, apply_pair

    plan, opening, ledger = ready(tmp_path)
    calls: list[Event] = []

    def switch(side: str, draft: Draft) -> Draft:
        if side == "T":
            opening.starts[0].report.report.write_bytes(b"swapped")
        return draft

    def record(event: Event) -> tuple[Marker, ...]:
        calls.append(event)
        return recorded(event)

    proof = apply_pair(plan, opening, Intervention(tmp_path, record, POINTS, switch), ledger)
    assert proof.mismatches == ("C:initial_binding",)
    assert not calls and not proof.ends and ledger.spent == 2


def test_modified_rule_bundle_stops_both_interventions(tmp_path: Path) -> None:
    from rsi_eda.drs.intervention import Intervention, apply_pair

    plan, opening, ledger = ready(tmp_path)
    opening.starts[1].report.report.with_name("controlled.json").write_bytes(b"changed")
    proof = apply_pair(plan, opening, Intervention(tmp_path, recorded, POINTS), ledger)
    assert proof.mismatches == ("T:initial_binding",)
    assert not proof.ends and proof.spent == ledger.spent == 2


def test_repeated_target_rows_preserve_multiplicity(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.intervention import Intervention, apply_pair

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), design(), Policy(), ledger)
    s = scene()
    counted = replace(s, goals=(replace(s.goals[0], min_count=2, max_count=2),))
    pair = derive_arms(plan, Baseline("via-family", counted))
    opening = admit_pair(plan, pair, Runtime(tmp_path, lambda _: spacing() * 2), ledger)
    evidence = apply_pair(plan, opening, Intervention(tmp_path, recorded, POINTS), ledger)
    assert evidence.spent == 4 and len(evidence.ends) == 2
    assert [end.verdict.removed for end in evidence.ends] == [2, 2]
    assert all(len(end.verification.parent_facts or ()) == 2 for end in evidence.ends)


def test_one_sided_tool_and_unit_drift(tmp_path: Path) -> None:
    from dataclasses import replace
    from decimal import Decimal
    from rsi_eda.drs.intervention import Intervention, apply_pair
    from rsi_eda.physical.preflight import Preflight

    for i in range(3):
        root = tmp_path / str(i)
        plan, opening, ledger = ready(root)
        c, t = opening.starts
        profile = t.report.env.profile
        drift = (replace(profile, dbu_nm=Decimal("2")),
                 replace(profile, top_cell="OTHER"),
                 replace(profile, klayout_path="/other",
                         observed=replace(profile.observed, klayout_path="/other")))[i]
        report = replace(t.report, env=Preflight(drift))
        assert report.env.runnable
        altered = replace(opening, starts=(c, replace(t, report=report)))
        evidence = apply_pair(plan, altered, Intervention(root, recorded, POINTS), ledger)
        assert evidence.mismatches == ("T:initial_binding",)
        assert ledger.spent == 2 and not evidence.ends
