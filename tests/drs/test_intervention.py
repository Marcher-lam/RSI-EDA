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
