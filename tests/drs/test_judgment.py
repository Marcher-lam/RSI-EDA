from pathlib import Path

from rsi_eda.drs.intervention import Intervention, apply_pair
from .test_intervention import POINTS, ready, recorded


def test_drs_via_counterexample(tmp_path: Path) -> None:
    from rsi_eda.drs.judgment import judge_pair

    plan, admission, ledger = ready(tmp_path)
    evidence = apply_pair(plan, admission, Intervention(tmp_path, recorded, POINTS), ledger)
    result = judge_pair(plan, admission, evidence)
    assert result.status == "REFUTED" and result.spent == 4
    assert result.g2 == ("ADVANCE", "REJECTED")
    assert result.reasons == ("T:new_via",) and result.controlled
    assert len(result.reports) == len(set(result.reports)) == 4


def test_drs_inconclusive(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.admission import admit_pair
    from rsi_eda.drs.derive import Baseline, derive_arms
    from rsi_eda.drs.judgment import judge_pair
    from rsi_eda.drs.protocol import Ledger, Policy, register_pair
    from rsi_eda.wide.signature import Scene
    from .test_derive import design, scene
    from .test_protocol import selected

    def change(side: str, s: Scene) -> Scene:
        f = s.features[-1]
        alt = replace(f, points=tuple((x - 2, y) for x, y in f.points))
        return replace(s, features=(*s.features[:-1], alt)) if side == "T" else s

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), design(), Policy(), ledger)
    pair = derive_arms(plan, Baseline("via-family", scene()), change)
    runtime = Intervention(tmp_path, recorded, POINTS)
    opening = admit_pair(plan, pair, runtime, ledger)
    proof = apply_pair(plan, opening, runtime, ledger)
    result = judge_pair(plan, opening, proof)
    assert result.status == "INCONCLUSIVE" and "T:blocker" in result.reasons
    c, t = proof.ends
    for bad in (replace(proof, mismatches=("T:interval",)), replace(proof, ends=(c, c)),
                replace(proof, ends=(t, c)), replace(proof, admission="foreign"),
                replace(proof, ends=(c, replace(t, action=replace(t.action, delta=4)))),
                replace(proof, ends=(c, replace(t, verdict=c.verdict)))):
        result = judge_pair(plan, opening, bad)
        assert result.status == "INVALID" and result.spent == 4 and result.reasons
    c.report.report.unlink()
    assert judge_pair(plan, opening, proof).status == "INVALID"


def test_drs_support_and_unresolved_threshold(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.admission import admit_pair
    from rsi_eda.drs.derive import Baseline, derive_arms
    from rsi_eda.drs.judgment import judge_pair
    from rsi_eda.drs.protocol import Ledger, Policy, register_pair
    from .test_derive import design, scene
    from .test_protocol import selected

    pick = selected(tmp_path)
    for tolerance, expected in ((0, "SUPPORTED"), (5, "INCONCLUSIVE")):
        ledger = Ledger(4)
        plan = register_pair(pick, replace(design(), tolerance=tolerance, margins=(8, 5)), Policy(), ledger)
        pair = derive_arms(plan, Baseline("via-family", scene()))
        runtime = Intervention(tmp_path, lambda e: recorded(e) if e.stage == "initial" else (), POINTS)
        opening = admit_pair(plan, pair, runtime, ledger)
        result = judge_pair(plan, opening, apply_pair(plan, opening, runtime, ledger))
        assert result.status == expected


def test_drs_hard_items_and_deck(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.judgment import judge_pair

    plan, opening, ledger = ready(tmp_path)
    proof = apply_pair(plan, opening, Intervention(tmp_path, recorded, POINTS), ledger)
    c, t = proof.ends
    items = t.verification.hard_items
    assert items
    altered = replace(t.verification, hard_items=(("objects", "REJECTED", ("missing",)), *items[1:]))
    bad = replace(proof, ends=(c, replace(t, verification=altered)))
    assert judge_pair(plan, opening, bad).status == "INVALID"
    c.report.report.with_name("controlled.json").unlink()
    assert judge_pair(plan, opening, proof).status == "INVALID"


def test_foreign_via_is_not_a_counterexample(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.admission import Event
    from rsi_eda.drs.judgment import judge_pair
    from rsi_eda.physical.full_drc import Marker

    def foreign(e: Event) -> tuple[Marker, ...]:
        return tuple(replace(m, layer=8, role_pairs=(("via", "blocker"),)) for m in recorded(e))

    plan, opening, ledger = ready(tmp_path)
    proof = apply_pair(plan, opening, Intervention(tmp_path, foreign, POINTS), ledger)
    result = judge_pair(plan, opening, proof)
    assert result.status == "INCONCLUSIVE" and result.spent == 4


def test_invalid_g2_is_invalid_execution(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.admission import Event
    from rsi_eda.drs.judgment import judge_pair
    from rsi_eda.physical.full_drc import Marker

    def broken(e: Event) -> tuple[Marker, ...]:
        return tuple(replace(m, multiplicity=0) for m in recorded(e))

    plan, opening, ledger = ready(tmp_path)
    proof = apply_pair(plan, opening, Intervention(tmp_path, broken, POINTS), ledger)
    result = judge_pair(plan, opening, proof)
    assert result.g2 == ("ADVANCE", "INVALID")
    assert result.status == "INVALID" and "T:g2" in result.reasons and result.spent == 4


def test_empty_recording_cannot_prove_lost_enclosure_safe(tmp_path: Path) -> None:
    from rsi_eda.drs.judgment import judge_pair

    plan, opening, ledger = ready(tmp_path)
    proof = apply_pair(plan, opening, Intervention(tmp_path, lambda _: (), POINTS), ledger)
    result = judge_pair(plan, opening, proof)
    assert result.status == "INVALID" and "T:inconsistent_enclosure" in result.reasons
    assert result.spent == 4
