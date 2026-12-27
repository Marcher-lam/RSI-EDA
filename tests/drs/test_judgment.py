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


def test_joint_gap_rechecked_for_both_verdicts(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.judgment import judge_pair
    from .test_intervention import joint_trial, no_via_error

    for i, (tol, via, status) in enumerate(((1, False, "INCONCLUSIVE"), (1, True, "INCONCLUSIVE"),
                                            (0, False, "SUPPORTED"), (0, True, "REFUTED"))):
        root = tmp_path / str(i)
        plan, opening, ledger = joint_trial(root, tolerance=tol, counterexample=via)
        runtime = Intervention(root, recorded if via else no_via_error, POINTS)
        proof = apply_pair(plan, opening, runtime, ledger)
        verdict = judge_pair(plan, opening, proof)
        assert verdict.spent == 4 and verdict.status == status
        assert verdict.g2 == ("ADVANCE", "REJECTED" if via else "ADVANCE")
        c, t = proof.ends
        fake = replace(proof, ends=(c, replace(t, gap=7)))
        assert judge_pair(plan, opening, fake).status == "INVALID"


def test_repeat_locations_keep_counts_in_pair_judgment(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.admission import Runtime, admit_pair
    from rsi_eda.drs.derive import Baseline, derive_arms
    from rsi_eda.drs.judgment import judge_pair
    from rsi_eda.drs.protocol import Ledger, Policy, register_pair
    from .test_admission import spacing
    from .test_derive import design, scene
    from .test_protocol import selected

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), design(), Policy(), ledger)
    s = scene()
    counted = replace(s, goals=(replace(s.goals[0], min_count=2, max_count=2),))
    pair = derive_arms(plan, Baseline("via-family", counted))
    opening = admit_pair(plan, pair, Runtime(tmp_path, lambda _: spacing() * 2), ledger)
    proof = apply_pair(plan, opening, Intervention(tmp_path, recorded, POINTS), ledger)
    verdict = judge_pair(plan, opening, proof)
    assert verdict.status == "REFUTED" and verdict.g2 == ("ADVANCE", "REJECTED")


def test_relabelled_admission_cannot_restore_comparability(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.admission import admit_pair
    from rsi_eda.drs.derive import Baseline, derive_arms
    from rsi_eda.drs.judgment import judge_pair
    from rsi_eda.drs.protocol import Ledger, Policy, register_pair
    from rsi_eda.wide.signature import Scene
    from .test_derive import design, scene
    from .test_protocol import selected

    def change(side: str, s: Scene) -> Scene:
        blocker = s.features[-1]
        moved = replace(blocker, points=tuple((x - 2, y) for x, y in blocker.points))
        return replace(s, features=(*s.features[:-1], moved)) if side == "T" else s

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), design(), Policy(), ledger)
    pair = derive_arms(plan, Baseline("via-family", scene()), change)
    runtime = Intervention(tmp_path, recorded, POINTS)
    opening = admit_pair(plan, pair, runtime, ledger)
    proof = apply_pair(plan, opening, runtime, ledger)
    c, t = opening.starts
    unverified = replace(c, decision=replace(c.decision, goals=()))
    for changed in (replace(opening, scenes=replace(pair, confounded=())),
                    replace(opening, starts=(unverified, t)), replace(opening, signatures=())):
        result = judge_pair(plan, changed, replace(proof, admission=changed.token))
        assert result.status == "INVALID" and result.spent == 4


def test_initial_rejection_has_no_spurious_binding_error(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import admit_pair
    from rsi_eda.drs.derive import Baseline, derive_arms
    from rsi_eda.drs.intervention import ArmEvidence
    from rsi_eda.drs.judgment import judge_pair
    from rsi_eda.drs.protocol import Ledger, Policy, register_pair
    from .test_derive import design, scene
    from .test_protocol import selected

    ledger = Ledger(4)
    plan = register_pair(selected(tmp_path), design(), Policy(), ledger)
    pair = derive_arms(plan, Baseline("via-family", scene()))
    opening = admit_pair(plan, pair, Intervention(tmp_path, lambda _: (), POINTS), ledger)
    proof = ArmEvidence(opening.token, (), ledger.spent, ("initial_admission",))
    result = judge_pair(plan, opening, proof)
    assert result.spent == 2 and result.status == "INVALID"
    assert "pair_binding" not in result.reasons
    assert all(any(r.startswith(side + ":") for r in result.reasons) for side in ("C", "T"))


def test_retry_history_cannot_disappear_or_be_replaced(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.admission import Event, admit_pair
    from rsi_eda.drs.derive import Baseline, derive_arms
    from rsi_eda.drs.judgment import judge_pair
    from rsi_eda.drs.protocol import Ledger, Policy, register_pair
    from rsi_eda.physical.full_drc import Marker
    from .test_derive import design, scene
    from .test_protocol import selected

    def retry(event: Event) -> tuple[Marker, ...] | None:
        if event.stage == "initial" and event.side == "C" and event.attempt == 0:
            return None
        return recorded(event)

    ledger = Ledger(5)
    plan = register_pair(selected(tmp_path, 5), design(), Policy(retries=1), ledger)
    pair = derive_arms(plan, Baseline("via-family", scene()))
    runtime = Intervention(tmp_path, retry, POINTS)
    opening = admit_pair(plan, pair, runtime, ledger)
    proof = apply_pair(plan, opening, runtime, ledger)
    result = judge_pair(plan, opening, proof)
    assert result.status == "REFUTED" and result.spent == 5
    for changed, spent in ((replace(opening, history=(), retries=0), 4),
                           (replace(opening, history=(opening.starts[1],)), 5)):
        wrong = replace(proof, admission=changed.token, spent=spent)
        rejected = judge_pair(plan, changed, wrong)
        assert rejected.status == "INVALID" and rejected.spent == 5
    opening.history[0].report.report.write_bytes(b"changed")
    assert judge_pair(plan, opening, proof).status == "INVALID"


def test_judgment_cannot_relabel_goals_or_action_number(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.derive import Baseline, derive_arms
    from rsi_eda.drs.judgment import judge_pair

    plan, opening, ledger = ready(tmp_path)
    proof = apply_pair(plan, opening, Intervention(tmp_path, recorded, POINTS), ledger)
    base = opening.scenes.baseline
    goal, = base.scene.goals
    counted = replace(base.scene, goals=(replace(goal, min_count=2, max_count=2),))
    mixed = derive_arms(plan, Baseline(base.family, counted),
                        lambda _, s: replace(s, goals=(goal,)))
    changed = replace(opening, scenes=mixed)
    altered = judge_pair(plan, changed, replace(proof, admission=changed.token))
    assert altered.status == "INVALID" and altered.spent == 4
    c, t = proof.ends
    false_number = replace(c, action=replace(c.action, number=True))
    assert judge_pair(plan, opening, replace(proof, ends=(false_number, t))).status == "INVALID"


def test_valid_reconstruction_and_retry_keep_seven_charges(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.admission import Event, admit_pair
    from rsi_eda.drs.derive import Baseline, derive_arms
    from rsi_eda.drs.judgment import judge_pair
    from rsi_eda.drs.protocol import Ledger, Policy, register_pair
    from rsi_eda.physical.full_drc import Marker
    from .test_derive import design, scene
    from .test_protocol import selected

    def recording(event: Event) -> tuple[Marker, ...] | None:
        if event.revision == 0 and event.side == "T":
            return ()
        if event.stage == "initial" and event.revision == 1 and event.side == "C" and not event.attempt:
            return None
        return recorded(event)

    ledger = Ledger(7)
    plan = register_pair(selected(tmp_path, 7), design(), Policy(rebuilds=1, retries=1), ledger)
    runtime = Intervention(tmp_path, recording, POINTS)
    s = scene()
    first = admit_pair(plan, derive_arms(plan, Baseline("via", s)), runtime, ledger)
    blocker = s.features[-1]
    moved = replace(blocker, points=tuple((x + 1, y) for x, y in blocker.points))
    rebuilt = replace(s, features=(*s.features[:-1], moved))
    pair = derive_arms(plan, Baseline("via", rebuilt))
    opening = admit_pair(plan, pair, runtime, ledger, previous=first)
    result = judge_pair(plan, opening, apply_pair(plan, opening, runtime, ledger))
    assert result.status == "REFUTED" and result.spent == ledger.spent == 7


def test_reconstruction_checks_prior_edges_against_prior_gds(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.core.geometry import Rect
    from rsi_eda.drs.admission import Event, admit_pair
    from rsi_eda.drs.derive import Baseline, derive_arms
    from rsi_eda.drs.judgment import judge_pair
    from rsi_eda.drs.protocol import Ledger, Policy, register_pair
    from rsi_eda.physical.full_drc import Marker
    from .test_admission import spacing
    from .test_derive import design, scene
    from .test_protocol import selected

    def recording(event: Event) -> tuple[Marker, ...]:
        if event.revision == 0:
            marker = replace(spacing()[0], bounds=Rect(11, 0, 15, 10))
            return (marker,) if event.side == "C" else ()
        return recorded(event)

    ledger = Ledger(6)
    plan = register_pair(selected(tmp_path, 6), design(), Policy(rebuilds=1), ledger)
    runtime = Intervention(tmp_path, recording, POINTS)
    s = scene()
    current = replace(s, goals=(replace(s.goals[0], window=Rect(10, 0, 15, 10)),))
    prior = replace(current, features=tuple(
        replace(f, points=tuple((x + 1, y) for x, y in f.points)) if f.role != "blocker" else f
        for f in s.features))
    first = admit_pair(plan, derive_arms(plan, Baseline("via", prior)), runtime, ledger)
    assert [x.decision.status for x in first.starts] == ["ADMITTED", "REJECTED"]
    pair = derive_arms(plan, Baseline("via", current))
    opening = admit_pair(plan, pair, runtime, ledger, previous=first)
    proof = apply_pair(plan, opening, runtime, ledger)
    result = judge_pair(plan, opening, proof)
    assert result.status == "REFUTED" and result.spent == 6
    changed = replace(opening, signatures=(("x", "y"), opening.signatures[-1]))
    assert judge_pair(plan, changed, replace(proof, admission=changed.token)).status == "INVALID"


def test_underreported_spend_on_invalid_evidence(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.judgment import judge_pair

    plan, opening, ledger = ready(tmp_path)
    proof = apply_pair(plan, opening, Intervention(tmp_path, recorded, POINTS), ledger)
    invalid = judge_pair(plan, opening, replace(proof, spent=0))
    assert invalid.status == "INVALID" and invalid.spent == 4
    partial = judge_pair(plan, opening, replace(proof, spent=0, ends=proof.ends[:1]))
    assert partial.status == "INVALID" and partial.spent == 3
