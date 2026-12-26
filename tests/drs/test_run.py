"""Offline P99 counterparts only. No formal Wide prefix or live DRC."""
import json
from hashlib import sha256
from pathlib import Path

from rsi_eda.drs.run import Trial, run_drs
from rsi_eda.drs.selection import Branch, Budget
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.wide.prefix import restore_prefix
from .test_intervention import POINTS, recorded
from .test_settlement import world
from .test_validation import BASE, cases


def test_drs_real_revision(tmp_path: Path) -> None:
    """Exercise the complete interface with presealed synthetic test approvals."""
    old, experiment, _, policy, revision = world(tmp_path)
    pick = experiment.plan.selection
    p = restore_prefix(tmp_path / "offline" / "controlled-prefix.json", pick.prefix_digest)
    assert pick.claim
    branch = Branch(p.digest, (pick.claim,), policy.permits)
    trial = Trial(pick.claim, experiment.plan.design, BASE, POINTS, recorded,
                  cases(), experiment.refs, revision)
    source = ObjectStore(Path(p.state["memory"]))
    before = read_pointer(source)
    result = run_drs(p, branch, Budget(4), trial, tmp_path / "run", policy)
    assert result.controlled and result.planned == result.valid == result.refuted == 1
    assert result.supported == result.inconclusive == result.invalid == result.confounded == 0
    assert result.spent == 4 and result.remaining == 0
    assert result.check and result.check.passed
    assert [row.new.status for row in result.check.rows] == ["hit", "miss"]
    assert result.receipt and result.receipt.status == "PUBLISHED"
    assert result.receipt.base_commit == old.commit_id
    assert read_pointer(source) == before
    index = json.loads(result.index.read_bytes())
    assert index["controlled"] and not index["formal"]
    assert index["prefix"] == p.digest and len(index["reports"]) == 4
    assert index["g2"] == ["ADVANCE", "REJECTED"]
    for name, digest in index["artifacts"].items():
        assert sha256(Path(name).read_bytes()).hexdigest() == digest


def test_drs_run_denominator(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Event
    from rsi_eda.physical.full_drc import Marker
    from .test_derive import design
    from .test_settlement import seeded

    prefix, branch, policy, _ = seeded(tmp_path)
    calls = []

    def incomplete(e: Event) -> tuple[Marker, ...] | None:
        calls.append((e.side, e.stage))
        return None if e.side == "T" and e.stage == "final" else recorded(e)

    trial = Trial(branch.candidates[0], design(), BASE, POINTS, incomplete, cases())
    result = run_drs(prefix, branch, Budget(9), trial, tmp_path / "missing", policy)
    assert result.planned == result.invalid == 1 and result.valid == 0
    assert result.spent == 4 and result.remaining == 5
    assert result.stalled and "eligible claim" in result.stalled
    assert "T:final_report" in result.reasons and not result.receipt
    assert calls == [("C", "initial"), ("T", "initial"), ("C", "final"), ("T", "final")]
    row = json.loads(result.index.read_bytes())
    assert row["counts"]["planned"] == row["counts"]["invalid"] == 1
    assert row["stalled"] and row["remaining"] == 5
    low = run_drs(prefix, branch, Budget(3), trial, tmp_path / "short", policy)
    assert low.stalled == ("drc:1",) and low.planned == low.spent == 0 and low.remaining == 3
    assert len(calls) == 4


def test_validation_failure_preserves_publication(tmp_path: Path) -> None:
    from dataclasses import replace

    _, exp, _, policy, revision = world(tmp_path)
    pick = exp.plan.selection
    prefix = restore_prefix(tmp_path / "offline" / "controlled-prefix.json", pick.prefix_digest)
    assert pick.claim
    hold, excluded = cases()
    foreign = replace(hold.material.scene, rule_bundle="wrong")
    hold = replace(hold, material=replace(hold.material, scene=foreign))
    trial = Trial(pick.claim, exp.plan.design, BASE, POINTS, recorded,
                  (hold, excluded), exp.refs, revision)
    result = run_drs(prefix, Branch(prefix.digest, (pick.claim,), policy.permits), Budget(4),
                     trial, tmp_path / "failed", policy)
    assert result.pending and result.receipt and result.receipt.status == "PUBLISHED"
    row = json.loads(result.index.read_bytes())
    assert row["counts"]["planned"] == 1 and row["spent"] == 4
    assert row["receipt"]["event_id"] == result.receipt.event_id


def test_rejected_construction_stays_in_plan(tmp_path: Path) -> None:
    from dataclasses import replace
    from .test_derive import design
    from .test_settlement import seeded

    prefix, branch, policy, _ = seeded(tmp_path)
    denied = replace(BASE, scene=replace(BASE.scene, max_delta=2))
    trial = Trial(branch.candidates[0], design(), denied, POINTS, recorded, cases())
    result = run_drs(prefix, branch, Budget(6), trial, tmp_path / "denied", policy)
    assert result.planned == result.invalid == 1 and result.spent == 0 and result.remaining == 6
    assert result.stalled and result.reasons and result.index.is_file()


def test_opening_revision_scope_and_permit_before_charging(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.core.geometry import Interval
    from .test_derive import design
    from .test_settlement import seeded

    prefix, branch, policy, _ = seeded(tmp_path)
    claim, = branch.candidates
    wide = replace(design(), scope=Interval(2, 9), margins=(9, 2))
    attempts = ((replace(claim, revision=2), design(), policy),
                (replace(claim, proposition="unrelated"), design(), policy),
                (claim, wide, policy), (claim, design(), replace(policy, permits=())))
    for i, (wrong, proposed, rules) in enumerate(attempts):
        trial = Trial(wrong, proposed, BASE, POINTS, recorded, cases())
        output = tmp_path / f"stale-{i}"
        result = run_drs(prefix, replace(branch, candidates=(wrong,)), Budget(4), trial, output, rules)
        assert result.planned == result.invalid == 1 and result.valid == result.spent == 0
        assert result.remaining == 4 and not (output / "pair").exists()
        assert result.stalled and "opening" in result.reasons[0]
