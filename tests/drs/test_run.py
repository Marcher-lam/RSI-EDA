"""Offline P99 counterparts only. No formal Wide prefix or live DRC."""
import json
from hashlib import sha256
from pathlib import Path

import pytest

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


def test_late_validation_facts_are_frozen(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.admission import Event
    from rsi_eda.physical.full_drc import Marker
    from .test_settlement import world

    old, experiment, _, policy, revision = world(tmp_path)
    pick = experiment.plan.selection
    p = restore_prefix(tmp_path / "offline" / "controlled-prefix.json", pick.prefix_digest)
    assert pick.claim
    hold, excluded = cases()
    late: dict[str, int] = {}
    excluded = replace(excluded, facts=replace(excluded.facts, values=late))

    def recording_late(event: Event) -> tuple[Marker, ...] | None:
        if event.side == "T" and event.stage == "final":
            late["margin"] = 3
        return recorded(event)

    trial = Trial(pick.claim, experiment.plan.design, BASE, POINTS, recording_late,
                  (hold, excluded), experiment.refs, revision)
    result = run_drs(p, Branch(p.digest, (pick.claim,), policy.permits), Budget(4),
                     trial, tmp_path / "late", policy)
    assert result.receipt and result.receipt.status == "PUBLISHED"
    assert result.check and not result.check.passed
    assert dict(result.check.rows[1].case.facts.values) == {}
    registration = json.loads((result.index.parent / "registration.json").read_bytes())
    validation = json.loads(result.index.read_bytes())["validation"]
    assert late == {"margin": 3} and result.pending == "independent validation failed"
    assert registration[3][1]["facts"]["values"] == validation["rows"][1]["case"]["facts"]["values"] == {}
    assert not validation["passed"]


def test_developed_family_is_not_independent_in_the_driver(tmp_path: Path) -> None:
    from dataclasses import replace

    _, exp, _, policy, revision = world(tmp_path)
    pick = exp.plan.selection
    assert pick.claim
    prefix = pick.restore()
    hold, excluded = cases()
    source = replace(hold.material.source, family_id="mechanism")
    hold = replace(hold, material=replace(hold.material, source=source))
    trial = Trial(pick.claim, exp.plan.design, BASE, POINTS, recorded, (hold, excluded), exp.refs, revision)
    result = run_drs(prefix, Branch(prefix.digest, (pick.claim,), policy.permits), Budget(4),
                     trial, tmp_path / "seen", policy)
    assert result.receipt and result.receipt.status == "PUBLISHED"
    assert result.pending and result.check and not result.check.passed
    assert result.check.rows[0].reason == "not independent"
    assert not json.loads(result.index.read_bytes())["validation"]["passed"]


@pytest.mark.parametrize("error", (RuntimeError, KeyError, ValueError))
def test_fault_keeps_ledger_and_index(tmp_path: Path, error: type[Exception]) -> None:
    from rsi_eda.drs.admission import Event
    from rsi_eda.physical.full_drc import Marker
    from .test_derive import design
    from .test_settlement import seeded

    prefix, branch, policy, _ = seeded(tmp_path)

    calls: list[Event] = []

    def failing(event: Event) -> tuple[Marker, ...] | None:
        calls.append(event)
        if event.side == "T" and event.stage == "final":
            raise error("offline fixture missing")
        return recorded(event)

    trial = Trial(branch.candidates[0], design(), BASE, POINTS, failing, cases())
    result = run_drs(prefix, branch, Budget(9), trial, tmp_path / "fault", policy)
    assert result.planned == result.invalid == 1 and result.spent == 4
    assert result.remaining == 5 and result.index.is_file()
    assert result.reasons and not result.receipt
    row = json.loads(result.index.read_bytes())
    assert row["spent"] == len(calls) == 4 and row["stalled"] and row["remaining"] == 5
    assert row["counts"]["invalid"] == row["counts"]["planned"] == 1
    reports = list(result.index.parent.glob("pair/*/controlled-report.json"))
    assert len(reports) == 4 and all(str(path.resolve()) in row["artifacts"] for path in reports)
    failed, = (json.loads(path.read_bytes()) for path in reports if "failure" in json.loads(path.read_bytes()))
    assert failed["markers"] is None and error.__name__ in failed["failure"]
    assert "offline fixture missing" in failed["failure"]
    assert f'T:final:{failed["failure"]}' in row["reasons"]
    assert row["events"][-1] == failed["event"] and len(row["events"]) == 4


def test_continuation_has_to_pass_the_same_opening(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.admission import Event
    from rsi_eda.memory.eligibility import LearningPermit
    from rsi_eda.physical.full_drc import Marker
    from .test_derive import design
    from .test_settlement import seeded

    prefix, branch, policy, _ = seeded(tmp_path)
    original, = branch.candidates
    allowed = replace(original, name="another")
    stale = replace(original, name="stale", revision=2)
    denied = replace(original, name="denied", source=replace(original.source, seal_id="unapproved"))
    permits = branch.permits + (LearningPermit("unapproved", ("selection",), True),)

    def partial(event: Event) -> tuple[Marker, ...] | None:
        return None if event.side == "T" and event.stage == "final" else recorded(event)

    trial = Trial(original, design(), BASE, POINTS, partial, cases())
    for extra, problem in ((stale, "revision"), (denied, "permission"), (allowed, "")):
        route = replace(branch, candidates=(original, extra), permits=permits)
        result = run_drs(prefix, route, Budget(9), trial, tmp_path / extra.name, policy)
        assert result.spent == 4 and result.remaining == 5 and result.invalid == 1
        if problem:
            assert any(problem in reason for reason in result.stalled)
            assert "eligible claim" in result.stalled
        else:
            assert not result.stalled
        rest = replace(route, candidates=(extra,), history=("wide", "paired_drs"))
        resumed = run_drs(prefix, rest, Budget(5), replace(trial, claim=extra),
                          tmp_path / ("resume-" + extra.name), policy)
        assert resumed.spent == (0 if problem else 4)
        assert resumed.planned == (0 if problem else 1)
        if problem:
            assert resumed.stalled == result.stalled


def test_lost_prefix_during_fault_preserves_started_charges(tmp_path: Path) -> None:
    from rsi_eda.drs.admission import Event
    from rsi_eda.physical.full_drc import Marker
    from .test_derive import design
    from .test_settlement import seeded

    prefix, branch, policy, _ = seeded(tmp_path)

    def interruption(event: Event) -> tuple[Marker, ...] | None:
        if event.stage == "final" and event.side == "T":
            prefix.ref.write_bytes(b"{}")
            raise RuntimeError("final failure")
        return recorded(event)

    trial = Trial(branch.candidates[0], design(), BASE, POINTS, interruption, cases())
    result = run_drs(prefix, branch, Budget(9), trial, tmp_path / "unavailable", policy)
    row = json.loads(result.index.read_bytes())
    assert result.invalid == 1 and row["spent"] == 4 and row["remaining"] == 5
    assert "T:final:RuntimeError: final failure" in result.reasons
    assert "continuation blocked" in row["stalled"][0]
    assert row["pending"] and not result.receipt


def test_first_pick_and_continuation_respect_registered_opening(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.drs.selection import select_claim
    from rsi_eda.memory.eligibility import LearningPermit
    from .test_derive import design
    from .test_settlement import seeded

    prefix, branch, policy, _ = seeded(tmp_path)
    good, = branch.candidates
    stale = replace(good, name="stale", revision=2)
    denied = replace(good, name="denied", source=replace(good.source, seal_id="unapproved"))
    trial = Trial(good, design(), BASE, POINTS, recorded, cases())
    for bad in (stale, denied):
        route = replace(branch, candidates=(bad, good),
                        permits=branch.permits + (LearningPermit("unapproved", ("selection",), True),))
        selected = select_claim(prefix, route, Budget(4), policy=policy, design=trial.design)
        assert selected.claim == good and selected.rejected[0][0] == bad.name
        result = run_drs(prefix, route, Budget(4), trial, tmp_path / bad.name, policy)
        assert result.planned == result.valid == 1 and result.spent == 4
        row = json.loads(result.index.read_bytes())
        assert row["selection"]["rejected"] == [list(selected.rejected[0])]
        mismatched = tmp_path / ("mismatched-" + bad.name)
        with pytest.raises(ValueError, match="unregistered selection"):
            run_drs(prefix, route, Budget(4), replace(trial, claim=bad), mismatched, policy)
        assert not mismatched.exists()


@pytest.mark.parametrize("fault", ("overwrite", "missing", "replacement", "symlink", "unreadable"))
def test_registration_drift_before_release_stays_in_denominator(tmp_path: Path, fault: str) -> None:
    from rsi_eda.drs.admission import Event
    from rsi_eda.physical.full_drc import Marker

    _, exp, _, policy, revision = world(tmp_path)
    pick = exp.plan.selection
    assert pick.claim
    output = tmp_path / fault
    registration = output / "registration.json"
    original = tmp_path / "backup.json"
    expected: list[str] = []

    def swap(event: Event) -> tuple[Marker, ...] | None:
        if event.side == "T" and event.stage == "final":
            raw = registration.read_bytes()
            expected.append(sha256(raw).hexdigest())
            if fault == "unreadable":
                registration.chmod(0)
            elif fault == "overwrite":
                registration.write_bytes(b"[]")
            else:
                registration.rename(original)
                if fault == "replacement":
                    registration.write_bytes(raw)
                if fault == "symlink":
                    registration.symlink_to(original)
        return recorded(event)

    trial = Trial(pick.claim, exp.plan.design, BASE, POINTS, swap, cases(), exp.refs, revision)
    try:
        result = run_drs(pick.restore(), Branch(pick.prefix_digest, (pick.claim,), policy.permits),
                         Budget(4), trial, output, policy)
    finally:
        if fault == "unreadable":
            registration.chmod(0o600)
    assert result.planned == result.invalid == 1 and result.valid == 0
    assert result.spent == 4 and result.remaining == 0 and not result.receipt and not result.check
    assert result.pending and "registration" in result.pending
    assert read_pointer(ObjectStore(output / "memory")).commit_id == pick.commit
    row = json.loads(result.index.read_bytes())
    assert len(row["events"]) == 4 and row["events"][-1]["stage"] == "final"
    assert row["registration_digest"] == expected[0]
    if fault == "unreadable":
        assert str(registration.resolve()) not in row["artifacts"]
        assert "PermissionError" in row["artifact_errors"][str(registration.resolve())]
        assert len([p for p in row["artifacts"] if p.endswith("/controlled-report.json")]) == 4
    if fault == "overwrite":
        assert row["artifacts"][str(registration.resolve())] != row["registration_digest"]
        assert registration.read_bytes() == b"[]"


def test_out_of_window_validation_is_distinct_from_publication(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.core.geometry import Rect
    from rsi_eda.memory.request import canonical_digest

    _, exp, _, policy, revision = world(tmp_path)
    pick = exp.plan.selection
    assert pick.claim
    hold, excluded = cases()
    scene = replace(hold.material.scene, bounds=Rect(0, 0, 36, 10))
    digest = canonical_digest(scene)
    report = canonical_digest(("accepted", digest))
    source = replace(hold.material.source, material_digest=digest)
    changed = replace(hold, material=replace(hold.material, source=source, scene=scene, input_digest=digest),
                      facts=replace(hold.facts, parent_digest=digest, report_digest=report),
                      target=replace(hold.target, parent_digest=digest, report_digest=report))
    trial = Trial(pick.claim, exp.plan.design, BASE, POINTS, recorded, (changed, excluded), exp.refs, revision)
    result = run_drs(pick.restore(), Branch(pick.prefix_digest, (pick.claim,), policy.permits),
                     Budget(4), trial, tmp_path / "window", policy)
    assert result.receipt and result.receipt.status == "PUBLISHED"
    assert result.pending and result.check and not result.check.passed
    assert result.check.rows[0].reason == "scope not reproduced"
    index = json.loads(result.index.read_bytes())
    assert index["registration_digest"] == sha256((result.index.parent / "registration.json").read_bytes()).hexdigest()
