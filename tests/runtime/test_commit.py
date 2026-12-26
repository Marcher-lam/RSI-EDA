"""M16 contract: atomic submit, idempotency, stale events and archive."""

import json
import os
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Literal

import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g2 import Policy
from rsi_eda.gates.locations import Location
from rsi_eda.physical.pair_gds import PairLayout, round_trip
from rsi_eda.runtime.binding import MarkerFact, Verification
from rsi_eda.runtime.commit import (
    LayoutState,
    Original,
    RepairStep,
    evaluate_submit,
    request_digest,
    SubmitRequest,
    case_from_json,
    edit_operation_from_json,
    edit_operation_to_json,
    pair_from_json,
    pair_to_json,
    policy_from_json,
    submit,
    verification_from_json,
)
from rsi_eda.runtime.draft import Move
from rsi_eda.runtime.history import (
    DraftState, EditOperation, EditRejected, revise as revise_state, start,
)
from rsi_eda.synthetic.pair import (
    Budget,
    Grant,
    Grid,
    PairCase,
    PairProfile,
    PairSpec,
    Task,
    resolve,
)

KEY = "k1"
LOC = Location("TEST.SPACE", KEY)


def _case(*, max_dx: int = 8) -> PairCase:
    profile = PairProfile(
        cell_id="pair",
        template_version="pair-v1",
        sampler_version="declared-v1",
        source="synthetic",
        source_license="test",
        material_digest="ab" * 32,
        grid=Grid(dbu_pm=1000, step=1, origin_x=0, origin_y=0, rounding="exact"),
        rule_bundle="fixture",
        top="TOP",
        layer=17,
        datatype=2,
        rule="TEST.SPACE",
        tolerance_dbu=0,
        grant=Grant(
            owner="TOP", definition="rect", layer=17, datatype=2,
            action="translate_x", placements=("right_route",),
        ),
        partitions=("net-a", "net-b"),
        bounds=Rect(0, 0, 40, 20),
        max_dx=max_dx,
        budget=Budget(max_actions=1, max_drc=1, timeout_s=30),
        allowed_incidental=(),
    )
    spec = PairSpec(
        task=Task(
            run_id="run", batch_id="batch", task_id="task",
            revision=1, family_id="family", root_seed=45,
        ),
        profile=profile,
        left=Rect(0, 0, 10, 12),
        right=Rect(20, 2, 32, 14),
        move_role="right_route",
        dx=-6,
        target_id="spacing",
        window=Rect(10, 2, 14, 12),
        interval=Interval(3, 11),
        min_count=1,
        max_count=1,
    )
    return resolve(spec)


def _state(
    tmp_path: Path,
    *,
    name: str = "state",
    mode: Literal["repair", "exploration"] = "repair",
    candidate_facts: tuple[MarkerFact, ...] = (),
    max_dx: int = 8,
) -> tuple[LayoutState, Verification, DraftState, Path]:
    case = _case(max_dx=max_dx)
    draft = start(case, xor_limit_dbu2=1000)
    draft = revise_state(
        draft, EditOperation(kind="apply", move=Move(role="right_route", dx=5))
    )
    layout = PairLayout(
        "TOP", 0.001, 17, 2,
        {"left_route": draft.geometry.left, "right_route": draft.geometry.right},
    )
    gds = round_trip(layout, tmp_path / f"{name}-candidate.gds")
    report = tmp_path / f"{name}-report.lyrdb"
    report.write_bytes(b"offline report for " + name.encode())
    origin_layout = PairLayout(
        "TOP", 0.001, 17, 2,
        {"left_route": case.initial.left, "right_route": case.initial.right},
    )
    origin_gds = round_trip(origin_layout, tmp_path / f"{name}-original.gds")
    origin_report = tmp_path / f"{name}-original-report.lyrdb"
    origin_report.write_bytes(b"offline original report")
    original = Original(
        gds_path=str(origin_gds.path),
        gds_sha256=origin_gds.sha256,
        report_path=str(origin_report),
        report_sha256=sha256(origin_report.read_bytes()).hexdigest(),
        needs_repair=True,
    )
    verification = Verification(
        status="VERIFIED",
        reason="",
        parent_digest=draft.accepted_digest,
        candidate_digest=gds.sha256,
        revision=draft.revision,
        action_sha256="a" * 64,
        verification_id="1" * 32,
        report_sha256=sha256(report.read_bytes()).hexdigest(),
        candidate_path=str(gds.path),
        report_path=str(report),
        parent_facts=(MarkerFact("TEST.SPACE", KEY, 1),),
        candidate_facts=candidate_facts,
        hard_status="PASSED",
        catalog=("TEST.SPACE",),
    )
    policy = Policy("target_strict", targets=(LOC,))
    state = LayoutState(
        tmp_path / name,
        mode=mode,
        policy=policy,
        draft=draft,
        original=original,
        metadata={"task": "m16"},
    )
    return state, verification, draft, tmp_path / name


def _request(
    event_id: str,
    verification: Verification,
    *,
    submit_flag: bool = True,
    source: Literal["runtime", "program"] = "runtime",
) -> SubmitRequest:
    return SubmitRequest(
        event_id=event_id, submit=submit_flag, verification=verification, source=source
    )


def test_idempotent(tmp_path: Path) -> None:
    state, verification, draft, root = _state(tmp_path)
    old_parent = state.parent_digest
    assert old_parent == draft.accepted_digest
    request = _request("event-1", verification)

    receipt = submit(state, request)

    assert receipt.status == "ACCEPTED" and receipt.committed
    assert receipt.previous_parent == old_parent
    assert receipt.parent_digest == state.parent_digest != old_parent
    assert receipt.candidate_digest == verification.candidate_digest
    assert receipt.revision == draft.revision and receipt.reason == "target_removed"
    assert not receipt.exploration
    assert len(state.accepted) == 1
    accepted = state.accepted[0]
    assert accepted.event_id == "event-1"
    assert accepted.parent_before == old_parent
    assert accepted.parent_after == receipt.parent_digest
    assert accepted.candidate_digest == verification.candidate_digest
    assert accepted.candidate_path == verification.candidate_path
    assert accepted.report_sha256 == verification.report_sha256
    assert accepted.report_path == verification.report_path
    assert accepted.verification_id == verification.verification_id
    assert accepted.revision == draft.revision
    assert accepted.revision_after == state.draft.revision
    assert accepted.verdict_reason == "target_removed" and accepted.task_complete
    assert not state.draft.permits(verification)
    assert state.receipts["event-1"] == receipt

    again = submit(state, request)
    assert again == receipt and state.parent_digest == receipt.parent_digest
    assert len(state.accepted) == 1
    events = sorted((root / "events").glob("*.json"))
    assert len(events) == 1
    saved_event = json.loads(events[0].read_text())
    assert saved_event["kind"] == "submit" and saved_event["event_id"] == "event-1"
    assert saved_event["recorded"]["status"] == "ACCEPTED"
    state_doc = json.loads((root / "state.json").read_text())
    assert state_doc["parent_digest"] == receipt.parent_digest
    assert len(state_doc["accepted"]) == 1 and state_doc["events"] == 1
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["schema"] == "rsi-eda-runtime-archive-v2"
    assert manifest["mode"] == "repair" and manifest["metadata"] == {"task": "m16"}
    assert case_from_json(manifest["origin"]) == draft.origin
    assert policy_from_json(manifest["policy"]) == state.policy
    assert (
        verification_from_json(saved_event["data"]["verification"]) == verification
    )
    operation = EditOperation(kind="apply", move=Move(role="right_route", dx=5))
    assert edit_operation_from_json(edit_operation_to_json(operation)) == operation
    assert pair_from_json(pair_to_json(draft.geometry)) == draft.geometry

    program = _request("event-prog", verification, source="program")
    refused = submit(state, program)
    assert refused.status == "REJECTED" and "program cannot submit" in refused.reason
    assert not refused.committed and state.parent_digest == receipt.parent_digest
    assert len(state.accepted) == 1

    ex_state, ex_verification, _, _ = _state(tmp_path, name="explore", mode="exploration")
    ex_parent = ex_state.parent_digest
    simulated = submit(ex_state, _request("ex-1", ex_verification))
    assert simulated.status == "SIMULATED" and not simulated.committed
    assert simulated.exploration and simulated.parent_digest == ex_parent
    assert "simulated" in simulated.reason and "target_removed" in simulated.reason
    assert ex_state.accepted == () and ex_state.parent_digest == ex_parent
    assert ex_state.failures == ()
    assert submit(ex_state, _request("ex-1", ex_verification)) == simulated


def test_stale_parent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state, verification, _, _ = _state(tmp_path)
    accepted = submit(state, _request("event-1", verification))
    assert accepted.status == "ACCEPTED"
    settled_parent = state.parent_digest

    changed = replace(verification, action_sha256="b" * 64)
    conflict = submit(state, _request("event-1", changed))
    assert conflict.status == "REJECTED"
    assert "different content" in conflict.reason
    assert not conflict.committed and state.parent_digest == settled_parent
    assert state.receipts["event-1"] == accepted
    assert len(state.accepted) == 1

    stale_state, stale_verification, _, _ = _state(tmp_path, name="stale")
    old_parent = replace(stale_verification, parent_digest="f" * 64)
    stale = submit(stale_state, _request("ev-stale", old_parent))
    assert stale.status == "REJECTED" and stale.reason == "stale parent"
    assert stale_state.accepted == ()
    assert stale_state.parent_digest == stale_state.draft.accepted_digest

    edit_state, edit_verification, _, _ = _state(tmp_path, name="edit")
    before_edit = edit_state.parent_digest
    edit_state.revise(
        EditOperation(kind="apply", move=Move(role="right_route", dx=1)),
        event_id="draft-1",
    )
    edited = submit(edit_state, _request("ev-edited", edit_verification))
    assert edited.status == "REJECTED"
    assert edited.reason == "draft edited after verification"
    assert edit_state.accepted == () and edit_state.parent_digest == before_edit

    reject_state, reject_verification, _, _ = _state(
        tmp_path, name="reject", candidate_facts=(MarkerFact("TEST.SPACE", KEY, 1),)
    )
    rejected = submit(reject_state, _request("ev-reject", reject_verification))
    assert rejected.status == "REJECTED" and rejected.reason == "target_retained"
    assert not rejected.committed and reject_state.accepted == ()
    assert [item.status for item in reject_state.failures] == ["REJECTED"]

    idle_state, idle_verification, _, _ = _state(tmp_path, name="idle")
    idle_parent = idle_state.parent_digest
    unrequested = submit(
        idle_state, _request("ev-idle", idle_verification, submit_flag=False)
    )
    assert unrequested.status == "NOT_REQUESTED" and not unrequested.committed
    assert unrequested.reason == "commit not requested"
    assert idle_state.accepted == () and idle_state.parent_digest == idle_parent
    assert [item.status for item in idle_state.failures] == ["NOT_REQUESTED"]
    assert (
        submit(idle_state, _request("ev-idle", idle_verification, submit_flag=False))
        == unrequested
    )

    tamper_state, tamper_verification, _, _ = _state(tmp_path, name="tamper")
    assert tamper_verification.candidate_path is not None
    Path(tamper_verification.candidate_path).write_bytes(b"replaced")
    tampered = submit(tamper_state, _request("ev-tamper", tamper_verification))
    assert tampered.status == "INVALID"
    assert "candidate artifact changed" in tampered.reason
    assert tamper_state.accepted == ()

    crash_state, crash_verification, _, crash_root = _state(tmp_path, name="crash")
    crash_parent = crash_state.parent_digest
    crash_root.chmod(0o500)
    try:
        interrupted = submit(crash_state, _request("ev-crash", crash_verification))
    finally:
        crash_root.chmod(0o700)
    assert interrupted.status == "INVALID"
    assert "commit interrupted" in interrupted.reason
    assert not interrupted.committed
    assert crash_state.parent_digest == crash_parent
    assert crash_state.accepted == () and crash_state.receipts == {}
    state_doc = json.loads((crash_root / "state.json").read_text())
    assert state_doc["parent_digest"] == crash_parent and state_doc["accepted"] == []
    assert sorted((crash_root / "events").glob("*.json")) == []
    retried = submit(crash_state, _request("ev-crash", crash_verification))
    assert retried.status == "ACCEPTED"
    assert crash_state.parent_digest == retried.parent_digest

    rollback_state, rollback_verification, _, rollback_root = _state(
        tmp_path, name="rollback"
    )
    rollback_parent = rollback_state.parent_digest
    real_replace = os.replace
    calls = {"count": 0}

    def flaky_replace(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("injected replace failure")
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", flaky_replace)
    try:
        failed = submit(rollback_state, _request("ev-rollback", rollback_verification))
    finally:
        monkeypatch.setattr(os, "replace", real_replace)
    assert failed.status == "INVALID"
    assert "commit interrupted" in failed.reason
    assert calls["count"] == 2
    assert rollback_state.parent_digest == rollback_parent
    assert rollback_state.accepted == () and rollback_state.receipts == {}
    assert sorted((rollback_root / "events").glob("*.json")) == []
    rollback_state_doc = json.loads((rollback_root / "state.json").read_text())
    assert rollback_state_doc["parent_digest"] == rollback_parent
    resumed = submit(rollback_state, _request("ev-rollback", rollback_verification))
    assert resumed.status == "ACCEPTED"
    assert rollback_state.parent_digest == resumed.parent_digest


@pytest.mark.parametrize("mode", ["repair", "exploration"])
def test_only_submit_can_advance_the_accepted_parent(
    tmp_path: Path, mode: Literal["repair", "exploration"]
) -> None:
    state, verification, draft, root = _state(tmp_path, mode=mode)
    operation = EditOperation(kind="reparent", geometry=draft.geometry)
    with pytest.raises(EditRejected, match="submit"):
        state.revise(operation, event_id="external")
    assert state.parent_digest == draft.accepted_digest and state.draft == draft
    assert not state.accepted and not state.receipts
    recorded = json.loads((root / "events/0001.json").read_text())
    assert recorded["recorded"]["accepted"] is False
    assert recorded["data"]["before_revision"] == draft.revision
    receipt = submit(state, _request("actual", verification))
    assert receipt.committed == (mode == "repair")
    assert receipt.status == ("ACCEPTED" if mode == "repair" else "SIMULATED")


@pytest.mark.parametrize("kind", ["draft", "submit", "attempt"])
def test_orchestrator_cannot_inject_runtime_events(tmp_path: Path, kind: str) -> None:
    state, _, draft, root = _state(tmp_path)
    with pytest.raises(ValueError, match="event kind"):
        state.record_event(kind, "injected", {}, {"accepted": True})
    assert not list((root / "events").iterdir())
    assert state.draft == draft and not state.accepted and not state.receipts


def test_failed_edit_cannot_publish_an_unwritten_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, _, draft, root = _state(tmp_path)
    before = (root / "state.json").read_bytes()

    def fail_write(src: object, dst: object) -> None:
        raise OSError("disk unavailable")

    monkeypatch.setattr(os, "replace", fail_write)
    with pytest.raises(OSError, match="disk unavailable"):
        state.revise(EditOperation(kind="apply", move=Move(role="left_route", dx=1)),
                     event_id="denied")
    assert state.draft == draft and not state.failures
    assert not list((root / "events").iterdir())
    assert (root / "state.json").read_bytes() == before


@pytest.mark.parametrize("fault", ["original", "reported", "bytes", "parent_id"])
def test_parent_evidence_must_still_match_the_accepted_version(tmp_path: Path, fault: str) -> None:
    state, verification, draft, _ = _state(tmp_path)
    original = state.original
    proof = replace(verification, parent_gds_sha256=original.gds_sha256,
                    parent_report_sha256=original.report_sha256)
    if fault == "original":
        proof = replace(proof, parent_gds_sha256="b" * 64)
    elif fault == "reported":
        proof = replace(proof, parent_report_sha256="b" * 64)
    elif fault == "bytes":
        Path(original.gds_path).write_bytes(b"other parent")
    else:
        proof = replace(proof, parent_verification_id=proof.verification_id)
    refused = submit(state, _request("wrong-parent", proof))
    assert refused.status == "INVALID" and "parent" in refused.reason
    assert not state.accepted and state.draft == draft


def _plan(first: PairCase) -> tuple[RepairStep, RepairStep]:
    second = replace(first, target=replace(first.target, target_id="other"))
    return (
        RepairStep(first, LOC, ("left_a", "right_a")),
        RepairStep(second, Location(LOC.rule, "k2"), ("left_b", "right_b")),
    )


def test_partial_acceptance_selects_the_other_registered_target(tmp_path: Path) -> None:
    state, proof, draft, _ = _state(tmp_path)
    steps = _plan(draft.origin)
    remaining = steps[1].location
    policy = Policy("target_strict", targets=(LOC, remaining), assigned=(LOC,))
    old = MarkerFact(remaining.rule, remaining.key, 1)
    verified = replace(proof, parent_facts=(MarkerFact(LOC.rule, LOC.key, 1), old),
                       candidate_facts=(old,), parent_gds_sha256=state.original.gds_sha256,
                       parent_report_sha256=state.original.report_sha256)
    request = _request("first", verified)
    result = evaluate_submit(draft, policy, "repair", request, request_digest(request), None,
                             accepted_parent=state.original, steps=steps,
                             binding_digest=verified.lock_digest)
    assert result.accepted is not None and not result.accepted.task_complete
    following = result.new_draft
    assert following is not None and following.origin == steps[1].case
    assert following.history == () and following.geometry == steps[1].case.initial
    assert following.accepted_digest == result.accepted.parent_after
    assert following.revision == result.accepted.revision_after != draft.revision
    assert result.next_policy == replace(policy, assigned=(remaining,))
    assert not following.permits(verified)


def test_freeze_distinct_assignments_before_repair(tmp_path: Path) -> None:
    state, _, draft, _ = _state(tmp_path)
    first, second = _plan(draft.origin)
    policy = Policy("target_strict", targets=(first.location, second.location), assigned=(LOC,))
    original = state.original
    plan = (first, second)
    for index, bad in enumerate((
        (first,), (first, first), (second, first),
        (first, replace(second, roles=first.roles)),
        (first, replace(second, location=LOC)),
        (first, replace(second, case=replace(second.case, task=replace(second.case.task, revision=2)))),
    )):
        root = tmp_path / str(index)
        with pytest.raises(ValueError, match="plan"):
            LayoutState(root, mode="repair", policy=policy, draft=draft, original=original, steps=bad)
        assert not (root / "manifest.json").exists()
    registered = LayoutState(tmp_path / "registered", mode="repair", policy=policy,
                             draft=draft, original=original, steps=plan)
    manifest = json.loads((registered.root / "manifest.json").read_text())
    assert manifest["steps"][1]["roles"] == ["left_b", "right_b"]
    assert case_from_json(manifest["steps"][1]["case"]) == second.case
    assert manifest["steps"][1]["location"] == [LOC.rule, "k2"]


def test_a_planned_repair_needs_runtime_bound_evidence(tmp_path: Path) -> None:
    old_state, proof, draft, _ = _state(tmp_path)
    steps = _plan(draft.origin)
    remaining = steps[1].location
    policy = Policy("target_strict", targets=(LOC, remaining), assigned=(LOC,))
    state = LayoutState(tmp_path / "plan", mode="repair", policy=policy,
                        draft=draft, original=old_state.original, steps=steps)
    other = MarkerFact(remaining.rule, remaining.key, 1)
    unbound = replace(proof, parent_facts=(MarkerFact(LOC.rule, LOC.key, 1), other),
                      candidate_facts=(other,), parent_gds_sha256=state.original.gds_sha256,
                      parent_report_sha256=state.original.report_sha256)
    refused = submit(state, _request("unbound", unbound))
    assert refused.status == "UNVERIFIED" and "binding" in refused.reason
    assert state.draft == draft and state.policy == policy and not state.accepted
    assert submit(state, _request("unbound", unbound)) == refused


def test_exploration_checks_the_same_parent_before_simulating_advance(tmp_path: Path) -> None:
    state, verification, draft, _ = _state(tmp_path, mode="exploration")
    Path(state.original.gds_path).write_bytes(b"changed parent")
    receipt = submit(state, _request("simulate", verification))
    assert receipt.status == "SIMULATED" and not receipt.committed
    assert "INVALID" in receipt.reason and "parent" in receipt.reason
    assert state.draft == draft and not state.accepted


def test_exploration_cannot_simulate_advance_without_a_planned_binding(tmp_path: Path) -> None:
    old, proof, draft, _ = _state(tmp_path)
    steps = _plan(draft.origin)
    other = steps[1].location
    policy = Policy("target_strict", targets=(LOC, other), assigned=(LOC,))
    state = LayoutState(tmp_path / "plan", mode="exploration", policy=policy,
                        draft=draft, original=old.original, steps=steps)
    second = MarkerFact(other.rule, other.key, 1)
    unbound = replace(proof, parent_facts=(MarkerFact(LOC.rule, LOC.key, 1), second),
                      candidate_facts=(second,))
    receipt = submit(state, _request("simulate", unbound))
    assert receipt.status == "SIMULATED" and "missing runtime binding" in receipt.reason
    assert not receipt.committed and state.draft == draft and not state.accepted


def test_an_event_id_cannot_change_operation_kind(tmp_path: Path) -> None:
    state, proof, draft, _ = _state(tmp_path)
    state.record_event("budget", "already-used", {}, {})
    denied = submit(state, _request("already-used", proof))
    assert denied.status == "REJECTED" and "event id" in denied.reason
    assert not state.accepted and state.draft == draft
    ok = submit(state, _request("fresh", proof))
    assert ok.committed
    with pytest.raises(ValueError, match="event id"):
        state.record_event("admission", "fresh", {}, {})
    with pytest.raises(ValueError, match="event id"):
        state.revise(EditOperation(kind="reset"), event_id="fresh")


@pytest.mark.parametrize("mode", ["repair", "exploration"])
@pytest.mark.parametrize("corrupt_parent", [False, True])
def test_a_physical_rejection_also_needs_a_binding(
    tmp_path: Path, mode: Literal["repair", "exploration"], corrupt_parent: bool,
) -> None:
    old, proof, draft, _ = _state(tmp_path)
    plan = _plan(draft.origin)
    policy = Policy("target_strict", targets=(LOC, plan[1].location), assigned=(LOC,))
    state = LayoutState(tmp_path / "plan", mode=mode, policy=policy, draft=draft,
                        original=old.original, steps=plan)
    unbound = replace(
        proof, candidate_facts=(MarkerFact(LOC.rule, "new", 1),),
        parent_gds_sha256=old.original.gds_sha256, parent_report_sha256=old.original.report_sha256,
    )
    if corrupt_parent:
        Path(state.original.gds_path).write_bytes(b"changed")
    request = _request("rejection", unbound)
    receipt = submit(state, request)
    assert receipt.status == (
        "SIMULATED" if mode == "exploration" else "INVALID" if corrupt_parent else "UNVERIFIED"
    )
    assert ("parent GDS mismatch" if corrupt_parent else "missing runtime binding") in receipt.reason
    assert not receipt.committed and not state.accepted and state.draft == draft
    assert submit(state, request) == receipt


def test_run_record_preserves_measured_failure(tmp_path: Path) -> None:
    from decimal import Decimal

    from rsi_eda.physical.full_drc import DockerConfig, DrcEvidence
    from rsi_eda.physical.preflight import Preflight, ProbeRecord, ProcessProfile
    from rsi_eda.runtime.budget import Charge
    from rsi_eda.runtime.commit import run_to_json

    case = _case()
    layout = PairLayout("TOP", 0.001, 17, 2, {
        "left_route": case.initial.left, "right_route": case.initial.right,
    })
    bound = round_trip(layout, tmp_path / "parent.gds")
    request = Charge("drc", "run", "pair", 1, 3, "initial", "initial", bound.sha256)
    observed = ProbeRecord(spacing_rules=frozenset({("B", 17, 2), ("A", 17, 2)}))
    env = Preflight(ProcessProfile(observed=observed, dbu_nm=Decimal("1.00")))
    check = DrcEvidence(
        "failed", bound, env, request, ("docker", "run"), tmp_path / "missing.lyrdb",
        exit_code=2, client_exit_code=125, container_id="container", elapsed_seconds=1.25,
        docker=DockerConfig("docker", tmp_path / "deck.lydrc"), reason="missing output",
    )
    saved = json.loads(json.dumps(run_to_json(check), allow_nan=False))
    assert saved["request"]["attempt_id"] == 3
    assert saved["request"]["input_digest"] == bound.sha256
    assert saved["profile"]["observed"]["spacing_rules"] == [["A", 17, 2], ["B", 17, 2]]
    assert saved["profile"]["dbu_nm"] == "1.00"
    assert saved["docker"]["deck"] == str(tmp_path / "deck.lydrc")
    assert saved["container_id"] == "container" and saved["client_exit_code"] == 125
    assert saved["exit_code"] == 2 and saved["elapsed_seconds"] == 1.25
    assert saved["reason"] == "missing output" and saved["report_sha256"] is None
