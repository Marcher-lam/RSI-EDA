"""M16 contract: atomic submit, idempotency, stale events and archive."""

import json
import os
from dataclasses import dataclass, replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Literal, cast

import klayout.db as db
import klayout.rdb as rdb
import pytest

from rsi_eda.audit.replay import (
    record_admission,
    record_budget,
    record_scene,
    replay,
)
from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g1 import Scenario, admit_markers
from rsi_eda.gates.g2 import Policy
from rsi_eda.gates.locations import Location
from rsi_eda.gates.pair_checks import Endpoint, inspect_pair
from rsi_eda.physical.full_drc import DrcEvidence, check
from rsi_eda.physical.pair_gds import BoundGds, PairLayout, round_trip
from rsi_eda.physical.preflight import Preflight, ProbeRecord, ProcessProfile, probe
from rsi_eda.runtime.binding import (
    ActionRecord,
    Candidate,
    EvidenceSet,
    MarkerFact,
    Verification,
)
from rsi_eda.runtime.budget import Charge, Ledger, reserve
from rsi_eda.runtime.commit import (
    LayoutState,
    Original,
    RepairStep,
    SubmitRequest,
    case_from_json,
    edit_operation_from_json,
    edit_operation_to_json,
    evaluate_submit,
    pair_from_json,
    pair_to_json,
    policy_from_json,
    request_digest,
    submit,
    verification_from_json,
)
from rsi_eda.runtime.draft import Move
from rsi_eda.runtime.history import (
    DraftState,
    EditOperation,
    EditRejected,
    revise as revise_state,
    start,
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
from rsi_eda.synthetic.signature import GridPolicy

RULE = "TEST.SPACE"
KEY = "((10, 2, 12), (14, 2, 12))"
LOC = Location(RULE, KEY)
_SCRIPT = """#!/bin/sh
set -eu
if [ "$1" = "-v" ]; then echo 'KLayout 0.30.14'; exit 0; fi
dir=$(dirname "$0")
for arg in "$@"; do
  case "$arg" in report_file=*) report="${arg#report_file=}" ;; esac
done
cp "$dir/current.lyrdb" "$report"
"""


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
        rule=RULE,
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


def _endpoints() -> tuple[Endpoint, ...]:
    return tuple(
        Endpoint(role=role, x=x, y=y)
        for role, x in (("left_route", 5), ("right_route", 22))
        for y in (4, 8)
    )


def _write_report(path: Path, *, marked: bool) -> None:
    database = rdb.ReportDatabase("OFFLINE ONLY")
    database.top_cell_name = "TOP"
    cell = database.create_cell("TOP")
    rules = {RULE: database.create_category(RULE)}
    if marked:
        lhs = db.DEdge(0.010, 0.012, 0.010, 0.002)
        rhs = db.DEdge(0.014, 0.002, 0.014, 0.012)
        database.create_item(cell, rules[RULE]).add_value(db.DEdgePair(lhs, rhs))
    database.save(str(path))


def _environment(root: Path) -> tuple[Preflight, Path]:
    deck = root / "deck.lydrc"
    deck.write_bytes(b"offline deck\n")
    tool = root / "batch"
    tool.write_text(_SCRIPT)
    tool.chmod(0o700)
    digest = sha256(deck.read_bytes()).hexdigest()
    observed = ProbeRecord(
        source="probe",
        klayout_path=str(tool),
        klayout_version="0.30.14",
        deck_path=str(deck),
        deck_sha256=digest,
        spacing_rules=frozenset({(RULE, 17, 2)}),
    )
    env = probe(
        ProcessProfile(
            observed=observed,
            approval_source="approval",
            permission_source="permission",
            klayout_path=str(tool),
            klayout_version="0.30.14",
            deck_sha256=digest,
            top_cell="TOP",
            layer=17,
            datatype=2,
            dbu_nm=Decimal("1"),
            grid_dbu=1,
            grid_origin_dbu=(0, 0),
            spacing_rule=RULE,
            scope="full",
        )
    )
    return env, deck


def _check(
    gds: BoundGds, env: Preflight, out: Path, ledger: Ledger, tag: str
) -> DrcEvidence:
    permit = reserve(
        ledger,
        Charge("drc", "run", "task", 1, 1, tag, tag, gds.sha256),
    )
    return check(gds, env, out, permit=permit)


@dataclass(frozen=True)
class _Setup:
    case: PairCase
    draft0: DraftState
    original: Original
    env_root: Path
    env: Preflight
    ledger: Ledger
    parent_bound: BoundGds
    parent_report: DrcEvidence
    candidate_bound: BoundGds
    candidate_report: DrcEvidence
    dx: int


def _prepare(
    tmp_path: Path,
    name: str,
    *,
    retained: bool = False,
    max_dx: int = 8,
    dx: int = 5,
    wrong_dx: int | None = None,
) -> _Setup:
    case = _case(max_dx=max_dx)
    env_root = tmp_path / f"{name}-env"
    env_root.mkdir(mode=0o700)
    env, _ = _environment(env_root)
    ledger = Ledger("task", {"drc": 6}, seconds=30)
    parent_layout = PairLayout(
        "TOP", 0.001, 17, 2,
        {"left_route": case.initial.left, "right_route": case.initial.right},
    )
    parent_bound = round_trip(parent_layout, tmp_path / f"{name}-parent.gds")
    _write_report(env_root / "current.lyrdb", marked=True)
    parent_report = _check(parent_bound, env, tmp_path / f"{name}-checks", ledger, "parent")
    draft0 = start(case, xor_limit_dbu2=1000)
    moved = dx if wrong_dx is None else wrong_dx
    geometry = revise_state(
        draft0, EditOperation(kind="apply", move=Move(role="right_route", dx=moved))
    ).geometry
    candidate_layout = PairLayout(
        "TOP", 0.001, 17, 2,
        {"left_route": geometry.left, "right_route": geometry.right},
    )
    candidate_bound = round_trip(candidate_layout, tmp_path / f"{name}-candidate.gds")
    _write_report(env_root / "current.lyrdb", marked=retained)
    candidate_report = _check(candidate_bound, env, tmp_path / f"{name}-checks", ledger, "cand")
    original = Original(
        gds_path=str(parent_bound.path),
        gds_sha256=parent_bound.sha256,
        report_path=str(parent_report.report),
        report_sha256=parent_report.report_sha256,
        needs_repair=True,
    )
    return _Setup(
        case=case,
        draft0=draft0,
        original=original,
        env_root=env_root,
        env=env,
        ledger=ledger,
        parent_bound=parent_bound,
        parent_report=parent_report,
        candidate_bound=candidate_bound,
        candidate_report=candidate_report,
        dx=dx,
    )


def _candidate_and_evidence(
    setup: _Setup,
    draft: DraftState,
    *,
    bound: BoundGds | None = None,
    report: DrcEvidence | None = None,
    dx: int | None = None,
) -> tuple[Candidate, EvidenceSet]:
    chosen_bound = setup.candidate_bound if bound is None else bound
    chosen_report = setup.candidate_report if report is None else report
    chosen_dx = setup.dx if dx is None else dx
    hard = inspect_pair(setup.case, chosen_bound.layout, endpoints=_endpoints())
    action_inputs = json.dumps(
        {"role": "right_route", "action": "translate_x", "dx": chosen_dx}, sort_keys=True
    )
    record = ActionRecord(draft.accepted_digest, draft.revision, action_inputs)
    candidate = Candidate(draft.accepted_digest, draft.revision, record, chosen_bound)
    evidence = EvidenceSet(
        draft.accepted_digest,
        setup.parent_bound.sha256,
        setup.parent_report,
        chosen_report,
        hard,
        (RULE,),
    )
    return candidate, evidence


def _new_state(
    setup: _Setup,
    root: Path,
    *,
    mode: Literal["repair", "exploration"] = "repair",
) -> tuple[LayoutState, DraftState]:
    state = LayoutState(
        root,
        mode=mode,
        policy=Policy("target_strict", targets=(LOC,)),
        draft=setup.draft0,
        original=setup.original,
        metadata={"task": "m16"},
    )
    draft = state.revise(
        EditOperation(kind="apply", move=Move(role="right_route", dx=setup.dx)),
        event_id="edit-1",
    )
    return state, draft


def _state(
    tmp_path: Path,
    *,
    name: str = "state",
    mode: Literal["repair", "exploration"] = "repair",
    retained: bool = False,
    max_dx: int = 8,
) -> tuple[LayoutState, Verification, DraftState, Path]:
    setup = _prepare(tmp_path, name, retained=retained, max_dx=max_dx)
    root = tmp_path / name
    state, draft = _new_state(setup, root, mode=mode)
    candidate, evidence = _candidate_and_evidence(setup, draft)
    verification = state.verify(candidate, evidence)
    assert verification.issued, verification.reason
    return state, verification, draft, root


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


def _event_files(root: Path) -> list[Path]:
    return sorted((root / "events").glob("*.json"))


def test_idempotent(tmp_path: Path) -> None:
    state, verification, draft, root = _state(tmp_path)
    old_parent = state.parent_digest
    assert old_parent == draft.accepted_digest
    assert state.parent_digest == verification.parent_digest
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
    events = _event_files(root)
    assert [json.loads(path.read_text())["kind"] for path in events] == [
        "draft", "verify", "submit",
    ]
    saved_event = json.loads(events[-1].read_text())
    assert saved_event["kind"] == "submit" and saved_event["event_id"] == "event-1"
    assert saved_event["recorded"]["status"] == "ACCEPTED"
    state_doc = json.loads((root / "state.json").read_text())
    assert state_doc["parent_digest"] == receipt.parent_digest
    assert len(state_doc["accepted"]) == 1 and state_doc["events"] == 3
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["schema"] == "rsi-eda-runtime-archive-v2"
    assert manifest["mode"] == "repair" and manifest["metadata"] == {"task": "m16"}
    assert case_from_json(manifest["origin"]) == draft.origin
    assert policy_from_json(manifest["policy"]) == state.policy
    assert (
        verification_from_json(saved_event["data"]["verification"]) == verification
    )
    verify_event = json.loads(events[1].read_text())
    assert verify_event["kind"] == "verify"
    assert verification_from_json(verify_event["data"]["verification"]) == verification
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
        tmp_path, name="reject", retained=True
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
    crash_events = [path.read_bytes() for path in _event_files(crash_root)]
    crash_state_bytes = (crash_root / "state.json").read_bytes()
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
    assert [path.read_bytes() for path in _event_files(crash_root)] == crash_events
    assert (crash_root / "state.json").read_bytes() == crash_state_bytes
    state_doc = json.loads((crash_root / "state.json").read_text())
    assert state_doc["parent_digest"] == crash_parent and state_doc["accepted"] == []
    retried = submit(crash_state, _request("ev-crash", crash_verification))
    assert retried.status == "ACCEPTED"
    assert crash_state.parent_digest == retried.parent_digest

    rollback_state, rollback_verification, _, rollback_root = _state(
        tmp_path, name="rollback"
    )
    rollback_parent = rollback_state.parent_digest
    rollback_events = [path.read_bytes() for path in _event_files(rollback_root)]
    rollback_state_bytes = (rollback_root / "state.json").read_bytes()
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
    assert [path.read_bytes() for path in _event_files(rollback_root)] == rollback_events
    assert (rollback_root / "state.json").read_bytes() == rollback_state_bytes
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
    recorded = [
        json.loads(path.read_text())
        for path in _event_files(root)
        if json.loads(path.read_text())["event_id"] == "external"
    ]
    assert len(recorded) == 1
    assert recorded[0]["recorded"]["accepted"] is False
    assert recorded[0]["data"]["before_revision"] == draft.revision
    receipt = submit(state, _request("actual", verification))
    assert receipt.committed == (mode == "repair")
    assert receipt.status == ("ACCEPTED" if mode == "repair" else "SIMULATED")


@pytest.mark.parametrize("kind", ["draft", "submit", "attempt"])
def test_orchestrator_cannot_inject_runtime_events(tmp_path: Path, kind: str) -> None:
    state, _, draft, root = _state(tmp_path)
    events = [path.read_bytes() for path in _event_files(root)]
    with pytest.raises(ValueError, match="event kind"):
        state.record_event(kind, "injected", {}, {"accepted": True})
    assert [path.read_bytes() for path in _event_files(root)] == events
    assert state.draft == draft and not state.accepted and not state.receipts


def test_failed_edit_cannot_publish_an_unwritten_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, _, draft, root = _state(tmp_path)
    before = (root / "state.json").read_bytes()
    events = [path.read_bytes() for path in _event_files(root)]

    def fail_write(src: object, dst: object) -> None:
        raise OSError("disk unavailable")

    monkeypatch.setattr(os, "replace", fail_write)
    with pytest.raises(OSError, match="disk unavailable"):
        state.revise(EditOperation(kind="apply", move=Move(role="left_route", dx=1)),
                     event_id="denied")
    assert state.draft == draft and not state.failures
    assert [path.read_bytes() for path in _event_files(root)] == events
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
    check_evidence = DrcEvidence(
        "failed", bound, env, request, ("docker", "run"), tmp_path / "missing.lyrdb",
        exit_code=2, client_exit_code=125, container_id="container", elapsed_seconds=1.25,
        docker=DockerConfig("docker", tmp_path / "deck.lydrc"), reason="missing output",
    )
    saved = json.loads(json.dumps(run_to_json(check_evidence), allow_nan=False))
    assert saved["request"]["attempt_id"] == 3
    assert saved["request"]["input_digest"] == bound.sha256
    assert saved["profile"]["observed"]["spacing_rules"] == [["A", 17, 2], ["B", 17, 2]]
    assert saved["profile"]["dbu_nm"] == "1.00"
    assert saved["docker"]["deck"] == str(tmp_path / "deck.lydrc")
    assert saved["container_id"] == "container" and saved["client_exit_code"] == 125
    assert saved["exit_code"] == 2 and saved["elapsed_seconds"] == 1.25
    assert saved["reason"] == "missing output" and saved["report_sha256"] is None


# ---------------------------------------------------------------------------
# S0 closure: every new submit needs evidence issued by this state's verify
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["repair", "exploration"])
def test_unplanned_borrowed_verification_is_refused(
    tmp_path: Path, mode: Literal["repair", "exploration"]
) -> None:
    setup = _prepare(tmp_path, "borrow")
    issuer, issuer_draft = _new_state(setup, tmp_path / "borrow-issuer", mode=mode)
    candidate, evidence = _candidate_and_evidence(setup, issuer_draft)
    proof = issuer.verify(candidate, evidence)
    assert proof.issued
    receiver, receiver_draft = _new_state(setup, tmp_path / "borrow-receiver", mode=mode)
    assert receiver_draft == issuer_draft
    assert receiver.draft.accepted_digest == issuer.draft.accepted_digest
    parent_before = receiver.parent_digest
    request = _request("borrowed", proof)

    receipt = submit(receiver, request)

    if mode == "repair":
        assert receipt.status == "UNVERIFIED"
        assert receipt.reason == "missing runtime binding"
        assert [item.status for item in receiver.failures] == ["UNVERIFIED"]
    else:
        assert receipt.status == "SIMULATED"
        assert receipt.reason == "simulated UNVERIFIED: missing runtime binding"
        assert receiver.failures == ()
    assert not receipt.committed and receiver.accepted == ()
    assert receiver.parent_digest == parent_before and receiver.draft == receiver_draft
    assert submit(receiver, request) == receipt


@pytest.mark.parametrize("mode", ["repair", "exploration"])
def test_unplanned_physical_rejection_needs_runtime_binding(
    tmp_path: Path, mode: Literal["repair", "exploration"]
) -> None:
    setup = _prepare(tmp_path, "fake-reject", retained=True)
    issuer = tmp_path / "fake-reject-issuer"
    issuer_state, issuer_draft = _new_state(setup, issuer, mode=mode)
    candidate, evidence = _candidate_and_evidence(setup, issuer_draft)
    proof = issuer_state.verify(candidate, evidence)
    assert proof.issued
    receiver, receiver_draft = _new_state(setup, tmp_path / "fake-reject-receiver", mode=mode)
    parent_before = receiver.parent_digest

    forged = submit(receiver, _request("forged-reject", proof))

    if mode == "repair":
        assert forged.status == "UNVERIFIED"
        assert forged.reason == "missing runtime binding"
    else:
        assert forged.status == "SIMULATED"
        assert forged.reason == "simulated UNVERIFIED: missing runtime binding"
    assert "REJECTED" not in forged.reason
    assert not forged.committed and receiver.accepted == ()
    assert receiver.parent_digest == parent_before and receiver.draft == receiver_draft

    bound = submit(issuer_state, _request("bound-reject", proof))
    if mode == "exploration":
        assert bound.status == "SIMULATED" and "REJECTED" in bound.reason
    else:
        assert bound.status == "REJECTED" and bound.reason == "target_retained"
        assert issuer_state.failures[-1].status == "REJECTED"
    assert issuer_state.accepted == () and issuer_state.parent_digest == parent_before


@pytest.mark.parametrize("mode", ["repair", "exploration"])
def test_handwritten_verified_is_refused(
    tmp_path: Path, mode: Literal["repair", "exploration"]
) -> None:
    state, proof, draft, root = _state(tmp_path, mode=mode)
    events = [path.read_bytes() for path in _event_files(root)]
    state_doc = (root / "state.json").read_bytes()
    handwriting = Verification(
        status="VERIFIED",
        reason="",
        parent_digest=draft.accepted_digest,
        candidate_digest=proof.candidate_digest,
        revision=draft.revision,
        action_sha256="a" * 64,
        verification_id="1" * 32,
        report_sha256=proof.report_sha256,
        candidate_path=proof.candidate_path,
        report_path=proof.report_path,
        parent_verification_id=proof.parent_verification_id,
        parent_report_sha256=proof.parent_report_sha256,
        parent_gds_sha256=proof.parent_gds_sha256,
        candidate_facts=(),
        parent_facts=proof.parent_facts,
        hard_status="PASSED",
        catalog=(RULE,),
    )
    receipt = submit(state, _request("handwriting", handwriting))
    if mode == "repair":
        assert receipt.status == "UNVERIFIED"
        assert receipt.reason == "missing runtime binding"
    else:
        assert receipt.status == "SIMULATED"
        assert receipt.reason == "simulated UNVERIFIED: missing runtime binding"
    assert not receipt.committed and state.accepted == ()
    assert state.parent_digest == draft.accepted_digest
    after = _event_files(root)
    assert len(after) == len(events) + 1
    assert [path.read_bytes() for path in after[:-1]] == events
    assert (root / "state.json").read_bytes() != state_doc
    recorded = json.loads(after[-1].read_text())
    assert recorded["kind"] == "submit" and recorded["event_id"] == "handwriting"
    assert verification_from_json(recorded["data"]["verification"]) == handwriting


@pytest.mark.parametrize("mode", ["repair", "exploration"])
@pytest.mark.parametrize("fault", ["deck", "tampered_facts"])
def test_changed_inputs_after_verify_are_refused(
    tmp_path: Path, mode: Literal["repair", "exploration"], fault: str
) -> None:
    name = f"changed-{fault}"
    setup = _prepare(tmp_path, name, retained=fault == "tampered_facts")
    state, draft = _new_state(setup, tmp_path / name, mode=mode)
    candidate, evidence = _candidate_and_evidence(setup, draft)
    proof = state.verify(candidate, evidence)
    assert proof.issued
    if fault == "deck":
        (setup.env_root / "deck.lydrc").write_bytes(b"tampered deck\n")
        request_proof = proof
        expected = "changed runtime binding"
    else:
        request_proof = replace(proof, candidate_facts=())
        expected = "missing runtime binding"
    parent_before = state.parent_digest
    receipt = submit(state, _request("changed", request_proof))
    assert receipt.status == ("SIMULATED" if mode == "exploration" else "UNVERIFIED")
    assert expected in receipt.reason
    if mode == "exploration":
        assert "UNVERIFIED" in receipt.reason and "ADVANCE" not in receipt.reason
    assert not receipt.committed and state.accepted == ()
    assert state.parent_digest == parent_before and state.draft == draft
    assert submit(state, _request("changed", request_proof)) == receipt


@pytest.mark.parametrize("mode", ["repair", "exploration"])
@pytest.mark.parametrize("fault", ["candidate", "report", "parent"])
def test_artifact_changes_after_verify_are_refused(
    tmp_path: Path, mode: Literal["repair", "exploration"], fault: str
) -> None:
    name = f"artifact-{fault}"
    state, proof, draft, _ = _state(tmp_path, name=name, mode=mode)
    if fault == "candidate":
        assert proof.candidate_path is not None
        Path(proof.candidate_path).write_bytes(b"replaced candidate")
        expected = "candidate artifact changed"
    elif fault == "report":
        assert proof.report_path is not None
        Path(proof.report_path).write_bytes(b"replaced report")
        expected = "report artifact changed"
    else:
        Path(state.original.gds_path).write_bytes(b"replaced parent")
        expected = "parent GDS mismatch"
    parent_before = state.parent_digest
    receipt = submit(state, _request("changed", proof))
    if mode == "exploration" and fault == "parent":
        assert receipt.status == "SIMULATED" and "INVALID" in receipt.reason
    else:
        assert receipt.status == "INVALID"
    assert expected in receipt.reason
    assert not receipt.committed and state.accepted == ()
    assert state.parent_digest == parent_before and state.draft == draft
    assert submit(state, _request("changed", proof)) == receipt


def test_verify_requires_candidate_geometry_to_match_draft(tmp_path: Path) -> None:
    setup = _prepare(tmp_path, "geometry", wrong_dx=4)
    root = tmp_path / "geometry"
    state, draft = _new_state(setup, root)
    candidate, evidence = _candidate_and_evidence(setup, draft, dx=4)
    before_events = [path.read_bytes() for path in _event_files(root)]

    result = state.verify(candidate, evidence)

    assert result.status == "INVALID" and "wrong draft geometry" in result.reason
    assert not result.issued and not state.receipts and state.accepted == ()
    assert [path.read_bytes() for path in _event_files(root)] == before_events
    receipt = submit(state, _request("wrong-geometry", result))
    assert receipt.status == "INVALID" and receipt.reason == "wrong draft geometry"
    assert not receipt.committed and state.accepted == ()
    assert state.parent_digest == draft.accepted_digest and state.draft == draft


@pytest.mark.parametrize("mode", ["repair", "exploration"])
@pytest.mark.parametrize(
    ("fault", "match"),
    [("status", "verification status"), ("hard_status", "verification record")],
)
def test_unknown_verification_status_writes_no_undecodable_event(
    tmp_path: Path, mode: Literal["repair", "exploration"], fault: str, match: str
) -> None:
    state, proof, draft, root = _state(tmp_path, mode=mode)
    events = [path.read_bytes() for path in _event_files(root)]
    state_doc = (root / "state.json").read_bytes()
    if fault == "status":
        bad = replace(
            proof,
            status=cast(Literal["VERIFIED", "UNVERIFIED", "INVALID"], "OTHER"),
        )
    else:
        bad = replace(
            proof,
            hard_status=cast(Literal["PASSED", "REJECTED", "UNVERIFIED"], "MAYBE"),
        )
    with pytest.raises(ValueError, match=match):
        submit(state, _request("unknown-status", bad))
    assert [path.read_bytes() for path in _event_files(root)] == events
    assert (root / "state.json").read_bytes() == state_doc
    assert state.accepted == () and state.receipts == {}
    assert state.parent_digest == draft.accepted_digest and state.draft == draft
    for path in _event_files(root):
        event = json.loads(path.read_text())
        assert event["kind"] in ("draft", "verify")
        if event["kind"] == "verify":
            verification_from_json(event["data"]["verification"])


def test_legacy_unplanned_archive_stays_read_only_compatible(tmp_path: Path) -> None:
    setup = _prepare(tmp_path, "legacy")
    root = tmp_path / "legacy"
    state = LayoutState(
        root, mode="repair", policy=Policy("target_strict", targets=(LOC,)),
        draft=setup.draft0, original=setup.original, metadata={"task": "m16"},
    )
    record_scene(
        state, setup.case,
        GridPolicy(rule_bundle=setup.case.profile.rule_bundle, x_period=2, y_period=1),
    )
    scenario = Scenario(targets=())
    record_admission(state, "admission", scenario, (), admit_markers(scenario, ()))
    record_budget(state, "budget", {}, [])
    draft = state.revise(
        EditOperation(kind="apply", move=Move(role="right_route", dx=setup.dx)),
        event_id="edit-1",
    )
    candidate, evidence = _candidate_and_evidence(setup, draft)
    proof = state.verify(candidate, evidence)
    assert proof.issued
    request = _request("accept-1", proof)
    accepted = submit(state, request)
    assert accepted.status == "ACCEPTED" and accepted.committed

    denied = evaluate_submit(
        draft, Policy("target_strict", targets=(LOC,)), "repair", request,
        request_digest(request), None, accepted_parent=setup.original, steps=(),
        binding_digest=None, require_binding=True,
    )
    assert denied.receipt.status == "UNVERIFIED"
    assert "missing runtime binding" in denied.receipt.reason
    legacy = evaluate_submit(
        draft, Policy("target_strict", targets=(LOC,)), "repair", request,
        request_digest(request), None, accepted_parent=setup.original, steps=(),
        binding_digest=None,
    )
    assert legacy.receipt == accepted

    events = _event_files(root)
    kinds = {json.loads(path.read_text())["kind"]: path for path in events}
    assert set(kinds) == {"scene", "admission", "budget", "draft", "verify", "submit"}
    verify_path = kinds["verify"]
    submit_path = kinds["submit"]
    verify_seq = json.loads(verify_path.read_text())["seq"]
    submit_record = json.loads(submit_path.read_text())
    assert verify_seq + 1 == submit_record["seq"]
    verify_path.unlink()
    submit_record["seq"] -= 1
    target = submit_path.with_name(f"{submit_record['seq']:04d}.json")
    submit_path.unlink()
    target.write_text(json.dumps(submit_record, sort_keys=True) + "\n")
    state_record = json.loads((root / "state.json").read_text())
    state_record["events"] -= 1
    (root / "state.json").write_text(
        json.dumps(state_record, sort_keys=True, allow_nan=False) + "\n"
    )

    result = replay(root)

    assert result.ok and result.reason == ""
    assert not result.evidence_complete
    assert result.accepted == 1 and result.rejected == 0
    assert result.submit_statuses == ("ACCEPTED",)
    assert result.parent_digest == accepted.parent_digest
    assert result.revision == state.draft.revision
