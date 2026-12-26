"""M17 contract: delivery of the last accepted verified bytes."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import klayout.db as db
import klayout.rdb as rdb
import pytest

from rsi_eda.core.geometry import Rect
from rsi_eda.gates.g2 import Policy
from rsi_eda.physical.full_drc import DrcEvidence, check
from rsi_eda.runtime.binding import (
    Candidate,
    EvidenceSet,
    Verification,
)
from rsi_eda.runtime.budget import BudgetExhausted, Charge, reserve
from rsi_eda.runtime.commit import (
    LayoutState, Original, RepairStep, SubmitRequest, step_action, submit,
)
from rsi_eda.runtime.delivery import Delivery, finalize
from rsi_eda.runtime.draft import Move
from rsi_eda.runtime.history import EditOperation
from rsi_eda.synthetic.repair_fixture import (
    RepairBound,
    RepairChecks,
    RepairFixture,
    RepairLayout,
    draft_for,
    inspect_layout,
    pair_case_for,
    prepare_repair_fixture,
    round_trip,
)

_SCRIPT = """#!/bin/sh
set -eu
if [ "$1" = "-v" ]; then echo 'KLayout 0.30.14'; exit 0; fi
dir=$(dirname "$0")
for arg in "$@"; do
  case "$arg" in report_file=*) report="${arg#report_file=}" ;; esac
done
cp "$dir/current.lyrdb" "$report"
"""
INITIAL_ROWS = [
    ("TEST.S.1", 10, 14, 2, 6),
    ("TEST.S.1", 10, 14, 22, 26),
]
BASE_OBJECTS = {
    "left_a": {"x0": 0, "y0": 0, "x1": 10, "y1": 12},
    "right_a": {"x0": 14, "y0": 2, "x1": 26, "y1": 14},
    "left_b": {"x0": 0, "y0": 20, "x1": 10, "y1": 32},
    "right_b": {"x0": 14, "y0": 22, "x1": 26, "y1": 34},
}


def _write_report(path: Path, rows: list[tuple[str, int, int, int, int]]) -> None:
    database = rdb.ReportDatabase("OFFLINE ONLY")
    database.top_cell_name = "PAIR4"
    cell = database.create_cell("PAIR4")
    rule = database.create_category("TEST.S.1")
    for _, x1, x2, y0, y1 in rows:
        lhs = db.DEdge(x1 / 1000, y1 / 1000, x1 / 1000, y0 / 1000)
        rhs = db.DEdge(x2 / 1000, y0 / 1000, x2 / 1000, y1 / 1000)
        database.create_item(cell, rule).add_value(db.DEdgePair(lhs, rhs))
    database.save(str(path))


def _profile(tmp_path: Path) -> Path:
    root = tmp_path / "fixture-env"
    root.mkdir()
    deck = root / "deck.lydrc"
    deck.write_bytes(b"offline deck\n")
    tool = root / "batch"
    tool.write_text(_SCRIPT)
    tool.chmod(0o700)
    digest = sha256(deck.read_bytes()).hexdigest()
    _write_report(root / "current.lyrdb", INITIAL_ROWS)
    profile = {
        "registration": "M20-offline",
        "config_version": "m17-delivery-v1",
        "attempt_id": 1,
        "task": {
            "run_id": "m17", "batch_id": "batch", "task_id": "fixture",
            "revision": 1, "family_id": "family", "root_seed": 17,
        },
        "process": {
            "klayout_path": str(tool),
            "klayout_version": "0.30.14",
            "deck_sha256": digest,
            "approval_source": "approval",
            "permission_source": "permission",
            "top_cell": "PAIR4",
            "dbu_nm": "1",
            "grid_dbu": 1,
            "grid_origin_dbu": [0, 0],
            "layer": 71,
            "datatype": 3,
            "spacing_rule": "TEST.S.1",
            "scope": "full",
            "observed": {
                "source": "probe",
                "klayout_path": str(tool),
                "klayout_version": "0.30.14",
                "deck_path": str(deck),
                "deck_sha256": digest,
                "spacing_rules": [["TEST.S.1", 71, 3]],
            },
        },
        "catalog": ["TEST.S.1"],
        "docker": None,
        "budget": {"max_drc": 3, "timeout_s": 30},
        "layout": {
            "top": "PAIR4", "layer": 71, "datatype": 3, "dbu_pm": 1000,
            "objects": BASE_OBJECTS,
        },
        "targets": [
            {
                "target_id": "t-a", "rule": "TEST.S.1", "layer": 71, "datatype": 3,
                "window": {"x0": 10, "y0": 2, "x1": 14, "y1": 6},
                "interval": {"lo": 2, "hi": 6},
                "min_count": 1, "max_count": 1, "tolerance_dbu": 0,
                "object_roles": ["left_a", "right_a"], "expect": "violation",
            },
            {
                "target_id": "t-b", "rule": "TEST.S.1", "layer": 71, "datatype": 3,
                "window": {"x0": 10, "y0": 22, "x1": 14, "y1": 26},
                "interval": {"lo": 22, "hi": 26},
                "min_count": 1, "max_count": 1, "tolerance_dbu": 0,
                "object_roles": ["left_b", "right_b"], "expect": "violation",
            },
        ],
        "assignment": ["t-a", "t-b"],
        "fixed_roles": ["left_a", "left_b"],
        "editable_roles": ["right_a", "right_b"],
        "max_dx": 8,
        "grid_step": 1,
        "bounds": {"x0": 0, "y0": 0, "x1": 40, "y1": 40},
        "partitions": [["left_a"], ["right_a"], ["left_b"], ["right_b"]],
        "endpoints": [
            {"role": "left_a", "x": 5, "y": 4},
            {"role": "left_a", "x": 5, "y": 8},
            {"role": "right_a", "x": 20, "y": 4},
            {"role": "right_a", "x": 20, "y": 8},
            {"role": "left_b", "x": 5, "y": 24},
            {"role": "left_b", "x": 5, "y": 28},
            {"role": "right_b", "x": 20, "y": 24},
            {"role": "right_b", "x": 20, "y": 28},
        ],
    }
    path = tmp_path / "m17-profile.json"
    path.write_text(json.dumps(profile))
    return path


def _check_layout(
    fixture: RepairFixture,
    layout: RepairLayout,
    rows: list[tuple[str, int, int, int, int]],
    tag: str,
    *,
    parent_digest: str | None = None,
) -> tuple[RepairBound, DrcEvidence, RepairChecks]:
    env_root = fixture.out.parent / "fixture-env"
    _write_report(env_root / "current.lyrdb", rows)
    bound = round_trip(layout, fixture.out / f"{tag}.gds")
    permit = reserve(
        fixture.ledger,
        Charge(
            "drc", fixture.task.run_id, fixture.task.task_id,
            fixture.task.revision, 1, tag, tag, bound.sha256, batch_id=fixture.task.batch_id,
        ),
    )
    report = check(
        bound, fixture.preflight, fixture.out / f"checks-{tag}",
        permit=permit, docker=None,
    )
    assert report.status == "VERIFIED", report.reason
    digest = fixture.parent_digest if parent_digest is None else parent_digest
    checks = inspect_layout(fixture.rules, digest, layout)
    assert checks.status == "PASSED"
    return bound, report, checks


def _layout_with(fixture: RepairFixture, updates: dict[str, Rect]) -> RepairLayout:
    return RepairLayout(
        fixture.layout.top_cell,
        fixture.layout.dbu,
        fixture.layout.layer,
        fixture.layout.datatype,
        {**dict(fixture.layout.objects), **updates},
    )


def _step(fixture: RepairFixture, target_id: str) -> RepairStep:
    item = fixture.target(target_id)
    return RepairStep(pair_case_for(fixture, target_id), item.location, item.target.object_roles)


def _attempt(
    fixture: RepairFixture, state: LayoutState, parent: RepairBound,
    parent_report: DrcEvidence, rows: list[tuple[str, int, int, int, int]],
    tag: str, dx: int,
) -> tuple[RepairBound, DrcEvidence, Verification]:
    step = _step(fixture, fixture.assignment[len(state.accepted)])
    assert state.draft.origin == step.case
    prior_revision = state.draft.revision
    draft = state.revise(
        EditOperation(kind="apply", move=Move(role="right_route", dx=dx)), event_id=f"edit-{tag}",
    )
    assert draft.revision != prior_revision
    layout = _layout_with(fixture, {**parent.layout.objects, step.roles[1]: draft.geometry.right})
    bound, report, checks = _check_layout(
        fixture, layout, rows, tag, parent_digest=state.parent_digest
    )
    candidate = Candidate(
        state.parent_digest, draft.revision, step_action(step, draft), bound
    )
    evidence = EvidenceSet(
        state.parent_digest, parent.sha256, parent_report, report, checks, fixture.catalog
    )
    verification = state.verify(candidate, evidence)
    assert verification.issued and verification.revision == draft.revision
    return bound, report, verification


def _accepted_state(
    fixture: RepairFixture, root: Path, *, tag: str = "accept-a", block: bool = False,
) -> tuple[LayoutState, RepairBound, DrcEvidence, Verification]:
    steps = tuple(_step(fixture, key) for key in fixture.assignment)
    original = Original(
        str(fixture.bound.path), fixture.bound.sha256, str(fixture.evidence.report),
        fixture.evidence.report_sha256,
    )
    policy = Policy("block_progress", targets=()) if block else Policy(
        "target_strict", targets=tuple(step.location for step in steps),
        assigned=(steps[0].location,),
    )
    state = LayoutState(
        root, mode="repair", policy=policy, original=original, steps=steps,
        draft=draft_for(fixture, fixture.assignment[0], xor_limit_dbu2=1000),
    )
    bound, report, verification = _attempt(
        fixture, state, fixture.bound, fixture.evidence, INITIAL_ROWS[1:], tag, 5,
    )
    receipt = submit(state, SubmitRequest(tag, True, verification))
    assert receipt.status == "ACCEPTED" and receipt.committed
    assert not state.accepted[0].task_complete and state.draft.origin == steps[1].case
    if not block:
        assert state.policy.assigned == (steps[1].location,)
    return state, bound, report, verification


def _second_attempt(
    fixture: RepairFixture, state: LayoutState, parent_bound: RepairBound,
    parent_report: DrcEvidence,
) -> Verification:
    _, _, proof = _attempt(
        fixture, state, parent_bound, parent_report, [("TEST.S.1", 10, 15, 22, 26)],
        "reject-b", 1,
    )
    return proof


def _two_accepted_state(
    fixture: RepairFixture, root: Path
) -> tuple[LayoutState, RepairBound, RepairBound]:
    state, bound_a, report_a, _ = _accepted_state(fixture, root, tag="order-a", block=True)
    bound_b, _, verification_b = _attempt(
        fixture, state, bound_a, report_a, [], "order-b", 5
    )
    second = submit(state, SubmitRequest("order-b", True, verification_b))
    assert second.status == "ACCEPTED" and second.committed
    assert len(state.accepted) == 2 and state.accepted[1].task_complete
    assert state.accepted[0].revision_after != state.accepted[1].revision
    return state, bound_a, bound_b


def test_keep_parent(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    fixture = prepare_repair_fixture(profile, tmp_path / "fixture")
    state, accepted_bound, accepted_report, _ = _accepted_state(
        fixture, tmp_path / "state-a"
    )
    accepted_bytes = accepted_bound.path.read_bytes()
    accepted_report_bytes = accepted_report.report.read_bytes()
    accepted_parent = state.parent_digest

    rejected_verification = _second_attempt(
        fixture, state, accepted_bound, accepted_report
    )
    rejected = submit(
        state,
        SubmitRequest(
            event_id="reject-b", submit=True, verification=rejected_verification
        ),
    )
    assert rejected.status == "REJECTED" and rejected.reason == "new_location"
    assert not rejected.committed and state.parent_digest == accepted_parent

    delivery = finalize(state, tmp_path / "delivery-a")

    assert delivery.status == "DELIVERED" and delivery.task_outcome == "PARTIAL"
    assert not delivery.recorded_success
    assert delivery.accepted_event_id == "accept-a"
    assert delivery.gds_sha256 == accepted_bound.sha256
    assert delivery.gds_sha256 == sha256(accepted_bytes).hexdigest()
    assert delivery.gds_path is not None
    assert Path(delivery.gds_path).read_bytes() == accepted_bytes
    assert delivery.report_sha256 == accepted_report.report_sha256
    assert delivery.report_path is not None
    assert Path(delivery.report_path).read_bytes() == accepted_report_bytes
    assert [
        (item.event_id, item.status, item.reason) for item in delivery.failures
    ] == [("reject-b", "REJECTED", "new_location")]
    assert delivery.accepted is not None
    assert delivery.accepted.candidate_digest == accepted_bound.sha256

    _write_report(tmp_path / "fixture-env" / "current.lyrdb", INITIAL_ROWS)
    profile_data = json.loads(profile.read_bytes())
    profile_data["budget"]["max_drc"] = 2
    profile.write_text(json.dumps(profile_data))
    fixture_b = prepare_repair_fixture(profile, tmp_path / "fixture-2")
    state_b, bound_b, report_b, verification_b = _accepted_state(
        fixture_b, tmp_path / "state-b"
    )
    before = state_b.draft.revision
    draft_b = state_b.revise(
        EditOperation(kind="apply", move=Move(role="right_route", dx=1)), event_id="edit-exhaust",
    )
    assert draft_b.revision != before and draft_b.origin.target.target_id == "t-b"
    candidate_b = round_trip(
        _layout_with(fixture_b, {**bound_b.layout.objects, "right_b": draft_b.geometry.right}),
        fixture_b.out / "exhaust-b.gds",
    )
    request = Charge(
        "drc", fixture_b.task.run_id, fixture_b.task.task_id,
        fixture_b.task.revision, 1, "exhaust-b", "exhaust-b",
        candidate_b.sha256, batch_id=fixture_b.task.batch_id,
    )
    with pytest.raises(BudgetExhausted) as exhausted:
        reserve(fixture_b.ledger, request)
    assert fixture_b.ledger.events[-1].state == "denied"
    assert fixture_b.ledger.balance("drc").charged == 2
    assert candidate_b.sha256 != verification_b.candidate_digest
    exhausted_verification = Verification(
        status="UNVERIFIED", reason=f"drc budget exhausted: {exhausted.value}",
        parent_digest=state_b.parent_digest, revision=draft_b.revision,
        candidate_digest=candidate_b.sha256, candidate_path=str(candidate_b.path),
        action_sha256=step_action(_step(fixture_b, "t-b"), draft_b).sha256,
    )
    exhausted_receipt = submit(
        state_b,
        SubmitRequest(
            event_id="exhaust-b", submit=True, verification=exhausted_verification
        ),
    )
    assert exhausted_receipt.status == "UNVERIFIED"
    assert state_b.parent_digest == state_b.accepted[0].parent_after
    delivery_b = finalize(state_b, tmp_path / "delivery-b")
    assert delivery_b.status == "DELIVERED" and not delivery_b.recorded_success
    assert delivery_b.task_outcome == "PARTIAL"
    assert delivery_b.failures[0].revision == draft_b.revision
    assert delivery_b.failures[0].candidate_digest == candidate_b.sha256
    assert delivery_b.report_path is not None
    assert Path(delivery_b.report_path).read_bytes() == report_b.report.read_bytes()
    assert delivery_b.gds_path is not None
    assert Path(delivery_b.gds_path).read_bytes() == bound_b.path.read_bytes()
    assert [item.status for item in delivery_b.failures] == ["UNVERIFIED"]
    assert delivery_b.failures[0].event_id == "exhaust-b"
    assert "budget exhausted" in delivery_b.failures[0].reason


def test_corrupt_final(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    fixture = prepare_repair_fixture(profile, tmp_path / "fixture")
    state, bound_a, bound_b = _two_accepted_state(fixture, tmp_path / "state-a")
    original_bytes = fixture.bound.path.read_bytes()
    earlier_bytes = bound_a.path.read_bytes()
    completed = finalize(state, tmp_path / "completed")
    assert completed.status == "DELIVERED" and completed.recorded_success
    assert completed.task_outcome == "REPAIRED" and completed.accepted_event_id == "order-b"
    assert completed.gds_path is not None and completed.report_path is not None
    database = rdb.ReportDatabase("completed")
    database.load(completed.report_path)
    assert database.num_items() == 0
    assert Path(completed.gds_path).read_bytes() == bound_b.path.read_bytes()
    clean = LayoutState(
        tmp_path / "state-clean",
        mode="repair",
        policy=state.policy,
        draft=state.draft,
        original=Original(
            gds_path=completed.gds_path,
            gds_sha256=bound_b.sha256,
            report_path=completed.report_path,
            report_sha256=completed.report_sha256,
            needs_repair=False,
        ),
    )
    clean_delivery: Delivery = finalize(clean, tmp_path / "delivery-clean")
    assert clean_delivery.status == "NO_REPAIR_NEEDED"
    assert clean_delivery.task_outcome == "NO_REPAIR_NEEDED"
    assert not clean_delivery.recorded_success
    assert clean_delivery.accepted_event_id is None and clean_delivery.accepted is None
    assert clean_delivery.gds_path is not None
    assert Path(clean_delivery.gds_path).read_bytes() == bound_b.path.read_bytes()
    assert clean_delivery.report_sha256 == completed.report_sha256
    assert clean_delivery.failures == ()

    bound_b.path.write_bytes(b"corrupted accepted bytes")

    corrupt = finalize(state, tmp_path / "delivery-corrupt")

    assert corrupt.status == "INVALID" and corrupt.task_outcome == "INVALID"
    assert not corrupt.recorded_success
    assert corrupt.gds_path is None and corrupt.gds_sha256 is None
    assert corrupt.accepted_event_id == "order-b"
    assert "accepted artifact invalid" in corrupt.reason
    assert not (tmp_path / "delivery-corrupt" / "final" / "layout.gds").exists()
    assert bound_a.path.read_bytes() == earlier_bytes
    assert fixture.bound.path.read_bytes() == original_bytes

    _write_report(tmp_path / "fixture-env" / "current.lyrdb", INITIAL_ROWS)
    report_fixture = prepare_repair_fixture(profile, tmp_path / "report-fixture")
    report_state, report_bound, report_ev, _ = _accepted_state(
        report_fixture, tmp_path / "state-r", tag="accept-r"
    )
    assert report_bound.path.read_bytes() == earlier_bytes
    report_ev.report.write_bytes(b"corrupted report")
    corrupt_report = finalize(report_state, tmp_path / "delivery-r")
    assert corrupt_report.status == "INVALID"
    assert corrupt_report.accepted_event_id == "accept-r"
    assert "accepted report invalid" in corrupt_report.reason
    assert not (tmp_path / "delivery-r" / "final" / "layout.gds").exists()

    policy = Policy(
        "target_strict",
        targets=tuple(item.location for item in fixture.targets),
        assigned=(fixture.targets[0].location,),
    )
    exploration = LayoutState(
        tmp_path / "state-exp",
        mode="exploration",
        policy=policy,
        draft=draft_for(fixture, "t-a", xor_limit_dbu2=1000),
        original=Original(
            gds_path=str(fixture.bound.path),
            gds_sha256=fixture.bound.sha256,
            report_path=str(fixture.evidence.report),
            report_sha256=fixture.evidence.report_sha256,
            needs_repair=True,
        ),
    )
    with pytest.raises(ValueError, match="repair state"):
        finalize(exploration, tmp_path / "delivery-exp")
    draft = draft_for(fixture, "t-a", xor_limit_dbu2=1000)
    plain = LayoutState(
        tmp_path / "state-plain",
        mode="repair",
        policy=policy,
        draft=draft,
        original=Original(
            gds_path=str(fixture.bound.path),
            gds_sha256=fixture.bound.sha256,
            report_path=str(fixture.evidence.report),
            report_sha256=fixture.evidence.report_sha256,
            needs_repair=True,
        ),
    )
    original_delivery = finalize(plain, tmp_path / "delivery-original")
    assert original_delivery.status == "ORIGINAL"
    assert original_delivery.task_outcome == "NOT_ACCEPTED"
    assert not original_delivery.recorded_success
    assert original_delivery.accepted_event_id is None and original_delivery.accepted is None
    assert original_delivery.gds_path is not None
    assert Path(original_delivery.gds_path).read_bytes() == original_bytes
    assert original_delivery.gds_sha256 == fixture.bound.sha256

    for needs_repair in (False, True):
        missing = LayoutState(
            tmp_path / f"missing-{needs_repair}", mode="repair", policy=policy,
            draft=draft, original=replace(
                plain.original, needs_repair=needs_repair, report_path=None, report_sha256=None,
            ),
        )
        output = tmp_path / f"delivery-missing-{needs_repair}"
        missing_delivery = finalize(missing, output)
        assert missing_delivery.status == "INVALID"
        assert "original report binding" in missing_delivery.reason
        assert not missing_delivery.recorded_success
        assert not (output / "final" / "layout.gds").exists()


def test_keep_parent_refuses_first_revision_for_second_candidate(tmp_path: Path) -> None:
    fixture = prepare_repair_fixture(_profile(tmp_path), tmp_path / "fixture")
    state, bound, report, _ = _accepted_state(fixture, tmp_path / "state")
    old_revision = state.draft.revision
    second = _second_attempt(fixture, state, bound, report)
    assert second.revision != old_revision
    stale = replace(second, revision=old_revision)
    refusal = submit(state, SubmitRequest("borrowed-revision", True, stale))
    assert refusal.status == "REJECTED" and refusal.reason == "draft edited after verification"
    delivery = finalize(state, tmp_path / "result")
    assert delivery.gds_sha256 == bound.sha256 and delivery.report_sha256 == report.report_sha256
    assert delivery.failures[0].revision == old_revision
    assert not delivery.recorded_success and delivery.task_outcome == "PARTIAL"


@pytest.mark.parametrize("exhausted", [False, True])
def test_partial_or_exhausted_delivery_is_never_success(
    tmp_path: Path, exhausted: bool
) -> None:
    profile = _profile(tmp_path)
    if exhausted:
        profile_data = json.loads(profile.read_bytes())
        profile_data["budget"]["max_drc"] = 2
        profile.write_text(json.dumps(profile_data))
    fixture = prepare_repair_fixture(profile, tmp_path / "fixture")
    state, bound, report, _ = _accepted_state(fixture, tmp_path / "state")
    if exhausted:
        before = state.draft.revision
        draft = state.revise(
            EditOperation(kind="apply", move=Move(role="right_route", dx=1)),
            event_id="edit-exhaust",
        )
        assert draft.revision != before and draft.origin.target.target_id == "t-b"
        candidate = round_trip(
            _layout_with(fixture, {**bound.layout.objects, "right_b": draft.geometry.right}),
            fixture.out / "exhaust-b.gds",
        )
        request = Charge(
            "drc", fixture.task.run_id, fixture.task.task_id,
            fixture.task.revision, 1, "exhaust-b", "exhaust-b",
            candidate.sha256, batch_id=fixture.task.batch_id,
        )
        with pytest.raises(BudgetExhausted) as denied:
            reserve(fixture.ledger, request)
        proof = Verification(
            status="UNVERIFIED", reason=f"drc budget exhausted: {denied.value}",
            parent_digest=state.parent_digest, revision=draft.revision,
            candidate_digest=candidate.sha256, candidate_path=str(candidate.path),
            action_sha256=step_action(_step(fixture, "t-b"), draft).sha256,
        )
        receipt = submit(state, SubmitRequest("exhaust-b", True, proof))
        assert receipt.status == "UNVERIFIED"
        assert [item.status for item in state.failures] == ["UNVERIFIED"]
    else:
        proof = _second_attempt(fixture, state, bound, report)
        receipt = submit(state, SubmitRequest("reject-b", True, proof))
        assert receipt.status == "REJECTED" and receipt.reason == "new_location"
        assert [item.status for item in state.failures] == ["REJECTED"]

    delivery = finalize(state, tmp_path / "delivery")

    assert delivery.status == "DELIVERED"
    assert delivery.task_outcome == "PARTIAL" and delivery.recorded_success is False
    assert not hasattr(delivery, "outcome")
    assert delivery.accepted_event_id == "accept-a"
    assert delivery.gds_sha256 == bound.sha256
    assert delivery.report_sha256 == report.report_sha256
    assert delivery.gds_path is not None and delivery.report_path is not None
    assert Path(delivery.gds_path).read_bytes() == bound.path.read_bytes()
    assert Path(delivery.report_path).read_bytes() == report.report.read_bytes()
