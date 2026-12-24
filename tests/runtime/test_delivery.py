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
    ActionRecord,
    Candidate,
    EvidenceSet,
    Verification,
    bind,
)
from rsi_eda.runtime.budget import BudgetExhausted, Charge, Ledger, reserve
from rsi_eda.runtime.commit import LayoutState, Original, SubmitRequest, submit
from rsi_eda.runtime.delivery import Delivery, finalize
from rsi_eda.runtime.draft import Move
from rsi_eda.runtime.history import EditOperation, revise as revise_state
from rsi_eda.synthetic.repair_fixture import (
    RepairBound,
    RepairChecks,
    RepairFixture,
    RepairLayout,
    draft_for,
    inspect_layout,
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
    ledger = Ledger(f"M17-{tag}", {"drc": 2}, seconds=30)
    permit = reserve(
        ledger,
        Charge(
            "drc", fixture.task.run_id, fixture.task.task_id,
            fixture.task.revision, 2, tag, tag, bound.sha256,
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


def _verification(
    fixture: RepairFixture,
    revision: str,
    bound: RepairBound,
    report: DrcEvidence,
    checks: RepairChecks,
    parent_report: DrcEvidence,
    parent_gds_sha: str,
    parent_digest: str,
    inputs: str,
) -> Verification:
    action = ActionRecord(
        parent_digest=parent_digest, revision=revision, inputs=inputs
    )
    candidate = Candidate(
        parent_digest=parent_digest, revision=revision, action=action, gds=bound
    )
    evidence = EvidenceSet(
        parent_digest=parent_digest,
        parent_gds_sha256=parent_gds_sha,
        parent_report=parent_report,
        report=report,
        hard_checks=checks,
        catalog=fixture.catalog,
    )
    verification = bind(candidate, evidence)
    assert verification.status == "VERIFIED"
    return verification


def _accepted_state(
    fixture: RepairFixture, root: Path, *, tag: str = "accept-a"
) -> tuple[LayoutState, RepairBound, DrcEvidence, Verification]:
    draft = draft_for(fixture, "t-a", xor_limit_dbu2=1000)
    draft = revise_state(
        draft, EditOperation(kind="apply", move=Move(role="right_route", dx=5))
    )
    layout = _layout_with(fixture, {"right_a": draft.geometry.right})
    bound, report, checks = _check_layout(
        fixture, layout, [("TEST.S.1", 10, 14, 22, 26)], tag
    )
    verification = _verification(
        fixture, draft.revision, bound, report, checks,
        fixture.evidence, fixture.bound.sha256, fixture.parent_digest,
        json.dumps({"dx": 5}),
    )
    original = Original(
        gds_path=str(fixture.bound.path),
        gds_sha256=fixture.bound.sha256,
        report_path=str(fixture.evidence.report),
        report_sha256=fixture.evidence.report_sha256,
        needs_repair=True,
    )
    policy = Policy(
        "target_strict",
        targets=tuple(item.location for item in fixture.targets),
        assigned=(fixture.targets[0].location,),
    )
    state = LayoutState(
        root, mode="repair", policy=policy, draft=draft, original=original
    )
    receipt = submit(
        state, SubmitRequest(event_id=tag, submit=True, verification=verification)
    )
    assert receipt.status == "ACCEPTED"
    return state, bound, report, verification


def _second_attempt(
    fixture: RepairFixture, state: LayoutState, parent_bound: RepairBound,
    parent_report: DrcEvidence,
) -> Verification:
    draft_b = draft_for(
        fixture, "t-b", xor_limit_dbu2=1000, parent_digest=state.parent_digest
    )
    draft_b = revise_state(
        draft_b, EditOperation(kind="apply", move=Move(role="right_route", dx=1))
    )
    layout = _layout_with(
        fixture,
        {"right_a": parent_bound.layout.objects["right_a"],
         "right_b": draft_b.geometry.right},
    )
    bound, report, checks = _check_layout(
        fixture, layout, [("TEST.S.1", 10, 15, 22, 26)], "reject-b",
        parent_digest=state.parent_digest,
    )
    return _verification(
        fixture, state.draft.revision, bound, report, checks,
        parent_report, parent_bound.sha256, state.parent_digest,
        json.dumps({"dx": 1}),
    )


def _two_accepted_state(
    fixture: RepairFixture, root: Path
) -> tuple[LayoutState, RepairBound, RepairBound]:
    draft = draft_for(fixture, "t-a", xor_limit_dbu2=1000)
    draft = revise_state(
        draft, EditOperation(kind="apply", move=Move(role="right_route", dx=5))
    )
    layout = _layout_with(fixture, {"right_a": draft.geometry.right})
    bound_a, report_a, checks_a = _check_layout(
        fixture, layout, [("TEST.S.1", 10, 14, 22, 26)], "order-a"
    )
    verification_a = _verification(
        fixture, draft.revision, bound_a, report_a, checks_a,
        fixture.evidence, fixture.bound.sha256, fixture.parent_digest,
        json.dumps({"dx": 5}),
    )
    original = Original(
        gds_path=str(fixture.bound.path),
        gds_sha256=fixture.bound.sha256,
        report_path=str(fixture.evidence.report),
        report_sha256=fixture.evidence.report_sha256,
        needs_repair=True,
    )
    policy = Policy("block_progress", targets=())
    state = LayoutState(
        root, mode="repair", policy=policy, draft=draft, original=original
    )
    first = submit(
        state, SubmitRequest(event_id="order-a", submit=True, verification=verification_a)
    )
    assert first.status == "ACCEPTED" and first.committed
    draft_b = draft_for(
        fixture, "t-b", xor_limit_dbu2=1000, parent_digest=state.parent_digest
    )
    draft_b = revise_state(
        draft_b, EditOperation(kind="apply", move=Move(role="right_route", dx=5))
    )
    layout_b = _layout_with(
        fixture,
        {"right_a": bound_a.layout.objects["right_a"],
         "right_b": draft_b.geometry.right},
    )
    bound_b, report_b, checks_b = _check_layout(
        fixture, layout_b, [], "order-b", parent_digest=state.parent_digest
    )
    verification_b = _verification(
        fixture, state.draft.revision, bound_b, report_b, checks_b,
        report_a, bound_a.sha256, state.parent_digest, json.dumps({"dx": 5}),
    )
    second = submit(
        state, SubmitRequest(event_id="order-b", submit=True, verification=verification_b)
    )
    assert second.status == "ACCEPTED" and second.committed
    assert len(state.accepted) == 2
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

    assert delivery.status == "DELIVERED" and delivery.outcome == "REPAIRED"
    assert delivery.recorded_success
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
    fixture_b = prepare_repair_fixture(profile, tmp_path / "fixture-2")
    state_b, bound_b, report_b, verification_b = _accepted_state(
        fixture_b, tmp_path / "state-b"
    )
    ledger = Ledger("M17-budget", {"drc": 0}, seconds=30)
    with pytest.raises(BudgetExhausted) as exhausted:
        reserve(
            ledger,
            Charge(
                "drc", fixture_b.task.run_id, fixture_b.task.task_id,
                fixture_b.task.revision, 3, "exhaust-b", "exhaust-b",
                bound_b.sha256,
            ),
        )
    exhausted_verification = replace(
        verification_b,
        status="UNVERIFIED",
        reason=f"drc budget exhausted: {exhausted.value}",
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
    assert delivery_b.status == "DELIVERED" and delivery_b.recorded_success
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
    bound_b.path.write_bytes(b"corrupted accepted bytes")

    corrupt = finalize(state, tmp_path / "delivery-corrupt")

    assert corrupt.status == "INVALID" and corrupt.outcome == "INVALID"
    assert not corrupt.recorded_success
    assert corrupt.gds_path is None and corrupt.gds_sha256 is None
    assert corrupt.accepted_event_id == "order-b"
    assert "accepted artifact invalid" in corrupt.reason
    assert not (tmp_path / "delivery-corrupt" / "final" / "layout.gds").exists()
    assert bound_a.path.read_bytes() == earlier_bytes
    assert fixture.bound.path.read_bytes() == original_bytes

    report_state, report_bound, report_ev, _ = _accepted_state(
        fixture, tmp_path / "state-r", tag="accept-r"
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
    assert original_delivery.outcome == "NOT_ACCEPTED"
    assert not original_delivery.recorded_success
    assert original_delivery.accepted_event_id is None and original_delivery.accepted is None
    assert original_delivery.gds_path is not None
    assert Path(original_delivery.gds_path).read_bytes() == original_bytes
    assert original_delivery.gds_sha256 == fixture.bound.sha256

    clean = LayoutState(
        tmp_path / "state-clean",
        mode="repair",
        policy=policy,
        draft=draft,
        original=Original(
            gds_path=str(fixture.bound.path),
            gds_sha256=fixture.bound.sha256,
            report_path=str(fixture.evidence.report),
            report_sha256=fixture.evidence.report_sha256,
            needs_repair=False,
        ),
    )
    clean_delivery: Delivery = finalize(clean, tmp_path / "delivery-clean")
    assert clean_delivery.status == "NO_REPAIR_NEEDED"
    assert clean_delivery.outcome == "NO_REPAIR_NEEDED"
    assert not clean_delivery.recorded_success
    assert clean_delivery.accepted_event_id is None and clean_delivery.accepted is None
    assert clean_delivery.gds_path is not None
    assert Path(clean_delivery.gds_path).read_bytes() == original_bytes
    assert clean_delivery.report_sha256 == fixture.evidence.report_sha256
    assert clean_delivery.failures == ()
