"""M20 contract: two-target four-object repair fixture."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import klayout.db as db
import klayout.rdb as rdb
import pytest

from rsi_eda.core.geometry import Rect
from rsi_eda.gates.g2 import Policy, judge
from rsi_eda.gates.locations import Location
from rsi_eda.physical.full_drc import DrcEvidence, check
from rsi_eda.runtime.binding import (
    ActionRecord,
    Candidate,
    EvidenceSet,
    Verification,
    bind,
)
from rsi_eda.runtime.budget import Balance, BudgetExhausted, Charge, Ledger, reserve
from rsi_eda.runtime.draft import Move
from rsi_eda.runtime.history import EditOperation, EditRejected
from rsi_eda.runtime.history import revise as revise_state
from rsi_eda.synthetic.repair_fixture import (
    RepairBound,
    RepairChecks,
    RepairFixture,
    RepairLayout,
    draft_for,
    inspect_layout,
    layout_digest,
    parse_repair_profile,
    prepare_repair_fixture,
    read_repair_gds,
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
KEY_A = "((10, 2, 6), (14, 2, 6))"
KEY_B = "((10, 22, 26), (14, 22, 26))"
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
        "config_version": "m20-fixture-v1",
        "attempt_id": 1,
        "task": {
            "run_id": "m20", "batch_id": "batch", "task_id": "fixture",
            "revision": 1, "family_id": "family", "root_seed": 20,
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
    path = tmp_path / "m20-profile.json"
    path.write_text(json.dumps(profile))
    return path


def _layout(fixture: RepairFixture, updates: dict[str, Rect]) -> RepairLayout:
    return RepairLayout(
        fixture.layout.top_cell,
        fixture.layout.dbu,
        fixture.layout.layer,
        fixture.layout.datatype,
        {**dict(fixture.layout.objects), **updates},
    )


def _evaluate(
    fixture: RepairFixture,
    layout: RepairLayout,
    rows: list[tuple[str, int, int, int, int]],
    tag: str,
    *,
    parent_digest: str | None = None,
) -> tuple[RepairBound, DrcEvidence, RepairChecks, Ledger]:
    env_root = fixture.out.parent / "fixture-env"
    _write_report(env_root / "current.lyrdb", rows)
    bound = round_trip(layout, fixture.out / f"{tag}.gds")
    ledger = Ledger(f"M20-{tag}", {"drc": 2}, seconds=30)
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
    return bound, report, checks, ledger


def _verify(
    fixture: RepairFixture,
    revision: str,
    bound: RepairBound,
    report: DrcEvidence,
    checks: RepairChecks,
    parent_report: DrcEvidence,
    parent_gds_sha: str,
    inputs: str,
    *,
    parent_digest: str | None = None,
) -> Verification:
    digest = fixture.parent_digest if parent_digest is None else parent_digest
    action = ActionRecord(
        parent_digest=digest, revision=revision, inputs=inputs
    )
    candidate = Candidate(
        parent_digest=digest,
        revision=revision,
        action=action,
        gds=bound,
    )
    evidence = EvidenceSet(
        parent_digest=digest,
        parent_gds_sha256=parent_gds_sha,
        parent_report=parent_report,
        report=report,
        hard_checks=checks,
        catalog=fixture.catalog,
    )
    return bind(candidate, evidence)


def test_two_targets(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    out = tmp_path / "fixture"
    fixture = prepare_repair_fixture(profile, out)

    assert fixture.registration == "M20-offline"
    assert fixture.config_version == "m20-fixture-v1"
    assert fixture.admission.status == "ADMITTED"
    assert [(goal.target_id, goal.count) for goal in fixture.admission.goals] == [
        ("t-a", 1), ("t-b", 1),
    ]
    assert [item.target_id for item in fixture.targets] == ["t-a", "t-b"]
    assert fixture.targets[0].location == Location("TEST.S.1", KEY_A)
    assert fixture.targets[1].location == Location("TEST.S.1", KEY_B)
    assert fixture.targets[0].window == Rect(10, 2, 14, 6)
    assert fixture.targets[1].window == Rect(10, 22, 14, 26)
    assert fixture.assignment == ("t-a", "t-b")
    assert fixture.initial_checks.status == "PASSED"
    assert dict(fixture.layout.objects) == {
        role: Rect(**rect) for role, rect in BASE_OBJECTS.items()
    }
    assert fixture.bound.sha256 == sha256((out / "initial" / "layout.gds").read_bytes()).hexdigest()
    assert (out / "initial" / "report.lyrdb").read_bytes() == fixture.evidence.report.read_bytes()
    assert fixture.initial_balance == Balance(
        limit=3, reserved=0, charged=1, started=1, completed=1, failed=0, not_started=0
    )
    assert len(fixture.initial_charges) == 4

    draft = draft_for(fixture, "t-a", xor_limit_dbu2=1000)
    draft = revise_state(
        draft, EditOperation(kind="apply", move=Move(role="right_route", dx=5))
    )
    assert draft.geometry.right == Rect(19, 2, 31, 14)
    candidate_layout = _layout(fixture, {"right_a": draft.geometry.right})
    bound, report, checks, ledger = _evaluate(
        fixture, candidate_layout, [("TEST.S.1", 10, 14, 22, 26)], "draft-a"
    )
    assert checks.status == "PASSED"
    assert ledger.balance("drc") == Balance(
        limit=2, reserved=0, charged=1, started=1, completed=1, failed=0, not_started=0
    )
    verification = _verify(
        fixture, draft.revision, bound, report, checks,
        fixture.evidence, fixture.bound.sha256, json.dumps({"dx": 5}),
    )
    assert verification.status == "VERIFIED"
    assert draft.permits(verification)
    loc_a, loc_b = (
        Location("TEST.S.1", KEY_A), Location("TEST.S.1", KEY_B)
    )
    policy = Policy("target_strict", targets=(loc_a, loc_b), assigned=(loc_a,))
    verdict = judge(verification, policy)
    assert verdict.decision == "ADVANCE" and verdict.reason == "target_removed"
    assert not verdict.task_complete
    assert verdict.residual == ((loc_b, 1),)
    assert verdict.target_status == ((loc_a, 0), (loc_b, 1))
    assert verdict.assigned_status == ((loc_a, 0),)
    assert verdict.delta is not None
    assert dict(verdict.delta.removed) == {loc_a: 1}
    assert dict(verdict.delta.retained) == {loc_b: 1}
    assert not verdict.delta.added
    assert [item.status for item in (checks.objects, checks.authorization,
                                     checks.protection, checks.reachability,
                                     checks.partitions, checks.no_shorts)] == [
        "PASSED"
    ] * 6

    with pytest.raises(FileExistsError):
        round_trip(fixture.layout, out / "initial" / "layout.gds")
    contact = inspect_layout(
        fixture.rules, fixture.parent_digest,
        _layout(fixture, {"right_a": Rect(9, 2, 21, 14)}),
    )
    assert contact.status == "REJECTED"
    assert contact.partitions.status == "REJECTED"
    assert contact.no_shorts.status == "REJECTED"
    detached_checks = inspect_layout(
        fixture.rules, fixture.parent_digest,
        _layout(fixture, {"right_a": Rect(22, 2, 34, 14)}),
    )
    assert detached_checks.reachability.status == "REJECTED"
    assert detached_checks.status == "REJECTED"
    unverified = inspect_layout(
        replace(fixture.rules, endpoints=()), fixture.parent_digest, fixture.layout
    )
    assert unverified.reachability.status == "UNVERIFIED"
    assert unverified.status == "UNVERIFIED"
    meta_checks = inspect_layout(
        fixture.rules, fixture.parent_digest,
        replace(fixture.layout, top_cell="OTHER"),
    )
    assert meta_checks.authorization.status == "REJECTED"
    assert meta_checks.reachability.status == "UNVERIFIED"
    bad_profile = tmp_path / "bad-profile.json"
    bad_profile.write_text(profile.read_text().replace('"M20-offline"', '"M09"'))
    with pytest.raises(ValueError, match="M20"):
        prepare_repair_fixture(bad_profile, tmp_path / "bad-fixture")


def test_second_rejected(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    out = tmp_path / "fixture"
    fixture = prepare_repair_fixture(profile, out)
    loc_a = fixture.targets[0].location
    loc_b = fixture.targets[1].location

    draft_a = draft_for(fixture, "t-a", xor_limit_dbu2=1000)
    draft_a = revise_state(
        draft_a, EditOperation(kind="apply", move=Move(role="right_route", dx=5))
    )
    parent_layout = _layout(fixture, {"right_a": draft_a.geometry.right})
    parent_digest = layout_digest(parent_layout)
    parent_bound, parent_report, parent_checks, parent_ledger = _evaluate(
        fixture, parent_layout, [("TEST.S.1", 10, 14, 22, 26)], "parent-a",
        parent_digest=parent_digest,
    )
    assert parent_checks.status == "PASSED"
    assert parent_ledger.balance("drc").charged == 1

    draft_b = draft_for(
        fixture, "t-b", xor_limit_dbu2=1000, parent_digest=parent_digest
    )
    draft_b = revise_state(
        draft_b, EditOperation(kind="apply", move=Move(role="right_route", dx=1))
    )
    assert draft_b.geometry.right == Rect(15, 22, 27, 34)
    candidate_layout = _layout(
        fixture,
        {"right_a": draft_a.geometry.right, "right_b": draft_b.geometry.right},
    )
    bound, report, checks, ledger = _evaluate(
        fixture, candidate_layout, [("TEST.S.1", 10, 15, 22, 26)], "second-b",
        parent_digest=parent_digest,
    )
    assert checks.status == "PASSED"
    assert ledger.balance("drc").charged == 1
    verification = _verify(
        fixture, draft_b.revision, bound, report, checks,
        parent_report, parent_bound.sha256, json.dumps({"dx": 1}),
        parent_digest=parent_digest,
    )
    assert verification.parent_digest == parent_digest
    assert verification.status == "VERIFIED"
    policy = Policy("target_strict", targets=(loc_a, loc_b), assigned=(loc_b,))
    verdict = judge(verification, policy)
    assert verdict.decision == "REJECTED" and verdict.reason == "new_location"
    assert not verdict.advance
    new_loc = Location("TEST.S.1", "((10, 22, 26), (15, 22, 26))")
    assert verdict.delta is not None
    assert dict(verdict.delta.added) == {new_loc: 1}
    assert dict(verdict.delta.removed) == {loc_b: 1}
    assert verdict.residual == ((new_loc, 1),)
    assert verdict.target_status == ((loc_a, 0), (loc_b, 0))

    untouched = draft_for(fixture, "t-b", xor_limit_dbu2=1000, parent_digest=parent_digest)
    assert untouched.accepted_digest == parent_digest and not untouched.permits(verification)
    with pytest.raises(EditRejected, match="only right_route") as caught_role:
        revise_state(
            untouched, EditOperation(kind="apply", move=Move(role="left_b", dx=1))
        )
    assert caught_role.value.state.revision == untouched.revision
    with pytest.raises(EditRejected, match="dx"):
        revise_state(
            untouched, EditOperation(kind="apply", move=Move(role="right_route", dx=20))
        )
    assert untouched.revision == draft_for(
        fixture, "t-b", xor_limit_dbu2=1000, parent_digest=parent_digest
    ).revision

    bad_layout = _layout(fixture, {"left_a": Rect(1, 0, 11, 12)})
    bad_checks = inspect_layout(fixture.rules, fixture.parent_digest, bad_layout)
    assert bad_checks.status == "REJECTED"
    assert bad_checks.authorization.status == "REJECTED"
    assert bad_checks.protection.status == "REJECTED"


def test_two_targets_require_connected_registered_nets(tmp_path: Path) -> None:
    fixture = prepare_repair_fixture(_profile(tmp_path), tmp_path / "fixture")
    rules = replace(
        fixture.rules, partitions=(("left_a", "left_b"), ("right_a",), ("right_b",))
    )
    checks = inspect_layout(rules, fixture.parent_digest, fixture.layout)
    assert checks.partitions.status == "REJECTED"
    assert checks.no_shorts.status == "PASSED"
    assert checks.status == "REJECTED"


@pytest.mark.parametrize("fault", ["shared", "extra", "fixed", "editable"])
def test_two_targets_cover_exactly_four_roles(tmp_path: Path, fault: str) -> None:
    path = _profile(tmp_path)
    profile = json.loads(path.read_bytes())
    if fault == "shared":
        profile["targets"][1]["object_roles"][0] = "left_a"
    elif fault == "extra":
        profile["layout"]["objects"]["spare"] = profile["layout"]["objects"]["left_a"]
    else:
        group = profile[f"{fault}_roles"]
        group.append(group[0])
    path.write_text(json.dumps(profile))
    out = tmp_path / "fixture"
    with pytest.raises(ValueError, match="four distinct roles|exactly two distinct"):
        prepare_repair_fixture(path, out)
    assert not out.exists()


@pytest.mark.parametrize("fault", ["catalog", "hard", "admission", "launch"])
def test_two_targets_archive_initial_fees_on_failure(tmp_path: Path, fault: str) -> None:
    path = _profile(tmp_path)
    data = json.loads(path.read_bytes())
    env = tmp_path / "fixture-env"
    if fault == "catalog":
        data["catalog"].append("OTHER")
    elif fault == "hard":
        data["partitions"] = [["left_a", "left_b"], ["right_a"], ["right_b"]]
    elif fault == "admission":
        _write_report(env / "current.lyrdb", INITIAL_ROWS[:1])
    else:
        (env / "current.lyrdb").unlink()
    path.write_text(json.dumps(data))
    out = tmp_path / "fixture"
    with pytest.raises(ValueError, match="catalog" if fault == "catalog" else "initial"):
        prepare_repair_fixture(path, out)
    assert not (out / "fixture.json").exists()
    fees = json.loads((out / "initial" / "fees.json").read_bytes())
    assert fees["balance"]["charged"] == 1 and fees["balance"]["reserved"] == 0
    assert [event["state"] for event in fees["events"]] == [
        "reserved", "charged", "started", "failed" if fault == "launch" else "completed"
    ]
    digest = sha256((out / "initial" / "layout.gds").read_bytes()).hexdigest()
    for event in fees["events"]:
        assert event["request"]["input_digest"] == digest
        assert event["request"]["batch_id"] == data["task"]["batch_id"]
        assert event["timestamp"] and event["elapsed_seconds"] >= 0


def test_second_rejected_when_initial_consumes_budget(tmp_path: Path) -> None:
    path = _profile(tmp_path)
    data = json.loads(path.read_bytes())
    data["assignment"].reverse()
    data["budget"] = {"max_drc": 1, "timeout_s": 50}
    path.write_text(json.dumps(data))
    fixture = prepare_repair_fixture(path, tmp_path / "fixture")
    assert fixture.assignment == ("t-b", "t-a")
    with pytest.raises(BudgetExhausted):
        reserve(fixture.ledger, Charge("drc", "m20", "fixture", 1, 1, "next", "draft"))
    assert fixture.ledger.balance("drc") == fixture.initial_balance
    assert fixture.ledger.events[:-1] == fixture.initial_charges
    assert fixture.ledger.events[-1].state == "denied"


def test_second_rejected_if_readback_moves_both_roles(tmp_path: Path) -> None:
    fixture = prepare_repair_fixture(_profile(tmp_path), tmp_path / "fixture")
    expected = _layout(fixture, {
        "right_a": Rect(19, 2, 31, 14), "right_b": Rect(15, 22, 27, 34)
    })
    mixed = replace(expected, objects={
        **expected.objects, "right_a": Rect(20, 2, 32, 14)
    })
    file = round_trip(mixed, tmp_path / "mixed.gds")
    assert read_repair_gds(file.path, mixed) == file
    with pytest.raises(ValueError, match="geometry mismatch"):
        read_repair_gds(file.path, expected)
    assert sha256(file.path.read_bytes()).hexdigest() == file.sha256


def test_two_targets_bind_drafts_to_registered_profile(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    fixture = prepare_repair_fixture(profile, tmp_path / "fixture")
    first = draft_for(fixture, "t-a", xor_limit_dbu2=1000)
    data = json.loads(profile.read_bytes())
    data["budget"]["timeout_s"] += 1
    profile.write_text(json.dumps(data))
    revised = prepare_repair_fixture(profile, tmp_path / "revised")
    changed = draft_for(revised, "t-a", xor_limit_dbu2=1000)
    assert first.revision != changed.revision
    assert changed.origin.profile.material_digest == revised.profile_sha256
    assert changed.origin.profile.budget.timeout_s == 31
    assert changed.origin.profile.budget.max_drc == revised.initial_balance.limit


def test_two_targets_recover_registration_without_running_tool(tmp_path: Path) -> None:
    path = _profile(tmp_path)
    out = tmp_path / "fixture"
    fixture = prepare_repair_fixture(path, out)
    (tmp_path / "fixture-env" / "batch").unlink()
    registration = parse_repair_profile((out / "profile.json").read_bytes())
    bound = read_repair_gds(out / "initial" / "layout.gds", registration.layout)
    assert bound == fixture.bound
    assert registration.rules == fixture.rules
    assert registration.assignment == fixture.assignment
    assert registration.preflight == fixture.preflight
    assert registration.catalog == fixture.catalog
    for target_id in registration.assignment:
        assert registration.case_for(target_id) == draft_for(
            fixture, target_id, xor_limit_dbu2=1000
        ).origin
    assert inspect_layout(registration.rules, fixture.parent_digest, bound.layout) == (
        fixture.initial_checks
    )
    with pytest.raises(ValueError, match="duplicate"):
        parse_repair_profile(b'{"task":1,"task":2}')


@pytest.mark.parametrize("fault", ["no_space", "wrong_pair"])
def test_two_targets_require_usable_draft_before_charging(tmp_path: Path, fault: str) -> None:
    path = _profile(tmp_path)
    profile = json.loads(path.read_bytes())
    if fault == "no_space":
        profile["bounds"]["x1"] = BASE_OBJECTS["right_b"]["x1"]
    else:
        first, second = profile["targets"]
        first["object_roles"], second["object_roles"] = (
            second["object_roles"], first["object_roles"]
        )
    path.write_text(json.dumps(profile))
    out = tmp_path / "fixture"
    with pytest.raises(ValueError, match="draft"):
        prepare_repair_fixture(path, out)
    assert not out.exists()
