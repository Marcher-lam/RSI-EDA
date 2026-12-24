"""Offline M11 contract. Only the external KLayout batch process is a stand-in."""

import json
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import klayout.db as db
import klayout.rdb as rdb
import pytest

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.pair_checks import Endpoint, HardChecks, inspect_pair
from rsi_eda.physical.full_drc import DrcEvidence, check
from rsi_eda.physical.pair_gds import BoundGds, PairLayout, round_trip
from rsi_eda.physical.preflight import Preflight, ProbeRecord, ProcessProfile, probe
from rsi_eda.runtime.binding import (
    ActionRecord,
    Candidate,
    EvidenceSet,
    MarkerFact,
    Verification,
    bind,
)
from rsi_eda.runtime.budget import Charge, Ledger, reserve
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

CATALOG = ("TEST.S.1", "TEST.S.2")
_SCRIPT = """#!/bin/sh
set -eu
if [ "$1" = "-v" ]; then echo 'KLayout 0.30.14'; exit 0; fi
dir=$(dirname "$0")
for arg in "$@"; do
  case "$arg" in report_file=*) report="${arg#report_file=}" ;; esac
done
cp "$dir/current.lyrdb" "$report"
"""


def _case() -> PairCase:
    return resolve(
        PairSpec(
            task=Task(
                run_id="m11", batch_id="batch", task_id="pair",
                revision=1, family_id="family", root_seed=11,
            ),
            profile=PairProfile(
                cell_id="pair",
                template_version="pair-v1",
                sampler_version="declared-v1",
                source="synthetic",
                source_license="test",
                material_digest="a" * 64,
                grid=Grid(dbu_pm=1000, step=1, origin_x=0, origin_y=0, rounding="exact"),
                rule_bundle="fixture",
                top="PAIR",
                layer=71,
                datatype=3,
                rule="TEST.S.1",
                tolerance_dbu=0,
                grant=Grant(
                    owner="PAIR", definition="rect", layer=71, datatype=3,
                    action="translate_x", placements=("right_route",),
                ),
                partitions=("net1", "net2"),
                bounds=Rect(0, 0, 40, 20),
                max_dx=8,
                budget=Budget(max_actions=1, max_drc=3, timeout_s=30),
                allowed_incidental=(),
            ),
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
    )


def _report(path: Path, *, marked: bool) -> bytes:
    database = rdb.ReportDatabase("OFFLINE ONLY")
    database.top_cell_name = "PAIR"
    cell = database.create_cell("PAIR")
    rules = {name: database.create_category(name) for name in CATALOG}
    if marked:
        lhs = db.DEdge(0.010, 0.012, 0.010, 0.002)
        rhs = db.DEdge(0.014, 0.002, 0.014, 0.012)
        database.create_item(cell, rules["TEST.S.1"]).add_value(db.DEdgePair(lhs, rhs))
    database.save(str(path))
    return path.read_bytes()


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
        spacing_rules=frozenset({("TEST.S.1", 71, 3), ("TEST.S.2", 71, 3)}),
    )
    env = probe(
        ProcessProfile(
            observed=observed,
            approval_source="approval",
            permission_source="permission",
            klayout_path=str(tool),
            klayout_version="0.30.14",
            deck_sha256=digest,
            top_cell="PAIR",
            layer=71,
            datatype=3,
            dbu_nm=Decimal("1"),
            grid_dbu=1,
            grid_origin_dbu=(0, 0),
            spacing_rule="TEST.S.1",
            scope="full",
        )
    )
    return env, deck


def _check(gds: BoundGds, env: Preflight, root: Path, ledger: Ledger, name: str) -> DrcEvidence:
    permit = reserve(
        ledger, Charge("drc", "run", "pair", 1, 1, name, name, gds.sha256)
    )
    return check(gds, env, root / f"out-{name}", permit=permit)


def _endpoints() -> tuple[Endpoint, ...]:
    return tuple(
        Endpoint(role=role, x=x, y=y)
        for role, x in (("left_route", 5), ("right_route", 22))
        for y in (4, 8)
    )


def _coherent(
    root: Path,
) -> tuple[Candidate, EvidenceSet, DrcEvidence, DrcEvidence, HardChecks]:
    case = _case()
    env, _ = _environment(root)
    ledger = Ledger("task", {"drc": 4}, seconds=30)
    parent_layout = PairLayout(
        "PAIR", 0.001, 71, 3,
        {"left_route": case.initial.left, "right_route": case.initial.right},
    )
    parent_gds = round_trip(parent_layout, root / "parent.gds")
    (root / "current.lyrdb").write_bytes(_report(root / "marked.lyrdb", marked=True))
    parent_report = _check(parent_gds, env, root, ledger, "parent")
    candidate_layout = PairLayout(
        "PAIR", 0.001, 71, 3,
        {"left_route": case.initial.left, "right_route": Rect(19, 2, 31, 14)},
    )
    candidate_gds = round_trip(candidate_layout, root / "candidate.gds")
    (root / "current.lyrdb").write_bytes(_report(root / "clean.lyrdb", marked=False))
    report = _check(candidate_gds, env, root, ledger, "candidate")
    hard = inspect_pair(case, candidate_gds.layout, endpoints=_endpoints())
    action = ActionRecord(
        parent_digest=hard.parent_digest, revision="rev-1", inputs=json.dumps({"dx": 5})
    )
    candidate = Candidate(
        parent_digest=hard.parent_digest, revision="rev-1", action=action, gds=candidate_gds
    )
    evidence = EvidenceSet(
        parent_digest=hard.parent_digest,
        parent_gds_sha256=parent_gds.sha256,
        parent_report=parent_report,
        report=report,
        hard_checks=hard,
        catalog=CATALOG,
    )
    return candidate, evidence, parent_report, report, hard


def test_coherent(tmp_path: Path) -> None:
    candidate, evidence, parent_report, report, _ = _coherent(tmp_path)

    verification = bind(candidate, evidence)

    assert verification.status == "VERIFIED" and verification.reason == ""
    assert verification.parent_digest == candidate.parent_digest == evidence.parent_digest
    assert verification.candidate_digest == candidate.gds.sha256 == report.gds.sha256
    assert verification.revision == candidate.revision == candidate.action.revision
    assert verification.verification_id == report.verification_id
    assert verification.report_sha256 == report.report_sha256
    assert verification.candidate_path == str(candidate.gds.path)
    assert verification.report_path == str(report.report)
    assert verification.parent_verification_id == parent_report.verification_id
    assert verification.parent_report_sha256 == parent_report.report_sha256
    assert verification.parent_gds_sha256 == parent_report.gds.sha256
    assert verification.parent_facts == (
        MarkerFact("TEST.S.1", "((10, 2, 12), (14, 2, 12))", 1),
    )
    assert verification.candidate_facts == ()
    assert verification.hard_status == "PASSED"
    assert verification.verification_id is not None
    assert len(verification.verification_id) == 32
    assert verification.verification_id != verification.parent_verification_id
    assert verification.issued
    assert verification.catalog == CATALOG
    assert verification.deck_sha256 == report.env.actual.deck_sha256
    assert verification.parent_deck_sha256 == parent_report.env.actual.deck_sha256
    assert verification.hard_items is not None
    assert [name for name, _, _ in verification.hard_items] == [
        "objects", "authorization", "protection", "reachability", "partitions", "no_shorts",
    ]
    assert all(state == "PASSED" for _, state, _ in verification.hard_items)
    assert len(verification.hard_items) == 6
    assert verification.lock_digest == bind(candidate, evidence).lock_digest
    other_revision = replace(candidate, revision="rev-2", action=replace(candidate.action, revision="rev-2"))
    assert bind(other_revision, evidence).lock_digest != verification.lock_digest


@pytest.mark.parametrize(
    ("fault", "status", "reason"),
    [
        ("report_swapped", "INVALID", "different GDS"),
        ("report_tampered", "INVALID", "report changed"),
        ("report_missing", "UNVERIFIED", "missing candidate report"),
        ("report_file_missing", "UNVERIFIED", "missing candidate report file"),
        ("deck_changed", "INVALID", "deck changed"),
        ("deck_missing", "UNVERIFIED", "missing candidate deck"),
        ("gds_changed", "INVALID", "candidate GDS bytes changed"),
        ("gds_missing", "UNVERIFIED", "missing candidate GDS"),
        ("gds_replaced", "INVALID", "different GDS"),
        ("action_replaced", "INVALID", "action record"),
        ("script_changed", "INVALID", "script digest mismatch"),
        ("script_missing", "UNVERIFIED", "missing script"),
        ("script_invalid_digest", "INVALID", "invalid script digest"),
        ("synthetic_script", "INVALID", "synthetic sample"),
        ("empty_inputs", "INVALID", "missing construction inputs"),
        ("checks_missing", "UNVERIFIED", "missing hard checks"),
        ("checks_replaced", "INVALID", "another candidate"),
        ("checks_partial", "UNVERIFIED", "reachability"),
        ("checks_rejected", "VERIFIED", ""),
        ("scope", "UNVERIFIED", "scope"),
        ("catalog", "UNVERIFIED", "catalog"),
        ("parent_mismatch", "INVALID", "parent version"),
        ("parent_missing", "UNVERIFIED", "missing parent report"),
        ("parent_swapped", "INVALID", "parent report bound to different GDS"),
        ("parent_tampered", "INVALID", "parent report changed"),
        ("parent_scope", "UNVERIFIED", "parent scope"),
    ],
)
def test_mismatched(tmp_path: Path, fault: str, status: str, reason: str) -> None:
    candidate, evidence, parent_report, report, _ = _coherent(tmp_path)
    if fault == "report_swapped":
        evidence = replace(evidence, report=parent_report)
    elif fault == "report_tampered":
        report.report.write_bytes(report.report.read_bytes() + b"x")
    elif fault == "report_missing":
        evidence = replace(evidence, report=None)
    elif fault == "report_file_missing":
        report.report.unlink()
    elif fault == "deck_changed":
        deck = Path(report.env.actual.deck_path or "")
        deck.write_bytes(deck.read_bytes() + b"x")
    elif fault == "deck_missing":
        Path(report.env.actual.deck_path or "").unlink()
    elif fault == "gds_changed":
        candidate.gds.path.write_bytes(candidate.gds.path.read_bytes() + b"x")
    elif fault == "gds_missing":
        candidate.gds.path.unlink()
    elif fault == "gds_replaced":
        other = round_trip(
            PairLayout(
                "PAIR", 0.001, 71, 3,
                {"left_route": Rect(0, 0, 10, 12), "right_route": Rect(20, 2, 32, 14)},
            ),
            tmp_path / "other.gds",
        )
        candidate = replace(candidate, gds=other)
    elif fault == "action_replaced":
        candidate = replace(candidate, action=replace(candidate.action, revision="rev-2"))
    elif fault in (
        "script_changed", "script_missing", "script_invalid_digest",
        "synthetic_script", "empty_inputs",
    ):
        script = tmp_path / "action.sh"
        script.write_text("translate +5\n")
        digest = sha256(script.read_bytes()).hexdigest()
        if fault == "empty_inputs":
            action = ActionRecord(
                parent_digest=candidate.parent_digest,
                revision=candidate.revision,
                inputs=" ",
            )
        elif fault == "synthetic_script":
            action = ActionRecord(
                parent_digest=candidate.parent_digest,
                revision=candidate.revision,
                inputs="dx=5",
                script_path=str(script),
                script_sha256=digest,
            )
        elif fault == "script_invalid_digest":
            action = ActionRecord(
                parent_digest=candidate.parent_digest,
                revision=candidate.revision,
                inputs="",
                script_path=str(script),
                script_sha256="not-a-digest",
                kind="block",
            )
        else:
            action = ActionRecord(
                parent_digest=candidate.parent_digest,
                revision=candidate.revision,
                inputs="",
                script_path=None if fault == "script_missing" else str(script),
                script_sha256=digest,
                kind="block",
            )
            if fault == "script_changed":
                script.write_text("translate +6\n")
        candidate = replace(candidate, action=action)
    elif fault == "checks_missing":
        evidence = replace(evidence, hard_checks=None)
    elif fault == "checks_replaced":
        other_layout = PairLayout(
            "PAIR", 0.001, 71, 3,
            {"left_route": Rect(0, 0, 10, 12), "right_route": Rect(21, 2, 33, 14)},
        )
        other_hard = inspect_pair(_case(), other_layout, endpoints=_endpoints())
        evidence = replace(evidence, hard_checks=other_hard)
    elif fault == "checks_partial":
        layout = PairLayout(
            "PAIR", 0.001, 71, 3,
            {"left_route": _case().initial.left, "right_route": Rect(19, 2, 31, 14)},
        )
        partial = inspect_pair(_case(), layout, endpoints=None)
        evidence = replace(evidence, hard_checks=partial)
    elif fault == "checks_rejected":
        detached = _endpoints()[:-1] + (Endpoint(role="right_route", x=15, y=8),)
        layout = PairLayout(
            "PAIR", 0.001, 71, 3,
            {"left_route": _case().initial.left, "right_route": Rect(19, 2, 31, 14)},
        )
        rejected = inspect_pair(_case(), layout, endpoints=detached)
        assert rejected.status == "REJECTED"
        evidence = replace(evidence, hard_checks=rejected)
    elif fault == "scope":
        narrowed = probe(replace(report.env.profile, scope="window"))
        evidence = replace(evidence, report=replace(report, env=narrowed))
    elif fault == "catalog":
        evidence = replace(evidence, catalog=("TEST.S.1",))
    elif fault == "parent_mismatch":
        evidence = replace(evidence, parent_digest="f" * 64)
    elif fault == "parent_missing":
        evidence = replace(evidence, parent_report=None)
    elif fault == "parent_swapped":
        evidence = replace(evidence, parent_report=report)
    elif fault == "parent_tampered":
        parent_report.report.write_bytes(parent_report.report.read_bytes() + b"x")
    elif fault == "parent_scope":
        narrowed_parent = probe(replace(parent_report.env.profile, scope="window"))
        evidence = replace(
            evidence, parent_report=replace(parent_report, env=narrowed_parent)
        )

    verification = bind(candidate, evidence)

    assert verification.status == status, verification.reason
    assert reason in verification.reason
    if fault == "checks_rejected":
        assert verification.issued and verification.hard_status == "REJECTED"
        assert verification.hard_items is not None
        assert ("reachability", "REJECTED") in [
            (name, state) for name, state, _ in verification.hard_items
        ]
    else:
        assert not verification.issued
