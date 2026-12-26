"""Offline M13 contract. Only the external KLayout batch process is a stand-in."""

from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import klayout.db as db
import klayout.rdb as rdb

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g1 import (
    IncidentalObligation,
    Scenario,
    admit_initial,
)
from rsi_eda.physical.full_drc import DrcEvidence, check
from rsi_eda.physical.pair_gds import BoundGds, PairLayout, round_trip
from rsi_eda.physical.preflight import ProbeRecord, ProcessProfile, probe
from rsi_eda.runtime.budget import Charge, Ledger, reserve
from rsi_eda.synthetic.pair import Incidental, Target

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


def _target(
    target_id: str,
    *,
    window: Rect,
    interval: Interval,
    expect: str = "violation",
    min_count: int = 1,
    max_count: int = 1,
    allowed_incidental: tuple[Incidental, ...] = (),
) -> Target:
    return Target(
        target_id=target_id,
        rule="TEST.S.1",
        layer=71,
        datatype=3,
        window=window,
        interval=interval,
        min_count=min_count,
        max_count=max_count,
        tolerance_dbu=0,
        allowed_incidental=allowed_incidental,
        object_roles=("left_route", "right_route"),
        expect=expect,
    )


def _write_report(path: Path, rows: list[tuple[str, int, int, int, int]]) -> None:
    database = rdb.ReportDatabase("OFFLINE ONLY")
    database.top_cell_name = "PAIR"
    cell = database.create_cell("PAIR")
    rules = {name: database.create_category(name) for name in CATALOG}
    for rule, x1, x2, y0, y1 in rows:
        lhs = db.DEdge(x1 / 1000, y1 / 1000, x1 / 1000, y0 / 1000)
        rhs = db.DEdge(x2 / 1000, y0 / 1000, x2 / 1000, y1 / 1000)
        database.create_item(cell, rules[rule]).add_value(db.DEdgePair(lhs, rhs))
    database.save(str(path))


def _environment(base: Path) -> ProcessProfile:
    deck = base / "deck.lydrc"
    deck.write_bytes(b"offline deck\n")
    tool = base / "batch"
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
    return ProcessProfile(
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


def _evidence(
    base: Path, rows: list[tuple[str, int, int, int, int]], *, multiplicity: int = 1
) -> DrcEvidence:
    base.mkdir(mode=0o700)
    layout = PairLayout(
        "PAIR", 0.001, 71, 3,
        {"left_route": Rect(0, 0, 10, 12), "right_route": Rect(14, 2, 26, 14)},
    )
    gds = round_trip(layout, base / "layout.gds")
    raw = base / "current.lyrdb"
    _write_report(raw, rows)
    if multiplicity != 1:
        raw.write_text(raw.read_text().replace(
            "<multiplicity>1</multiplicity>", f"<multiplicity>{multiplicity}</multiplicity>"
        ))
    env = probe(_environment(base))
    ledger = Ledger("task", {"drc": 1}, seconds=30)
    permit = reserve(
        ledger, Charge("drc", "run", "pair", 1, 1, "initial", "initial", gds.sha256)
    )
    result = check(gds, env, base / "out", permit=permit)
    assert result.status == "VERIFIED", result.reason
    return result


TARGET_A = _target("t-a", window=Rect(10, 2, 14, 6), interval=Interval(2, 6))
TARGET_B = _target("t-b", window=Rect(10, 7, 14, 11), interval=Interval(7, 11))
CLEAN = _target(
    "t-clean",
    window=Rect(30, 2, 34, 6),
    interval=Interval(2, 6),
    expect="clean",
    min_count=0,
    max_count=0,
)
RETAIN = Incidental(
    rule="TEST.S.2", region=Rect(15, 1, 21, 7), min_count=1, max_count=1, must_clear=False
)
CLEAR = Incidental(
    rule="TEST.S.2", region=Rect(15, 6, 21, 12), min_count=1, max_count=1, must_clear=True
)
ROWS = [
    ("TEST.S.1", 10, 14, 2, 6),
    ("TEST.S.1", 10, 14, 7, 11),
    ("TEST.S.2", 16, 20, 2, 6),
    ("TEST.S.2", 16, 20, 7, 11),
]


def test_allowed_extra(tmp_path: Path) -> None:
    target_a = _target(
        "t-a",
        window=Rect(10, 2, 14, 6),
        interval=Interval(2, 6),
        allowed_incidental=(RETAIN, CLEAR),
    )
    case = Scenario(targets=(target_a, TARGET_B, CLEAN))
    initial = _evidence(tmp_path / "initial", ROWS)

    admission = admit_initial(case, initial)

    assert admission.status == "ADMITTED" and admission.reason == ""
    assert admission.verification_id == initial.verification_id
    assert admission.report_sha256 == initial.report_sha256
    assert admission.gds_sha256 == initial.gds.sha256
    assert [(g.target_id, g.expect, g.count) for g in admission.goals] == [
        ("t-a", "violation", 1),
        ("t-b", "violation", 1),
        ("t-clean", "clean", 0),
    ]
    assert admission.goals[0].marker_keys == ("((10, 2, 6), (14, 2, 6))",)
    assert admission.goals[1].marker_keys == ("((10, 7, 11), (14, 7, 11))",)
    assert admission.goals[2].marker_keys == ()
    assert admission.incidental == (
        IncidentalObligation(
            rule="TEST.S.2",
            region=Rect(15, 1, 21, 7),
            count=1,
            keys=("((16, 2, 6), (20, 2, 6))",),
            must_clear=False,
        ),
        IncidentalObligation(
            rule="TEST.S.2",
            region=Rect(15, 6, 21, 12),
            count=1,
            keys=("((16, 7, 11), (20, 7, 11))",),
            must_clear=True,
        ),
    )


def test_double_credit(tmp_path: Path) -> None:
    rows = [("TEST.S.1", 10, 14, 2, 6)]
    initial = _evidence(tmp_path / "shared", rows)
    same_window = _target("t-b", window=Rect(10, 2, 14, 6), interval=Interval(2, 6))

    shared = Scenario(targets=(TARGET_A, same_window))
    admission = admit_initial(shared, initial)
    assert admission.status == "REJECTED"
    assert admission.reason == "double_credit: TEST.S.1 ((10, 2, 6), (14, 2, 6))"

    grouped = Scenario(targets=(TARGET_A, same_window), groups=(("t-a", "t-b"),))
    refused = admit_initial(grouped, initial)
    assert refused.status == "REJECTED"
    assert refused.reason == admission.reason
    assert [goal.count for goal in refused.goals] == [1, 1]

    extras = [
        ("TEST.S.1", 10, 14, 2, 6),
        ("TEST.S.1", 10, 14, 7, 9),
        ("TEST.S.1", 10, 14, 9, 11),
    ]
    whitelist = Incidental(
        rule="TEST.S.1", region=Rect(10, 7, 14, 11), min_count=1, max_count=1, must_clear=True
    )
    over_target = _target(
        "t-a",
        window=Rect(10, 2, 14, 6),
        interval=Interval(2, 6),
        allowed_incidental=(whitelist,),
    )
    overflow = admit_initial(
        Scenario(targets=(over_target,)), _evidence(tmp_path / "overflow", extras)
    )
    assert overflow.status == "REJECTED"
    assert overflow.reason == "incidental_out_of_whitelist: TEST.S.1 count 2 outside [1, 1]"

    listed = admit_initial(
        Scenario(targets=(TARGET_A,)),
        _evidence(
            tmp_path / "unlisted",
            [("TEST.S.1", 10, 14, 2, 6), ("TEST.S.2", 16, 20, 2, 6)],
        ),
    )
    assert listed.status == "REJECTED"
    assert listed.reason == "incidental: unlisted marker TEST.S.2 ((16, 2, 6), (20, 2, 6))"

    dirty_clean = admit_initial(
        Scenario(targets=(CLEAN,)),
        _evidence(tmp_path / "clean", [("TEST.S.1", 30, 34, 2, 6)]),
    )
    assert dirty_clean.status == "REJECTED"
    assert dirty_clean.reason == "t-clean: unexpected_marker"

    base = _evidence(tmp_path / "ambiguous", rows)
    assert base.markers is not None
    source = base.markers[0]
    ambiguous_roles = replace(
        base,
        markers=(
            replace(
                source,
                role_pairs=(
                    ("left_route", "right_route"),
                    ("left_route", "other_route"),
                ),
            ),
        ),
    )
    roles = admit_initial(Scenario(targets=(TARGET_A,)), ambiguous_roles)
    assert roles.status == "REJECTED"
    assert roles.reason == "t-a: ambiguous_roles"

    decoy = replace(source, key="decoy", role_pairs=())
    position = admit_initial(
        Scenario(targets=(TARGET_A,)), replace(base, markers=(source, decoy))
    )
    assert position.status == "REJECTED"
    assert position.reason == "t-a: ambiguous_position"

    missing = admit_initial(
        Scenario(targets=(TARGET_A,)),
        replace(base, markers=None, reason="missing regular report"),
    )
    assert missing.status == "UNVERIFIED"
    assert missing.reason == "missing complete report: missing regular report"
    assert missing.verification_id == base.verification_id
    assert missing.gds_sha256 == base.gds.sha256

    narrowed = probe(replace(base.env.profile, scope="window"))
    scoped = admit_initial(Scenario(targets=(TARGET_A,)), replace(base, env=narrowed))
    assert scoped.status == "UNVERIFIED"
    assert scoped.reason == "scope insufficient"

    base.report.unlink()
    unreadable = admit_initial(Scenario(targets=(TARGET_A,)), base)
    assert unreadable.status == "UNVERIFIED"
    assert unreadable.reason == "missing complete report: report file"

    tampered_base = _evidence(tmp_path / "tampered", rows)
    tampered_base.report.write_bytes(tampered_base.report.read_bytes() + b"x")
    tampered = admit_initial(Scenario(targets=(TARGET_A,)), tampered_base)
    assert tampered.status == "UNVERIFIED"
    assert tampered.reason == "missing complete report: report digest mismatch"

    uncovered = admit_initial(
        Scenario(targets=(TARGET_A,)),
        replace(_evidence(tmp_path / "covered", rows), categories=("TEST.S.2",)),
    )
    assert uncovered.status == "UNVERIFIED"
    assert uncovered.reason == "rule not covered: TEST.S.1"


def test_clean_side_counts_every_occurrence(tmp_path: Path) -> None:
    initial = _evidence(tmp_path / "dirty", [("TEST.S.1", 30, 34, 2, 6)], multiplicity=3)
    assert initial.markers is not None and initial.markers[0].multiplicity == 3
    decision = admit_initial(Scenario(targets=(CLEAN,)), initial)
    assert decision.status == "REJECTED" and decision.reason == "t-clean: unexpected_marker"
    assert decision.goals[0].count == 3


def test_clean_contract_must_allow_zero(tmp_path: Path) -> None:
    initial = _evidence(tmp_path / "clean", [])
    assert admit_initial(Scenario(targets=(CLEAN,)), initial).status == "ADMITTED"
    contradictory = replace(CLEAN, min_count=1, max_count=1)
    decision = admit_initial(Scenario(targets=(contradictory,)), initial)
    assert decision.status == "REJECTED" and "invalid count bounds" in decision.reason


def test_group_uses_disjoint_locations_and_retains_multiplicity(tmp_path: Path) -> None:
    initial = _evidence(tmp_path / "group", ROWS[:2], multiplicity=2)
    targets = tuple(replace(t, min_count=2, max_count=2) for t in (TARGET_A, TARGET_B))
    result = admit_initial(Scenario(targets=targets, groups=(("t-a", "t-b"),)), initial)
    assert result.status == "ADMITTED"
    a, b = result.goals
    assert a.count == b.count == 2
    assert a.marker_keys == ("((10, 2, 6), (14, 2, 6))",) * 2
    assert b.marker_keys == ("((10, 7, 11), (14, 7, 11))",) * 2


def test_clean_side_needs_an_identified_readable_input(tmp_path: Path) -> None:
    case = Scenario(targets=(CLEAN,))
    initial = _evidence(tmp_path / "source", [])
    assert admit_initial(case, initial).status == "ADMITTED"
    unidentified = admit_initial(case, replace(initial, verification_id=""))
    assert unidentified.status == "UNVERIFIED" and "verification id" in unidentified.reason


def test_changed_gds_is_not_evidence_of_a_clean_side(tmp_path: Path) -> None:
    case = Scenario(targets=(CLEAN,))
    initial = _evidence(tmp_path / "source", [])
    initial.gds.path.write_bytes(initial.gds.path.read_bytes() + b"changed")
    mismatch = admit_initial(case, initial)
    assert mismatch.status == "UNVERIFIED" and "GDS" in mismatch.reason


def test_missing_cached_marker_cannot_turn_a_dirty_report_clean(tmp_path: Path) -> None:
    initial = _evidence(tmp_path / "dirty", [("TEST.S.1", 30, 34, 2, 6)])
    assert initial.markers
    result = admit_initial(Scenario(targets=(CLEAN,)), replace(initial, markers=()))
    assert result.status == "UNVERIFIED" and "report" in result.reason


def test_clean_side_requires_rule_coverage_on_its_own_layer(tmp_path: Path) -> None:
    initial = _evidence(tmp_path / "empty", [])
    for target in (replace(CLEAN, layer=72), replace(CLEAN, datatype=4)):
        result = admit_initial(Scenario(targets=(target,)), initial)
        assert result.status == "UNVERIFIED" and "coverage" in result.reason


def test_report_cannot_be_moved_to_another_run(tmp_path: Path) -> None:
    dirty = _evidence(tmp_path / "dirty", [("TEST.S.1", 30, 34, 2, 6)])
    clean = _evidence(tmp_path / "clean", [])
    borrowed = replace(dirty, markers=(), report=clean.report, report_sha256=clean.report_sha256)
    decision = admit_initial(Scenario(targets=(CLEAN,)), borrowed)
    assert decision.status == "UNVERIFIED" and "report" in decision.reason


def test_a_lost_row_is_not_a_missing_target(tmp_path: Path) -> None:
    initial = _evidence(tmp_path / "a", ROWS[:1])
    result = admit_initial(Scenario(targets=(TARGET_A,)), replace(initial, markers=()))
    assert result.status == "UNVERIFIED" and "report" in result.reason


def test_cached_position_must_match_the_original_row(tmp_path: Path) -> None:
    initial = _evidence(tmp_path / "a", ROWS[:1])
    assert initial.markers
    moved = replace(initial.markers[0], bounds=TARGET_B.window, projection=TARGET_B.interval,
                    key="((10, 7, 11), (14, 7, 11))")
    result = admit_initial(Scenario(targets=(TARGET_B,)), replace(initial, markers=(moved,)))
    assert result.status == "UNVERIFIED" and "report" in result.reason


def test_rehashed_gds_still_must_match_the_checked_input(tmp_path: Path) -> None:
    initial = _evidence(tmp_path / "source", [])
    path = initial.gds.path
    path.write_bytes(path.read_bytes() + b"changed")
    assert isinstance(initial.gds, BoundGds)
    rehashed = replace(initial.gds, sha256=sha256(path.read_bytes()).hexdigest())
    result = admit_initial(Scenario(targets=(CLEAN,)), replace(initial, gds=rehashed))
    assert result.status == "UNVERIFIED" and "GDS" in result.reason


def test_checked_deck_must_still_match_the_registered_digest(tmp_path: Path) -> None:
    initial = _evidence(tmp_path / "source", [])
    checked = initial.directory / "deck.lydrc"
    checked.chmod(0o600)
    checked.write_bytes(b"different deck")
    result = admit_initial(Scenario(targets=(CLEAN,)), initial)
    assert result.status == "UNVERIFIED" and "deck" in result.reason
