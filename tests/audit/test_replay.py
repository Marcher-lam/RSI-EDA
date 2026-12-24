"""M18 contract: offline replay of a sealed repair archive."""

import json
import subprocess
from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda.audit.replay import (
    record_admission,
    record_budget,
    record_scene,
    replay,
    signature_digest,
)
from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g1 import Scenario, admit_markers
from rsi_eda.gates.g2 import Policy
from rsi_eda.gates.locations import Location
from rsi_eda.gates.target import Marker as TargetMarker
from rsi_eda.runtime.binding import MarkerFact, Verification
from rsi_eda.runtime.budget import Charge, Ledger, reserve
from rsi_eda.runtime.commit import LayoutState, Original, SubmitRequest, submit
from rsi_eda.runtime.draft import Move
from rsi_eda.runtime.history import EditOperation, start
from rsi_eda.synthetic.pair import (
    Budget,
    Grant,
    Grid,
    PairCase,
    PairProfile,
    PairSpec,
    Target,
    Task,
    resolve,
)
from rsi_eda.synthetic.signature import GridPolicy

KEY = "((10, 2, 12), (14, 2, 12))"
LOC = Location("TEST.SPACE", KEY)


def _case() -> PairCase:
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
        max_dx=8,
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


def _verification(
    parent_digest: str,
    revision: str,
    candidate_path: Path,
    report_path: Path,
    parent_facts: tuple[MarkerFact, ...],
    candidate_facts: tuple[MarkerFact, ...],
) -> Verification:
    return Verification(
        status="VERIFIED",
        reason="",
        parent_digest=parent_digest,
        candidate_digest=sha256(candidate_path.read_bytes()).hexdigest(),
        revision=revision,
        action_sha256="a" * 64,
        verification_id="1" * 32,
        report_sha256=sha256(report_path.read_bytes()).hexdigest(),
        candidate_path=str(candidate_path),
        report_path=str(report_path),
        parent_facts=parent_facts,
        candidate_facts=candidate_facts,
        hard_status="PASSED",
    )


def _build_archive(base: Path) -> tuple[Path, Path, Path]:
    base.mkdir(parents=True)
    files = base / "files"
    files.mkdir()
    case = _case()
    grid_policy = GridPolicy(rule_bundle="fixture", x_period=2, y_period=1)
    original_gds = files / "original.gds"
    original_gds.write_bytes(b"original-gds")
    original_report = files / "original-report.lyrdb"
    original_report.write_bytes(b"original-report")
    original = Original(
        gds_path=str(original_gds),
        gds_sha256=sha256(original_gds.read_bytes()).hexdigest(),
        report_path=str(original_report),
        report_sha256=sha256(original_report.read_bytes()).hexdigest(),
        needs_repair=True,
    )
    draft = start(case, xor_limit_dbu2=1000)
    state = LayoutState(
        base / "archive",
        mode="repair",
        policy=Policy("target_strict", targets=(LOC,)),
        draft=draft,
        original=original,
        metadata={"note": "m18"},
    )
    record_scene(state, case, grid_policy)
    target = Target(
        target_id="spacing",
        rule="TEST.SPACE",
        layer=17,
        datatype=2,
        window=Rect(10, 2, 14, 12),
        interval=Interval(3, 11),
        min_count=1,
        max_count=1,
        tolerance_dbu=0,
        allowed_incidental=(),
        object_roles=("left_route", "right_route"),
        expect="violation",
    )
    scenario = Scenario(targets=(target,))
    marker = TargetMarker(
        key=KEY,
        rule="TEST.SPACE",
        layer=17,
        datatype=2,
        role_pairs=(("left_route", "right_route"),),
        bounds=Rect(10, 2, 14, 12),
        projection=Interval(2, 12),
        multiplicity=1,
    )
    admission = admit_markers(scenario, (marker,))
    record_admission(state, "admission", scenario, (marker,), admission)

    state.revise(
        EditOperation(kind="apply", move=Move(role="right_route", dx=5)),
        event_id="draft-1",
    )
    gds_a = files / "candidate-a.gds"
    gds_a.write_bytes(b"gds-a")
    report_a = files / "report-a.lyrdb"
    report_a.write_bytes(b"report-a")
    verification_a = _verification(
        state.parent_digest,
        state.draft.revision,
        gds_a,
        report_a,
        (MarkerFact("TEST.SPACE", KEY, 1),),
        (),
    )
    receipt_a = submit(
        state,
        SubmitRequest(event_id="accept-1", submit=True, verification=verification_a),
    )
    assert receipt_a.status == "ACCEPTED"

    state.revise(
        EditOperation(kind="apply", move=Move(role="right_route", dx=1)),
        event_id="draft-2",
    )
    gds_b = files / "candidate-b.gds"
    gds_b.write_bytes(b"gds-b")
    report_b = files / "report-b.lyrdb"
    report_b.write_bytes(b"report-b")
    verification_b = _verification(
        state.parent_digest,
        state.draft.revision,
        gds_b,
        report_b,
        (),
        (MarkerFact("TEST.SPACE", KEY, 1),),
    )
    receipt_b = submit(
        state,
        SubmitRequest(event_id="reject-1", submit=True, verification=verification_b),
    )
    assert receipt_b.status == "REJECTED" and receipt_b.reason == "new_location"

    ledger = Ledger("M18", {"drc": 2, "program": 1}, seconds=30)
    first = reserve(ledger, Charge("drc", "run", "task", 1, 1, "e1", "e1"))
    first.start(lambda _: None)
    first.complete()
    second = reserve(ledger, Charge("program", "run", "task", 1, 1, "e2", "e2"))
    second.cancel("done")
    record_budget(
        state, "budget", {"drc": 2, "program": 1}, ledger.events
    )
    assert signature_digest(case, grid_policy) == record_signature(state)
    return base / "archive", gds_a, report_a


def record_signature(state: LayoutState) -> str:
    for path in sorted((state.root / "events").glob("*.json")):
        record = json.loads(path.read_text())
        if record["kind"] == "scene":
            value = record["recorded"]["signature"]
            assert isinstance(value, str)
            return value
    raise AssertionError("missing scene event")


def _event_file(archive: Path, event_id: str) -> Path:
    for path in sorted((archive / "events").glob("*.json")):
        record = json.loads(path.read_text())
        if record["event_id"] == event_id:
            return path
    raise AssertionError(f"missing event {event_id}")


def test_recompute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive, _, _ = _build_archive(tmp_path / "first")
    state_doc = json.loads((archive / "state.json").read_text())

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("replay must not launch a physical tool")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    result = replay(archive)

    assert result.ok and result.reason == ""
    assert result.first_error_event is None and result.first_error_index is None
    assert result.parent_digest == state_doc["parent_digest"]
    assert result.revision == state_doc["revision"]
    assert result.accepted == 1
    assert state_doc["accepted"][0]["event_id"] == "accept-1"
    assert result.rejected == 1
    assert state_doc["failures"][0]["event_id"] == "reject-1"
    assert result.submit_statuses == ("ACCEPTED", "REJECTED")
    manifest = json.loads((archive / "manifest.json").read_text())
    assert manifest["metadata"] == {"note": "m18"}
    assert result.signature is not None
    assert result.signature == json.loads(
        _event_file(archive, "scene").read_text()
    )["recorded"]["signature"]


def test_alter_event(tmp_path: Path) -> None:
    archive, _, _ = _build_archive(tmp_path / "draft-tamper")
    before = json.loads((archive / "state.json").read_text())
    draft_event = _event_file(archive, "draft-1")
    record = json.loads(draft_event.read_text())
    record["data"]["operation"]["move"]["dx"] = 4
    draft_event.write_text(json.dumps(record))
    tampered = replay(archive)
    assert not tampered.ok
    assert tampered.first_error_event == "draft-1"
    assert "mismatch" in tampered.reason
    after = json.loads((archive / "state.json").read_text())
    assert after == before
    assert after["accepted"][0]["event_id"] == "accept-1"

    archive_b, gds_a, report_a = _build_archive(tmp_path / "report-swap")
    report_b = gds_a.parent / "report-b.lyrdb"
    report_a_bytes = report_a.read_bytes()
    report_b_bytes = report_b.read_bytes()
    report_a.write_bytes(report_b_bytes)
    report_b.write_bytes(report_a_bytes)
    swapped = replay(archive_b)
    assert not swapped.ok
    assert swapped.first_error_event == "accept-1"
    assert "expected 'INVALID'" in swapped.reason
    archive_g, _, _ = _build_archive(tmp_path / "terminal-tamper")
    state_doc = json.loads((archive_g / "state.json").read_text())
    state_doc["accepted"][0]["report_sha256"] = "f" * 64
    (archive_g / "state.json").write_text(json.dumps(state_doc))
    terminal = replay(archive_g)
    assert not terminal.ok
    assert terminal.first_error_event == "state"
    assert "accepted records" in terminal.reason

    archive_c, _, _ = _build_archive(tmp_path / "admission-tamper")
    admission_event = _event_file(archive_c, "admission")
    admission_record = json.loads(admission_event.read_text())
    admission_record["recorded"]["goals"][0]["count"] = 2
    admission_event.write_text(json.dumps(admission_record))
    admission_changed = replay(archive_c)
    assert not admission_changed.ok
    assert admission_changed.first_error_event == "admission"

    archive_d, _, _ = _build_archive(tmp_path / "budget-tamper")
    budget_event = _event_file(archive_d, "budget")
    budget_record = json.loads(budget_event.read_text())
    budget_record["recorded"]["balances"]["drc"]["completed"] = 0
    budget_event.write_text(json.dumps(budget_record))
    budget_changed = replay(archive_d)
    assert not budget_changed.ok
    assert budget_changed.first_error_event == "budget"

    archive_e, _, _ = _build_archive(tmp_path / "malformed")
    scene_file = _event_file(archive_e, "scene")
    scene_file.write_text("{not json")
    malformed = replay(archive_e)
    assert not malformed.ok
    assert "invalid archive events" in malformed.reason

    archive_f, _, _ = _build_archive(tmp_path / "gap")
    _event_file(archive_f, "draft-2").unlink()
    gap = replay(archive_f)
    assert not gap.ok
    assert "sequence gap" in gap.reason

