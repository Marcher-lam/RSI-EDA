"""M18 contract: offline replay of a sealed repair archive."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from rsi_eda.audit.replay import (
    record_admission,
    record_budget,
    record_scene,
    replay,
    signature_digest,
)
from rsi_eda.gates.g2 import Policy
from rsi_eda.gates.target import Marker as TargetMarker
from rsi_eda.runtime.binding import Candidate, EvidenceSet
from rsi_eda.runtime.budget import Charge, Ledger, reserve
from rsi_eda.runtime.commit import LayoutState, Original, SubmitRequest, step_action, submit
from rsi_eda.runtime.draft import Move
from rsi_eda.runtime.history import EditOperation
from rsi_eda.synthetic.repair_fixture import draft_for, prepare_repair_fixture
from rsi_eda.synthetic.signature import GridPolicy

# mypy scans tests/runtime as a top-level module directory. Python's
# repository-root import also works when running this test file alone.
if TYPE_CHECKING:
    from test_delivery import INITIAL_ROWS, _check_layout, _layout_with, _profile, _step
else:
    from tests.runtime.test_delivery import INITIAL_ROWS, _check_layout, _layout_with, _profile, _step


def _build_archive(
    base: Path, *, complete: bool = False, extra_attempts: bool = False,
) -> tuple[Path, Path, Path]:
    base.mkdir(parents=True)
    fixture = prepare_repair_fixture(_profile(base), base / "fixture")
    steps = tuple(_step(fixture, target) for target in fixture.assignment)
    case = steps[0].case
    grid_policy = GridPolicy(rule_bundle="fixture", x_period=2, y_period=1)
    parent = fixture.evidence
    state = LayoutState(
        base / "archive", mode="repair",
        policy=Policy("target_strict", targets=tuple(item.location for item in steps),
                      assigned=(steps[0].location,)),
        draft=draft_for(fixture, fixture.assignment[0], xor_limit_dbu2=1000),
        original=Original(str(fixture.bound.path), fixture.bound.sha256,
                          str(parent.report), parent.report_sha256),
        metadata={"note": "m18"}, steps=steps,
    )
    record_scene(state, case, grid_policy)
    markers = tuple(
        TargetMarker(key=m.key, rule=m.rule, layer=m.layer, datatype=m.datatype,
                     role_pairs=m.role_pairs, bounds=m.bounds, projection=m.projection,
                     multiplicity=m.multiplicity)
        for m in parent.markers or ()
    )
    record_admission(state, "admission", fixture.scenario, markers, fixture.admission,
                     initial=fixture.evidence)
    offset = 0
    if extra_attempts:
        record_budget(state, "budget-initial", {"drc": 3}, fixture.initial_charges)
        offset = len(fixture.initial_charges)
    changes = {}
    output: list[Path] = []
    for number, step in enumerate(steps, 1):
        dx = 5 if number == 1 or complete else 1
        draft = state.revise(
            EditOperation(kind="apply", move=Move(role="right_route", dx=dx)),
            event_id=f"draft-{number}",
        )
        changes[step.roles[1]] = draft.geometry.right
        rows = INITIAL_ROWS[1:] if number == 1 else [("TEST.S.1", 10, 15, 22, 26)]
        if number == 2 and complete:
            rows = []
        bound, report, checks = _check_layout(
            fixture, _layout_with(fixture, changes), rows, f"candidate-{number}",
            parent_digest=state.parent_digest,
        )
        proof = state.verify(
            Candidate(state.parent_digest, draft.revision, step_action(step, draft), bound),
            EvidenceSet(state.parent_digest, parent.gds.sha256, parent, report, checks,
                        fixture.catalog),
        )
        assert proof.issued
        output.append(report.report)
        if number == 1:
            if extra_attempts:
                changed = base / "replaced.gds"
                changed.write_bytes(bound.path.read_bytes() + b"x")
                bad = replace(proof, candidate_path=str(changed))
                assert submit(state, SubmitRequest("changed", True, bad)).status == "INVALID"
            first = submit(state, SubmitRequest("accept-1", True, proof))
            assert first.status == "ACCEPTED"
            if extra_attempts:
                assert submit(state, SubmitRequest("accept-1", True, proof)) == first
                assert submit(state, SubmitRequest("old", True, proof)).reason == "stale parent"
            parent = report
        elif complete:
            assert submit(state, SubmitRequest("accept-2", True, proof)).committed
        else:
            second = submit(state, SubmitRequest("reject-1", True, proof))
            assert second.status == "REJECTED" and second.reason == "new_location"

    ledger = Ledger("program", {"program": 1}, seconds=30)
    program = reserve(ledger, Charge("program", fixture.task.run_id, fixture.task.task_id,
                                     fixture.task.revision, 1, "e2", "e2", batch_id=fixture.task.batch_id))
    program.cancel("done")
    record_budget(state, "budget", {"drc": 3, "program": 1},
                  fixture.ledger.events[offset:] + ledger.events)
    assert signature_digest(case, grid_policy) == record_signature(state)
    return state.root, output[0], output[1]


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

    assert result.ok and result.reason == "" and result.evidence_complete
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

    archive_b, report_a, report_b = _build_archive(tmp_path / "report-swap")
    report_a_bytes = report_a.read_bytes()
    report_b_bytes = report_b.read_bytes()
    report_a.write_bytes(report_b_bytes)
    report_b.write_bytes(report_a_bytes)
    swapped = replay(archive_b)
    assert not swapped.ok
    first_verification = json.loads((archive_b / "events" / "0004.json").read_bytes())
    assert first_verification["kind"] == "verify"
    assert swapped.first_error_event == first_verification["event_id"]
    assert swapped.first_error_index == 3 and "artifact digest mismatch" in swapped.reason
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


@pytest.mark.parametrize("fault,position", [
    ("before", 3), ("two_faults", 3), ("geometry", 3), ("name", 3),
    ("relabel", 5), ("submit_digest", 5), ("duplicate_submit", 6),
    ("state_schema", 10), ("scene_case", 1), ("boolean_seq", 1),
    ("early_then_bad_state", 3), ("unknown_status", 5),
])
def test_alter_event_first_error(tmp_path: Path, fault: str, position: int) -> None:
    root, _, _ = _build_archive(tmp_path / "archive-test")
    leaf = (root / "events" / f"{position:04d}.json" if position < 10
            else root / "state.json")
    record = json.loads(leaf.read_bytes())
    expected = record.get("event_id", "state")
    if fault in ("before", "two_faults", "early_then_bad_state"):
        record["data"]["before_revision"] = "0" * 64
        if fault == "two_faults":
            _event_file(root, "reject-1").write_bytes(b"{")
        if fault == "early_then_bad_state":
            (root / "state.json").write_bytes(b"{")
    elif fault == "geometry":
        del record["data"]["geometry"]
    elif fault == "name":
        leaf = leaf.rename(leaf.with_name("0003-moved.json"))
    elif fault == "relabel":
        record["data"]["event_id"] = "unrelated"
    elif fault == "submit_digest":
        record["data"]["request_digest"] = "1" * 64
    elif fault == "unknown_status":
        record["data"]["verification"]["status"] = "other"
    elif fault == "duplicate_submit":
        record = json.loads(_event_file(root, "accept-1").read_bytes())
        record["seq"] = position
        expected = "accept-1"
    elif fault == "scene_case":
        record["data"]["case"]["task"]["run_id"] = "other"
    elif fault == "boolean_seq":
        record["seq"] = True
    else:
        record["schema"] = "wrong"
    leaf.write_text(json.dumps(record))
    result = replay(root)
    assert not result.ok
    assert result.first_error_index == position - 1
    assert result.first_error_event == expected


@pytest.mark.parametrize("fault", [
    "reorder", "purpose", "other_request", "omit_run", "time", "limit", "negative_time",
])
def test_alter_event_budget_lifecycle(tmp_path: Path, fault: str) -> None:
    root, _, _ = _build_archive(tmp_path / "fees")
    path = _event_file(root, "budget")
    budget = json.loads(path.read_bytes())
    rows = budget["data"]["charges"]
    if fault == "reorder":
        rows[2], rows[3] = rows[3], rows[2]
    elif fault == "purpose":
        rows[1]["purpose"] = "other"
    elif fault == "other_request":
        for row in rows[4:8]:
            row["event_id"] = "not-in-archive"
            if "request" in row:
                row["request"]["event_id"] = row["event_id"]
    elif fault == "time":
        rows[0]["timestamp"] = "2026-01-01T00:00:00"
    elif fault == "negative_time":
        rows[3]["elapsed_seconds"] = -1.0
    elif fault == "limit":
        budget["data"]["limits"]["drc"] = 12
        budget["recorded"]["balances"]["drc"]["limit"] = 12
    else:
        del rows[8:12]
        budget["recorded"]["balances"]["drc"].update(charged=2, started=2, completed=2)
    path.write_text(json.dumps(budget))
    result = replay(root)
    assert not result.ok and result.first_error_event == "budget"


@pytest.mark.parametrize("fault", [
    "staged", "container", "wrong_request", "input", "geometry", "parent_run", "command",
    "changed_task", "duplicate_id", "elapsed", "exit", "facts", "catalog", "target",
])
def test_alter_event_first_issued_run(tmp_path: Path, fault: str) -> None:
    root, _, _ = _build_archive(tmp_path / "physical")
    path = root / "events" / "0004.json"
    event = json.loads(path.read_bytes())
    data = event["data"]
    run = data["run"]
    proof = data["verification"]
    if fault == "staged":
        staged = Path(run["report_path"]).parent / "deck.lydrc"
        staged.chmod(0o600)
        staged.write_bytes(b"different deck")
    elif fault == "container":
        run["client_exit_code"] = 1
        run["container_id"] = "not-a-local-process"
    elif fault == "wrong_request":
        run["request"]["input_digest"] = data["parent_run"]["gds_sha256"]
    elif fault == "input":
        data["action_inputs"] = '{"dx":5}'
    elif fault == "geometry":
        Path(run["gds_path"]).write_bytes(Path(data["parent_gds"]).read_bytes())
    elif fault == "parent_run":
        data["parent_run"]["elapsed_seconds"] += 1.0
    elif fault == "command":
        run["command"][0] = data["command"][0] = "/other-tool"
    elif fault == "changed_task":
        run["request"]["task_id"] = "other"
    elif fault == "duplicate_id":
        run["verification_id"] = data["parent_run"]["verification_id"]
    elif fault == "elapsed":
        run["elapsed_seconds"] = -0.1
    elif fault == "exit":
        run["exit_code"] = 1
    elif fault == "facts":
        proof["candidate_facts"] = []
    elif fault == "catalog":
        run["profile"]["scope"] = "local"
    else:
        data["target_id"] = "t-b"
    path.write_text(json.dumps(event))
    result = replay(root)
    assert not result.ok and result.first_error_event == event["event_id"]
    assert result.first_error_index == 3


def test_alter_event_removed_rejection_binding(tmp_path: Path) -> None:
    root, _, _ = _build_archive(tmp_path / "missing")
    folder = root / "events"
    (folder / "0007.json").unlink()
    for seq in (8, 9):
        path = folder / f"{seq:04d}.json"
        event = json.loads(path.read_bytes())
        event["seq"] -= 1
        path.write_text(json.dumps(event))
        path.rename(folder / f"{seq - 1:04d}.json")
    state = json.loads((root / "state.json").read_bytes())
    state["events"] -= 1
    (root / "state.json").write_text(json.dumps(state))
    result = replay(root)
    assert not result.ok and result.first_error_event == "reject-1"
    assert result.first_error_index == 6 and "UNVERIFIED" in result.reason


@pytest.mark.parametrize("fault,where", [
    ("initial_binding", "admission"), ("fees", "budget"), ("summary", "admission"),
    ("timing", "budget"), ("failed_count", "budget"), ("receipt_type", "accept-1"),
    ("draft_sequence", "draft-1"), ("missing_identity", "scene"),
])
def test_alter_event_archived_identity(tmp_path: Path, fault: str, where: str) -> None:
    root, _, _ = _build_archive(tmp_path / "identity")
    fixture = root.parent / "fixture"
    path = _event_file(root, where)
    if fault == "initial_binding":
        path = fixture / "initial" / "binding.json"
    if fault == "fees":
        path = fixture / "initial" / "fees.json"
    if fault == "summary":
        path = fixture / "fixture.json"
    record = json.loads(path.read_bytes())
    if fault == "initial_binding":
        record["verification_id"] = "not-the-original-run"
    elif fault == "fees":
        record["events"][0]["request"]["input_digest"] = "1" * 64
    elif fault == "summary":
        record["assignment"].reverse()
    elif fault == "timing":
        record["data"]["charges"][3]["elapsed_seconds"] = 1_000_000
    elif fault == "failed_count":
        record["recorded"]["balances"]["drc"]["failed"] = False
    elif fault == "receipt_type":
        record["recorded"]["committed"] = 1
    elif fault == "draft_sequence":
        record["recorded"]["sequence"] = True
    else:
        del record["data"]["grid_policy"]
    path.write_text(json.dumps(record))
    result = replay(root)
    assert not result.ok and result.first_error_event == where

@pytest.mark.parametrize("complete", [False, True])
def test_recompute_split_ledger_and_old_grant(tmp_path: Path, complete: bool) -> None:
    root, _, _ = _build_archive(tmp_path / "split", complete=complete, extra_attempts=True)
    result = replay(root)
    assert result.ok and result.evidence_complete, result.reason
    assert result.submit_statuses == (
        "INVALID", "ACCEPTED", "REJECTED", "ACCEPTED" if complete else "REJECTED"
    )
    assert result.accepted == (2 if complete else 1)
    assert result.rejected == (2 if complete else 3)


@pytest.mark.parametrize("fault", ["foreign", "impossible", "nonmonotone", "invented"])
def test_alter_event_charge_owner_and_timing(tmp_path: Path, fault: str) -> None:
    root, _, _ = _build_archive(tmp_path / "clock")
    path = _event_file(root, "budget")
    budget = json.loads(path.read_bytes())
    rows = budget["data"]["charges"]
    if fault == "foreign":
        for row in rows[-2:]:
            row["request"]["run_id"] = "other"
    elif fault == "impossible":
        rows[6]["elapsed_seconds"] = 3600
    elif fault == "nonmonotone":
        rows[10]["elapsed_seconds"] = rows[11]["elapsed_seconds"] + 0.01
    else:
        for row in rows[-2:]:
            row["request"]["resource"] = row["resource"] = "unknown"
        budget["data"]["limits"]["unknown"] = 1
        budget["recorded"]["balances"]["unknown"] = budget["recorded"]["balances"]["program"]
    path.write_text(json.dumps(budget))
    result = replay(root)
    assert not result.ok and result.first_error_event == "budget"


@pytest.mark.parametrize("where", ["admission", "budget"])
def test_alter_event_evidence_precedes_decision(tmp_path: Path, where: str) -> None:
    root, _, _ = _build_archive(tmp_path / "order")
    path = _event_file(root, where)
    event = json.loads(path.read_bytes())
    if where == "admission":
        event["recorded"]["goals"][0]["count"] = True
    else:
        later = json.loads(_event_file(root, "reject-1").read_bytes())["timestamp"]
        event["data"]["charges"][11]["timestamp"] = later
    path.write_text(json.dumps(event))
    result = replay(root)
    assert not result.ok and result.first_error_event == where


@pytest.mark.parametrize("where", ["verify", "budget"])
@pytest.mark.parametrize("field", ["attempt_id", "revision"])
def test_alter_event_request_type(tmp_path: Path, where: str, field: str) -> None:
    root, _, _ = _build_archive(tmp_path / "typed")
    path = root / "events" / "0007.json" if where == "verify" else _event_file(root, where)
    event = json.loads(path.read_bytes())
    request = (event["data"]["run"]["request"] if where == "verify"
               else event["data"]["charges"][7]["request"])
    assert type(request[field]) is int
    request[field] = True if request[field] == 1 else float(request[field])
    path.write_text(json.dumps(event))
    result = replay(root)
    assert not result.ok and result.first_error_event == event["event_id"]
    assert result.first_error_index == event["seq"] - 1


def test_alter_event_split_budget_exceeds_registered_prefix(tmp_path: Path) -> None:
    root, _, _ = _build_archive(tmp_path / "over", extra_attempts=True)
    path = _event_file(root, "budget")
    event = json.loads(path.read_bytes())
    rows = event["data"]["charges"]
    assert rows[7]["state"] == "completed" and rows[8]["resource"] == "program"
    extra = dict(rows[7], event_id="too-late", elapsed_seconds=0.0, reason="",
                 request=dict(rows[7]["request"], event_id="too-late"))
    rows[8:8] = [dict(extra, state="reserved"), dict(extra, state="cancelled", reason="done")]
    path.write_text(json.dumps(event))
    result = replay(root)
    assert not result.ok and result.first_error_event == "budget"
    assert "exceed" in result.reason


@pytest.mark.parametrize("where", ["original", "reason"])
def test_alter_event_strict_physical_fields(tmp_path: Path, where: str) -> None:
    root, _, _ = _build_archive(tmp_path / "canonical")
    path = root / "manifest.json" if where == "original" else root / "events" / "0007.json"
    event = json.loads(path.read_bytes())
    if where == "original":
        assert event["original"]["needs_repair"] is True
        event["original"]["needs_repair"] = 1
    else:
        assert event["data"]["run"]["reason"] == ""
        event["data"]["run"]["reason"] = 0
    path.write_text(json.dumps(event))
    result = replay(root)
    assert not result.ok and not result.evidence_complete
    if where == "original":
        assert result.first_error_index is None and "invalid archive header" in result.reason
    else:
        assert result.first_error_index == 6 and result.first_error_event == event["event_id"]
