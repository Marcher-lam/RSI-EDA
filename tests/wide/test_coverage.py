"""Deterministic, synthetic W09/W10 envelopes. No tool or Actor execution."""
import json
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from rsi_eda.actor.session import Message, Request
from rsi_eda.gates.g1 import Admission, GoalResult, Status
from rsi_eda.runtime.binding import ActionRecord
from rsi_eda.runtime.budget import Charge
from rsi_eda.wide.admission import Step
from rsi_eda.wide.allocation import BatchPlan, Funds
from rsi_eda.wide.coverage import summarize_batch
from rsi_eda.wide.workers import TaskArchive
from .test_admission import cases


def seal(path: Path, data: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, default=str, sort_keys=True).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def stage(task: str, revision: int, status: Status = "ADMITTED", attempt: int = 0,
          targets: tuple[str, ...] = ("gap",), reason: str = "") -> Step:
    label = f"{task}-{revision}"
    charge = Charge("drc", "controlled", task, revision, attempt, f"{label}-{attempt}", "initial")
    sig = sha256(label.encode()).hexdigest()
    goals = tuple(GoalResult(t, "violation", ("site",) if not reason else (),
                             int(not reason), reason) for t in targets)
    result = Admission(status, reason, charge.event_id, sig, sig, goals)
    return Step(revision, attempt, revision - 1 if revision else None, "", (), sig, sig,
                Funds(generation=int(not attempt), initial=1), result, (charge,))


def _success(root: Path, initial: Charge, extra: dict[str, Any], source: dict[str, Any],
             artifacts: dict[str, str]) -> Charge:
    parent = initial.input_digest
    assert parent
    action = dict(parent=parent, number=1, role="edge", kind="translate_x", delta=4)
    name = "candidate-1-" + parent
    gds, report = root / name / "layout.gds", root / name / "report.json"
    digest = seal(gds, {"controlled": initial.task_id})
    charge = replace(initial, purpose=name, input_digest=digest, event_id=initial.event_id + "/trial")
    report_id = seal(report, dict(scope="full", charge=asdict(charge), exit_code=0, markers=[], rules=[dict(name="gap")],
                                  gds=digest, after_sha256=digest))
    body = json.dumps(action, sort_keys=True)
    act = ActionRecord(parent, sha256(body.encode()).hexdigest(), body)
    target = dict(rule="gap", key="old")
    policy = dict(strategy="target_strict", targets=[target], assigned=None)
    source["ready"]["parent"] = dict(policy=policy, report=dict(gds_sha256=parent, report_sha256=parent))
    verification = dict(status="VERIFIED", reason="", parent_digest=parent, parent_gds_sha256=parent,
                        parent_report_sha256=parent, candidate_digest=digest, candidate_path=str(gds),
                        report_path=str(report), report_sha256=report_id, verification_id=report_id,
                        action_sha256=act.sha256, revision=act.revision, hard_status="PASSED",
                        parent_facts=[dict(target, multiplicity=1)], candidate_facts=[])
    path = report.with_name("verification.json")
    artifacts[str(path)] = seal(path, dict(action=asdict(act), verification=verification, policy=policy))
    artifacts.update({str(gds): digest, str(report): report_id})
    candidate = dict(gds=str(gds), gds_sha256=digest, report=str(report), report_sha256=report_id,
                     charge=asdict(charge), markers=[])
    verdict = dict(decision="ADVANCE", reason="target_removed", strategy="target_strict", task_complete=True,
                   delta=dict(removed=[dict(target, count=1)], added=[], retained=[]), removed=1, added=0,
                   retained=0, residual=[], target_status=[[target, 0]], assigned_status=[[target, 0]])
    extra.update(candidate=candidate, action=action, verification=verification, verdict=verdict)
    return charge


def archived(root: Path, plan: BatchPlan, index: int, steps: tuple[Step, ...],
             family: str = "shared", status: str = "STOPPED", **extra: Any) -> TaskArchive:
    pick = plan.selected[index]
    task = pick.seed.task_id
    folder = root / task
    batch = plan.policy.batch_id
    steps = tuple(replace(s, charges=tuple(replace(c, batch_id=batch, input_digest=s.input_digest)
                                             for c in s.charges)) for s in steps)
    last = steps[-1]
    origin = steps[0].charges[0]
    admission = folder / f"admission-v{last.revision}-t{last.attempt_id}.json"
    values = [asdict(s) for s in steps]
    source: dict[str, Any] = dict(plan=asdict(plan), slot=dict(pick=asdict(pick), binding=dict(charge=asdict(origin))), steps=values)
    if last.result.status == "ADMITTED":
        source["ready"] = dict(sample=dict(placement=dict(family_id=family)))
    calls = [c for s in steps for c in s.charges]
    archive = folder / "worker/archive.json"
    artifacts: dict[str, str] = {}
    if status == "SIMULATED_PASS":
        calls.append(_success(archive.parent, calls[-1], extra, source, artifacts))
    if status == "STOPPED":
        message = Message(role="user", content=json.dumps(dict(mode="wide", task_id=task, parent=last.input_digest)))
        request = Request(frozen="fixture", phase="act", messages=(message,))
        api = replace(calls[-1], resource="api", purpose="wide-act", event_id=task + "/act",
                      input_digest=request.digest)
        calls.append(api)
        extra["decision"] = dict(outcome="ANSWERED", state="completed", event_id=api.event_id, frozen=request.frozen,
                                 response=json.dumps({"stop": "done"}), decision=dict(kind="stop", reason="done"),
                                 request=dict(digest=request.digest, phase="act", messages=[asdict(message)]))
    if "events" in extra:
        calls.extend(replace(Charge(**e["request"]), batch_id=batch)
                     for e in extra.pop("events") if e["request"]["resource"] != "drc")
    events = [dict(state=state, request=asdict(c)) for c in calls
              for state in ("reserved", "charged", "started", "completed")]
    data: dict[str, Any] = dict(mode="wide", task_id=task, status=status, accepted=False,
                commit=plan.previous.commit, snapshot=plan.previous.snapshot_digest, steps=values,
                artifacts={str(admission): seal(admission, source)}, events=events,
                spent=dict(Counter(c.resource for c in calls)))
    if status == "SIMULATED_PASS":
        events_path = Path(extra["candidate"]["report"]).with_name("events.json")
        artifacts[str(events_path)] = seal(events_path, events[-4:])
    data["artifacts"].update(artifacts)
    data.update(extra)
    return TaskArchive(task, status, archive, seal(archive, data))


def pair(root: Path) -> tuple[BatchPlan, tuple[TaskArchive, ...]]:
    plan, _, _ = cases(root)
    a, b = (p.seed.task_id for p in plan.selected)
    return plan, (archived(root, plan, 0, (stage(a, 0),)),
                  archived(root, plan, 1, (stage(b, 0, "REJECTED", reason="wrong_site"),
                                           stage(b, 1, "UNVERIFIED", reason="timeout"),
                                           stage(b, 1, attempt=1))))


def test_wide_rate_denominators(tmp_path: Path) -> None:
    plan, archives = pair(tmp_path)
    report = summarize_batch(plan, archives[::-1])
    assert report.first_admission == 0.5 and report.admission == 1
    assert [r.task_id for r in report.tasks] == ["w-000001", "w-000002"]
    assert (report.revisions, report.retries, report.unverified) == (1, 1, 1)
    assert report.tasks[1].spent["drc"] == 3
    assert report.tasks[1].steps[-1].charges[0].event_id == "w-000002-1-1"
    with pytest.raises(ValueError, match="task"):
        summarize_batch(plan, (archives[0], archives[0]))
    archives[0].path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        summarize_batch(plan, archives)


def test_wide_target_counts(tmp_path: Path) -> None:
    plan, _, _ = cases(tmp_path)
    a, b = (p.seed.task_id for p in plan.selected)
    one = archived(tmp_path, plan, 0, (stage(a, 0, targets=("p", "q")),))
    two = archived(tmp_path, plan, 1, (stage(b, 0, targets=("p",)),))
    report = summarize_batch(plan, (one, two))
    assert report.cells[0].tasks == (a,)
    assert report.cells[0].targets == ((a, "p"), (a, "q"))
    assert report.cells[0].families == ("shared",)
    assert report.independent_families == ("shared",)
    assert report.target_hit == report.coverage == 1
    assert report.reference_pass is None
    assert report.sent == report.signature_repeat == 0
    assert report.ambiguous == report.completed == 0
    retried = summarize_batch(*pair(tmp_path / "retry"))
    assert retried.target_hit == pytest.approx(2 / 3)
    assert retried.signature_repeat == 0


def test_same_cell_and_ambiguous(tmp_path: Path) -> None:
    plan, _, _ = cases(tmp_path)
    x, y = plan.selected
    plan = replace(plan, selected=(x, replace(y, cell=x.cell)))
    a, b = x.seed.task_id, y.seed.task_id
    second = archived(tmp_path, plan, 1, (stage(b, 0),))
    report = summarize_batch(plan, (archived(tmp_path, plan, 0, (stage(a, 0),)), second))
    assert report.cells[0].tasks == (a, b) and report.cells[0].families == ("shared",)
    assert report.coverage == 0.5 and report.cells[1].families == ()
    denied = stage(a, 0, "REJECTED", reason="ambiguous_position")
    changed = archived(tmp_path / "new", plan, 0, (denied,), status="NOT_ADMITTED")
    report = summarize_batch(plan, (changed, second))
    assert report.ambiguous == 1 and report.target_hit == 1 and report.admission == 0.5


@pytest.mark.parametrize("fault", ["foreign", "identity", "double_credit"])
def test_trace_integrity(tmp_path: Path, fault: str) -> None:
    plan, pair_records = pair(tmp_path)
    a, b = pair_records
    if fault == "double_credit":
        s = stage(a.task_id, 0, "REJECTED", targets=("p", "q"))
        bad = replace(s, result=replace(s.result, reason="double_credit: gap site"))
        denied = archived(tmp_path / "bad", plan, 0, (bad,), status="NOT_ADMITTED")
        report = summarize_batch(plan, (denied, b))
        assert report.ambiguous == 1 and report.target_hit == 0.5
        return
    data = json.loads(a.path.read_bytes())
    request = data["events"][0]["request"]
    if fault == "foreign":
        data["events"].append(dict(state="started", request=dict(
            request, task_id=b.task_id, purpose="candidate-1")))
    else:
        request["event_id"] = "unrelated"
    wrong = replace(a, digest=seal(a.path, data))
    with pytest.raises(ValueError, match="event"):
        summarize_batch(plan, (wrong, b))


def test_no_goals_still_counts_registered_target(tmp_path: Path) -> None:
    plan, (a, b) = pair(tmp_path)
    lost = stage(a.task_id, 0, "UNVERIFIED", targets=(), reason="timeout")
    row = archived(tmp_path / "lost", plan, 0, (lost,), status="NOT_ADMITTED")
    report = summarize_batch(plan, (row, b))
    assert report.cells[0].targets == ((a.task_id, plan.selected[0].cell.cell_id),)
    assert report.target_hit == 0.5


@pytest.mark.parametrize("fault", ["batch_id", "run_id", "dangling", "unordered", "missing_stop"])
def test_complete_worker_identity(tmp_path: Path, fault: str) -> None:
    plan, (a, b) = pair(tmp_path)
    row = json.loads(a.path.read_bytes())
    if fault == "missing_stop":
        row.pop("decision", None)
    elif fault == "dangling":
        row["events"] = [e for e in row["events"] if e["state"] != "completed"]
    elif fault == "unordered":
        row["events"].reverse()
    else:
        worker = dict(row["events"][0]["request"], resource="measure", event_id="survey", purpose="check")
        worker[fault] = "other"
        row["events"].extend(dict(state=s, request=worker) for s in ("reserved", "charged", "started", "completed"))
        row["spent"]["measure"] = 1
    with pytest.raises(ValueError, match="event|decision"):
        summarize_batch(plan, (replace(a, digest=seal(a.path, row)), b))


@pytest.mark.parametrize("fault", ["absent", "identity", "failed", "gds", "g2", "verification", "audit", "stale", "status", "id", "markers"])
def test_success_requires_completed_candidate(tmp_path: Path, fault: str) -> None:
    plan, (a, b) = pair(tmp_path)
    ok = archived(tmp_path, plan, 0, (stage(a.task_id, 0),), status="SIMULATED_PASS",
                  verdict=dict(task_complete=True))
    row = json.loads(ok.path.read_bytes())
    if fault == "absent":
        row["events"] = row["events"][:4]
        row["spent"] = {"drc": 1}
    elif fault == "markers":
        trial = row["candidate"]
        p = Path(trial["report"])
        trial["markers"] = ["(1,0;1,9) (3,9;3,0)"]
        digest = seal(p, dict(json.loads(p.read_bytes()), markers=trial["markers"]))
        trial["report_sha256"] = row["artifacts"][str(p)] = digest
        row["verification"].update(report_sha256=digest, verification_id=digest)
        p = p.with_name("verification.json")
        row["artifacts"][str(p)] = seal(p, dict(json.loads(p.read_bytes()), verification=row["verification"]))
    elif fault == "audit":
        Path(row["candidate"]["report"]).with_name("events.json").write_bytes(b"[]")
    elif fault == "stale":
        row["events"].extend(dict(state=e["state"], request=dict(e["request"], attempt_id=7, event_id="foreign"))
                             for e in row["events"][:4])
        row["spent"]["drc"] += 1
    elif fault in {"status", "id"}:
        row["verification"]["status" if fault == "status" else "verification_id"] = "altered"
        path = Path(row["candidate"]["report"]).with_name("verification.json")
        proof = json.loads(path.read_bytes())
        proof["verification"] = row["verification"]
        row["artifacts"][str(path)] = seal(path, proof)
    elif fault == "identity":
        row["candidate"]["charge"]["event_id"] = "other"
    elif fault == "failed":
        row["events"][-1]["state"] = "failed"
    elif fault == "gds":
        Path(row["candidate"]["gds"]).write_bytes(b"replaced")
    elif fault == "g2":
        row["verdict"]["decision"] = "REJECTED"
    else:
        row["verification"]["candidate_digest"] = "0" * 64
    with pytest.raises(ValueError, match="candidate|digest|verdict|event"):
        summarize_batch(plan, (replace(ok, digest=seal(ok.path, row)), b))


def test_reject_archives_from_different_runs(tmp_path: Path) -> None:
    plan, (a, b) = pair(tmp_path)
    first = stage(b.task_id, 0)
    foreign = replace(first, charges=(replace(first.charges[0], run_id="other"),))
    other = archived(tmp_path / "other", plan, 1, (foreign,))
    with pytest.raises(ValueError, match="run"):
        summarize_batch(plan, (a, other))
