"""Deterministic, synthetic W09/W10 envelopes. No tool or Actor execution."""
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from rsi_eda.gates.g1 import Admission, GoalResult, Status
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


def archived(root: Path, plan: BatchPlan, index: int, steps: tuple[Step, ...],
             family: str = "shared", status: str = "STOPPED", **extra: Any) -> TaskArchive:
    pick = plan.selected[index]
    task = pick.seed.task_id
    folder = root / task
    last = steps[-1]
    admission = folder / f"admission-v{last.revision}-t{last.attempt_id}.json"
    values = [asdict(s) for s in steps]
    source: dict[str, Any] = dict(plan=asdict(plan), slot=dict(pick=asdict(pick)), steps=values)
    if last.result.status == "ADMITTED":
        source["ready"] = dict(sample=dict(placement=dict(family_id=family)))
    events = [dict(state="charged", request=asdict(c)) for s in steps for c in s.charges]
    archive = folder / "worker/archive.json"
    data = dict(mode="wide", task_id=task, status=status, accepted=False,
                commit=plan.previous.commit, snapshot=plan.previous.snapshot_digest, steps=values,
                artifacts={str(admission): seal(admission, source)}, events=events,
                spent={"drc": len(events)})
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
