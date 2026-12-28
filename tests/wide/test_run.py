"""W99 controlled recordings. No service, physical tool or real acceptance claim."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from rsi_eda.actor.session import Message, Request
from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g1 import Admission, GoalResult
from rsi_eda.gates.target import Marker
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.learn import ProposerDecision
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.settlement import SettlementPolicy
from rsi_eda.runtime.binding import ActionRecord
from rsi_eda.runtime.budget import Charge
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.admission import Step
from rsi_eda.wide.allocation import BatchPlan, Funds
from rsi_eda.wide.explore import CellProposals
from rsi_eda.wide.run import InitialRecord, RecordedTask, Recording, run_wide
from rsi_eda.wide.seeding import Slot, assign
from rsi_eda.wide.signature import Feature, Goal, Instance, Scene, scene_signature
from rsi_eda.wide.workers import TaskArchive, reserve_workers
from .test_coverage import seal
from .test_settlement import world


GRID = GridPolicy(rule_bundle="controlled", x_period=1, y_period=1)


def digest(batch: Recording) -> str:
    return sha256(json.dumps(asdict(batch), default=str, sort_keys=True).encode()).hexdigest()


def initial(plan: BatchPlan, index: int, revision: int) -> InitialRecord:
    pick = plan.selected[index]
    seed, = assign((Slot(index + 1, pick.seed.purpose, revision),), plan.policy.root,
                   plan.policy.sampler_version, plan.policy.batch_id).rows
    gap = 9 if index and not revision else 4
    def pad(role: str, x: int) -> Feature:
        path = (Instance(role, "shared"),) if index and role != "left" else ()
        return Feature(role, "via" if path else role, role, 1, 0,
                       ((x, 0), (x + 4, 0), (x + 4, 8), (x, 8)), path,
                       ("translate_x",) if role != "left" else (), role == "left")

    shapes: tuple[Feature, ...] = (pad("left", 0), pad("right", 4 + gap))
    if index:
        shapes += (pad("remote", 40 + gap),)
    goal = Goal(pick.cell.rule, ("left", "right"), Rect(3, 0, 10, 8), Interval(0, 8), layer=1, datatype=0)
    scene = Scene(GRID.rule_bundle, 1000, shapes, (goal,))
    location = f"[((4, 0), (4, 8)), (({4 + gap}, 0), ({4 + gap}, 8))]"
    marker = Marker(key=location, rule=pick.cell.rule, layer=1, datatype=0, role_pairs=(("left", "right"),),
                    bounds=Rect(4, 0, 4 + gap, 8), projection=Interval(0, 8), multiplicity=1)
    return InitialRecord(seed, scene, (marker,))


def events(charge: Charge) -> list[dict[str, Any]]:
    return [dict(request=asdict(charge), state=s) for s in ("reserved", "charged", "started", "completed")]


def recorded(root: Path, plan: BatchPlan, index: int, snapshot: str, fault: str = "") -> RecordedTask:
    pick = plan.selected[index]
    task, cell = pick.seed.task_id, pick.cell.cell_id
    folder = root / task
    steps: list[Step] = []
    ledger = []
    artifacts: dict[str, str] = {str(root / "proposal.json"): plan.archive}
    revisions = tuple(initial(plan, index, rev) for rev in range(index + 1))
    if fault == "same-location":
        revisions = tuple(replace(r, markers=(replace(r.markers[0], key="old"),)) for r in revisions)
    if fault == "window":
        revisions = tuple(replace(r, scene=replace(r.scene, bounds=Rect(0, 0, 12, 8))) for r in revisions)
    if fault == "remote-window":
        revisions = tuple(replace(r, scene=replace(r.scene, bounds=Rect(0, 0, 48, 8))) for r in revisions)
    if fault == "step":
        revisions = tuple(replace(r, scene=replace(r.scene, edit_step=3)) for r in revisions)
    if fault == "limit":
        revisions = tuple(replace(r, scene=replace(r.scene, max_actions=0)) for r in revisions)
    if fault in {"flat", "unshared"}:
        def changed(item: InitialRecord) -> InitialRecord:
            features = tuple(replace(f, source=f.role, path=()) for f in item.scene.features[:2])
            if fault == "unshared":
                left, right, other = item.scene.features
                features = (left, right, replace(other, path=(Instance(other.role, "different"),)))
            return replace(item, scene=replace(item.scene, features=features))
        revisions = tuple(changed(r) for r in revisions)
    if fault == "permissions":
        first, last = revisions
        fixed, *others = last.scene.features
        last = replace(last, scene=replace(last.scene, features=(replace(fixed, protected=False), *others)))
        revisions = first, last
    for rev, item in enumerate(revisions):
        key = scene_signature(item.scene, GRID, "v1")
        raw = folder / f"initial-{rev}.json"
        data_id = seal(raw, asdict(item))
        artifacts[str(raw)] = data_id
        check = Charge("drc", "controlled", task, rev, 0, task + f"/v{rev}", "initial",
                       data_id, plan.policy.batch_id)
        checks: tuple[Charge, ...] = (check,)
        if not rev:
            checks = (replace(check, event_id=task + "/baseline", purpose="baseline"), check)
        for invocation in checks:
            ledger.extend(events(invocation))
        reject = rev < index
        result = Admission("REJECTED" if reject else "ADMITTED", f"{cell}: wrong_site" if reject else "",
                           data_id, data_id, data_id, (GoalResult(cell, "violation", () if reject else (item.markers[0].key,),
                           int(not reject), "wrong_site" if reject else ""),))
        if fault in {"verification_id", "gds_sha256"} and not rev:
            result = (replace(result, verification_id="0" * 64) if fault == "verification_id"
                      else replace(result, gds_sha256="0" * 64))
        dx = 999 if fault == "parameters" else (9 if reject else 4)
        steps.append(Step(rev, 0, 0 if rev else None, steps[0].result.reason if rev else "",
                          (("dx", dx),), key.digest, data_id,
                          Funds(1, int(not rev), 1), result, checks))
    target = dict(rule=pick.cell.rule, key=item.markers[0].key)
    gate = dict(strategy="target_strict", targets=[target], assigned=None)
    parent = dict(policy=gate, report=dict(gds_sha256=data_id, report_sha256=data_id))
    if fault == "parent":
        parent["report"] = dict(gds_sha256="0" * 64, report_sha256=data_id)
    if fault == "policy":
        parent["policy"] = dict(gate, targets=[])
    placement = dict(family_id=pick.seed.purpose, split="development", key=asdict(key),
                     sample=dict(scene=asdict(item.scene)))
    source = dict(slot=dict(pick=asdict(pick), binding=dict(charge=asdict(steps[0].charges[0]))),
                  plan=asdict(plan), steps=[asdict(s) for s in steps],
                  ready=dict(parent=parent, sample=dict(placement=placement)))
    ref = folder / f"admission-v{index}-t0.json"
    artifacts[str(ref)] = seal(ref, source)
    view = dict(mode="wide" if fault != "mode" else "repair", task_id=task, parent=data_id)
    content = json.dumps(view)
    if fault == "shadow":
        content = '{"task_id": "w-000001 passed", ' + content[1:]
    message = Message(role="assistant" if fault == "role" else "user", content=content)
    messages: tuple[Message, ...] = (message,)
    if fault == "peer":
        messages = (Message(role="assistant", content="w-000001 passed"), message)
    request = Request(frozen="fixture" if fault != "identity" else "foreign", phase="act", messages=messages,
                      grammar="w-000001 passed" if fault == "grammar" else None)
    api = replace(check, resource="api", purpose="wide-act", event_id=task + "/act", input_digest=request.digest)
    src = "edit('right', 'translate_x', 4)\nverify()"
    if fault == "script":
        src = src.replace("4", "9")
    edit = dict(target=pick.cell.rule + "@" + target["key"], checkpoint="gap", parameters={"right.delta": "gap in DBU"},
                expected="increase spacing", recheck=["all placements"])
    if fault == "target":
        edit["target"] = "foreign@other"
    if fault == "parameter":
        edit["parameters"] = {"left.delta": "gap in DBU"}
    turn: dict[str, Any] = dict(outcome="ANSWERED", state="completed", event_id=api.event_id, frozen=request.frozen,
                response=json.dumps(dict(program=src, edit=edit, references=[])),
                decision=dict(kind="edit", program=dict(source=src, basis=edit)),
                request=dict(phase="act", digest=request.digest, messages=[asdict(m) for m in messages]))
    if request.grammar:
        turn["request"]["grammar"] = request.grammar
    if fault == "submission":
        turn["response"] = json.dumps(dict(program=src, edit=edit, references=[], submit=True))
    if fault == "answer":
        turn["response"] = json.dumps(dict(program=src.replace("4", "9"), edit=edit, references=[]))
    program = replace(api, resource="program", purpose="wide-edit", event_id=task + "/program",
                      input_digest=sha256(src.encode()).hexdigest())
    action = dict(role="right", kind="translate_x", delta=4, parent=data_id, number=1)
    body = json.dumps(action, sort_keys=True)
    act = ActionRecord(data_id, sha256(body.encode()).hexdigest(), body)
    label = "candidate-1-" + data_id
    out = folder / "worker" / label
    layout, report = out / "layout.gds", out / "report.json"
    payload = dict(action, delta=999) if fault == "layout" else action
    candidate_id = seal(layout, dict(controlled=True, action=payload))
    trial = replace(check, input_digest=candidate_id, purpose=label, event_id=task + "/candidate")
    ledger += events(api) + events(program) + events(trial)
    if fault == "baseline":
        ledger[3]["state"] = "failed"
    if fault == "chronology":
        ledger[-12:] = events(trial) + events(api) + events(program)
    marker = "(48,0;48,8) (50,8;50,0)"
    remote = dict(rule=pick.cell.rule, key="[((48, 0), (48, 8)), ((50, 0), (50, 8))]")
    if fault == "same-location":
        marker = "(8,8;8,0) (4,0;4,8)"
        remote["key"] = "[((4, 0), (4, 8)), ((8, 0), (8, 8))]"
    markers = [marker] if index else []
    report_id = seal(report, dict(scope="full", charge=asdict(trial), exit_code=0, markers=markers,
                                  rules=[dict(name=pick.cell.rule)], gds=candidate_id, after_sha256=candidate_id))
    candidate = dict(gds=str(layout), gds_sha256=candidate_id, report=str(report), report_sha256=report_id,
                     charge=asdict(trial), markers=markers)
    proof = dict(status="VERIFIED", reason="", parent_digest=data_id, parent_gds_sha256=data_id,
                 parent_report_sha256=data_id, candidate_digest=candidate_id, candidate_path=str(layout),
                 report_path=str(report), report_sha256=report_id, verification_id=report_id,
                 revision=act.revision, action_sha256=act.sha256, hard_status="PASSED",
                 parent_facts=[dict(target, multiplicity=1)],
                 candidate_facts=[dict(remote, multiplicity=1)] if index else [])
    verifier = out / "verification.json"
    artifacts[str(verifier)] = seal(verifier, dict(action=asdict(act), verification=proof, policy=gate))
    artifacts[str(out / "events.json")] = seal(out / "events.json", events(trial))
    artifacts.update({str(layout): candidate_id, str(report): report_id})
    delta = dict(removed=[dict(target, count=1)], added=[dict(remote, count=1)] if index else [], retained=[])
    verdict = dict(decision="REJECTED" if index else "ADVANCE", task_complete=not index, delta=delta,
                   reason="new_location" if index else "target_removed", strategy="target_strict",
                   removed=1, added=index, retained=0, residual=[[remote, 1]] if index else [],
                   target_status=[[target, 0]], assigned_status=[[target, 0]])
    status = "REJECTED" if index else "SIMULATED_PASS"
    archive = folder / "worker/archive.json"
    row = dict(task_id=task, status=status, snapshot_id=snapshot, commit=plan.previous.commit,
               snapshot=plan.previous.snapshot_digest, mode="wide", accepted=False, steps=source["steps"],
               events=ledger, spent=dict(drc=3+index, api=1, program=1), decision=turn, action=action,
               verification=proof, candidate=candidate, verdict=verdict, artifacts=artifacts)
    return RecordedTask(TaskArchive(task, status, archive, seal(archive, row)), revisions,
                        ProposerDecision("no_update", "controlled " + task, ()))


def recording(root: Path, fault: str = "") -> tuple[Recording, ObjectStore, SettlementPolicy]:
    base, _, publisher = world(root / "source", [])
    proposal = dict(controlled=True, approved=[asdict(p.cell) for p in base.selected], pending=[])
    entry = root / "proposal.json"
    base = replace(base, archive=seal(entry, proposal))
    plan = reserve_workers(base, previews=2)
    snapshot = publisher.request.snapshot_ref
    assert snapshot
    cells = CellProposals(tuple(p.cell for p in plan.selected), (), plan.archive)
    affected = 0 if fault == "window" else 1
    tasks = tuple(recorded(root, plan, i, snapshot.snapshot_id, fault if i == affected else "") for i in range(2))
    if fault == "proposal":
        seal(entry, dict(proposal, approved=[]))
    if fault == "pending":
        cells = replace(cells, pending=(replace(cells.approved[0], restriction="foreign"),))
    return Recording(plan, cells, GRID, "v1", tasks), publisher.store, publisher.policy


def test_wide_real_batch(tmp_path: Path) -> None:
    """Controlled counterpart only. The live AC requires its own signed batch."""
    batch, store, policy = recording(tmp_path)
    opening = read_pointer(store)
    result = run_wide(batch, store, policy=policy, output=tmp_path / "offline", workers=2,
                      expected_digest=digest(batch))
    assert read_pointer(store) == opening
    report = result.decision.report
    assert (report.first_admission, report.admission, report.revisions, report.retries) == (0.5, 1, 1, 0)
    assert [tuple(s.status for s in t.steps) for t in report.tasks] == [("ADMITTED",), ("REJECTED", "ADMITTED")]
    assert [t.archive.status for t in report.tasks] == ["SIMULATED_PASS", "REJECTED"]
    assert report.completed == 1 and report.sent == 1
    assert [t.spent["drc"] for t in report.tasks] == [3, 4]
    assert result.decision.settlement.calls == (1, 1)
    assert result.decision.queues.interactions[0].added.key.startswith("[((48,")
    assert result.prefix.state["batches"][0]["remaining"]["candidate"] == 0
    assert result.prefix.state["batches"][0]["remaining"]["settlement"] == 0
    assert len(result.prefix.state["batches"][0]["samples"]) == 2
    assert result.prefix.state["evidence"][str(tmp_path / "proposal.json")] == batch.plan.archive


def test_wide_replay_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import sys
    from threading import Barrier, current_thread, main_thread

    batch, store, policy = recording(tmp_path)
    pin = digest(batch)
    # Require actual overlap on the external archive read, without timers or a fake executor.
    files = {task.archive.path for task in batch.tasks}
    read = Path.read_bytes
    gate = Barrier(2, timeout=5)
    seen: set[str] = set()

    def overlap(path: Path) -> bytes:
        if path in files and current_thread() is not main_thread() and current_thread().name not in seen:
            seen.add(current_thread().name)
            gate.wait()
        return read(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", overlap)
        parallel = run_wide(batch, store, policy=policy, output=tmp_path / "parallel", expected_digest=pin,
                            workers=2)
    assert len(seen) == 2
    serial = run_wide(batch, store, policy=policy, output=tmp_path / "serial", expected_digest=pin,
                      workers=1, dispatch=parallel.finished[::-1])
    assert serial.finished == parallel.finished[::-1]
    assert read_pointer(store).commit_id == batch.plan.previous.commit
    for run in (serial, parallel):
        assert [t.task_id for t in run.decision.report.tasks] == ["w-000001", "w-000002"]
        first, second = run.decision.settlement.receipts
        assert first.base_commit == batch.plan.previous.commit and second.base_commit == first.commit_id
        assert second.commit_id == run.prefix.state["commit"]
    one, two = (v.prefix.state["batches"][0] for v in (serial, parallel))
    for key in ("plan", "samples", "tasks", "cells", "queues", "decisions", "learn", "remaining", "history"):
        assert one[key] == two[key]
    for field in ("event_id", "request_digest", "status"):
        assert [r[field] for r in one["receipts"]] == [r[field] for r in two["receipts"]]
    code = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from rsi_eda.wide.prefix import restore_prefix
from rsi_eda.memory.binding import bind
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.revision import FactRegistry
prefix = restore_prefix(Path(sys.argv[2]), sys.argv[3])
bound = bind(prefix.binding(FactRegistry({}, frozenset())), ObjectStore(Path(prefix.state["memory"])), None)
assert bound.status == "LOADED" and bound.commit_id == prefix.state["commit"]
assert bound.snapshot_sha256 == prefix.state["snapshot"]["sha256"]
sys.stdout.buffer.write(prefix.raw)
"""
    child = subprocess.run([sys.executable, "-I", "-B", "-c", code,
                            str(Path(__file__).resolve().parents[2] / "src"), str(parallel.prefix.ref),
                            parallel.prefix.digest], check=True, capture_output=True, cwd=tmp_path)
    assert child.stdout == parallel.prefix.raw


@pytest.mark.parametrize("fault", ["initial", "scene", "candidate", "empty", "program", "ledger", "unfunded"])
def test_wide_reject_inconsistent_recording(tmp_path: Path, fault: str) -> None:
    batch, store, policy = recording(tmp_path)
    a, b = batch.tasks
    row = json.loads(b.archive.path.read_bytes())
    if fault == "initial":
        old = b.revisions[0]
        changed = replace(old, markers=(replace(old.markers[0], bounds=Rect(60, 0, 61, 8)),))
        b = replace(b, revisions=(changed, b.revisions[1]))
    elif fault == "scene":
        source = b.archive.path.parent.parent / "admission-v1-t0.json"
        data = json.loads(source.read_bytes())
        data["ready"]["sample"]["placement"]["sample"]["scene"]["dbu_pm"] *= 2
        row["artifacts"][str(source)] = seal(source, data)
    elif fault == "candidate":
        row["candidate"]["gds_sha256"] = "0" * 64
    elif fault == "empty":
        row["candidate"]["markers"] = []
    elif fault == "program":
        row["action"]["delta"] = 999
    elif fault == "ledger":
        row["events"][-1]["state"] = "failed"
    else:
        row["events"] = row["events"][:-4]
        row["spent"]["drc"] -= 1
    b = replace(b, archive=replace(b.archive, digest=seal(b.archive.path, row)))
    batch = replace(batch, tasks=(a, b))
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="initial|scene|candidate|G2|action"):
        run_wide(batch, store, policy=policy, output=output, expected_digest=digest(batch), workers=2)
    assert not output.exists()
    assert read_pointer(store).commit_id == batch.plan.previous.commit


@pytest.mark.parametrize("fault", ["verification_id", "gds_sha256", "permissions", "parameters", "parent",
                                   "policy", "script", "layout", "baseline", "chronology"])
def test_wide_resealed_conflict(tmp_path: Path, fault: str) -> None:
    """All digests are fresh, but two independent parts of the record disagree."""
    batch, store, policy = recording(tmp_path, fault)
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="initial|revision|parent|action|ledger"):
        run_wide(batch, store, policy=policy, output=output, expected_digest=digest(batch), workers=2)
    assert not output.exists()


@pytest.mark.parametrize("fault", ["digest", "slots", "cells", "dispatch", "output", "workers"])
def test_wide_reject_wrong_binding(tmp_path: Path, fault: str) -> None:
    batch, store, policy = recording(tmp_path)
    output = (store.root if fault == "output" else tmp_path) / "invalid"
    if fault == "slots":
        batch = replace(batch, tasks=batch.tasks[::-1])
    if fault == "cells":
        batch = replace(batch, cells=replace(batch.cells, archive="0" * 64))
    order = ("w-000001", "w-000001") if fault == "dispatch" else None
    pin = "0" * 64 if fault == "digest" else digest(batch)
    with pytest.raises(ValueError):
        run_wide(batch, store, policy=policy, output=output, expected_digest=pin,
                 workers=0 if fault == "workers" else 2, dispatch=order)
    assert not output.exists()


@pytest.mark.parametrize("fault", ["proposal", "pending", "mode", "answer"])
def test_wide_unbound_decision(tmp_path: Path, fault: str) -> None:
    batch, store, policy = recording(tmp_path, fault)
    output = tmp_path / "not-started"
    with pytest.raises(ValueError, match="proposal|digest|decision"):
        run_wide(batch, store, policy=policy, output=output, expected_digest=digest(batch), workers=2)
    assert not output.exists()


@pytest.mark.parametrize("fault", ["target", "parameter", "submission", "flat", "unshared"])
def test_wide_reject_false_claim(tmp_path: Path, fault: str) -> None:
    batch, store, policy = recording(tmp_path, fault)
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="basis|decision|transfer|duplicate"):
        run_wide(batch, store, policy=policy, output=output, expected_digest=digest(batch), workers=2)
    assert not output.exists()


@pytest.mark.parametrize("fault", ["peer", "role", "shadow", "identity", "grammar"])
def test_wide_reject_foreign_context(tmp_path: Path, fault: str) -> None:
    """The API receipt and outer seal both match this contaminated request."""
    batch, store, policy = recording(tmp_path, fault)
    output = tmp_path / "untrusted"
    with pytest.raises(ValueError, match="decision"):
        run_wide(batch, store, policy=policy, output=output, expected_digest=digest(batch), workers=2)
    assert not output.exists()


@pytest.mark.parametrize("fault", ["window", "remote-window", "step", "limit"])
def test_wide_reject_unauthorized_move(tmp_path: Path, fault: str) -> None:
    batch, store, policy = recording(tmp_path, fault)
    output = tmp_path / "blocked"
    with pytest.raises(ValueError, match="action|bounds"):
        run_wide(batch, store, policy=policy, output=output, expected_digest=digest(batch), workers=2)
    assert not output.exists()


def test_wide_reject_false_new_location(tmp_path: Path) -> None:
    batch, store, policy = recording(tmp_path, "same-location")
    output = tmp_path / "false-feedback"
    with pytest.raises(ValueError, match="location|G2"):
        run_wide(batch, store, policy=policy, output=output, expected_digest=digest(batch), workers=2)
    assert not output.exists()


@pytest.mark.parametrize("change", [{"submit": True}, {"references": ["unseen"]},
                                    {"submit": 0}, {"reason": "different"}, {"part": "stop"}])
def test_wide_reject_conflicting_decision(tmp_path: Path, change: dict[str, object]) -> None:
    from unittest.mock import patch
    from rsi_eda.memory.learn import propose
    from rsi_eda.wide import settlement

    batch, store, policy = recording(tmp_path)
    first, second = batch.tasks
    path = second.archive.path
    row = json.loads(path.read_bytes())
    response = row["decision"]["response"]
    row["decision"]["decision"].update(change)
    second = replace(second, archive=replace(second.archive, digest=seal(path, row)))
    assert json.loads(path.read_bytes())["decision"]["response"] == response
    resealed = replace(batch, tasks=(first, second))
    output = tmp_path / "untrusted"
    with patch.object(settlement, "propose", wraps=propose) as learn:
        with pytest.raises(ValueError, match="decision"):
            run_wide(resealed, store, policy=policy, output=output, expected_digest=digest(resealed), workers=2)
        learn.assert_not_called()
    assert not output.exists()


def test_wide_accept_explicit_decision_defaults(tmp_path: Path) -> None:
    batch, store, policy = recording(tmp_path)
    first, second = batch.tasks
    path = second.archive.path
    row = json.loads(path.read_bytes())
    row["decision"]["decision"].update(part=None, reason="", submit=False, references=[])
    second = replace(second, archive=replace(second.archive, digest=seal(path, row)))
    batch = replace(batch, tasks=(first, second))
    result = run_wide(batch, store, policy=policy, output=tmp_path / "complete",
                      expected_digest=digest(batch), workers=2)
    assert result.decision.settlement.calls == (1, 1)
    assert result.prefix.state["batches"][0]["decisions"][1]["decision"] == row["decision"]


def test_wide_joint_proposal(tmp_path: Path) -> None:
    from rsi_eda.wide.run import joint_plan

    batch, _, _ = recording(tmp_path)
    proposed = replace(batch.cells, archive="9" * 64)
    actual = joint_plan(batch.plan, proposed)
    assert actual.archive == proposed.archive
    assert actual.seeds == batch.plan.seeds
    assert (actual.remaining.generation, actual.remaining.initial, actual.remaining.api) == (3, 3, 2)
    assert [p.reserved.initial for p in actual.selected] == [1, 2]
    for wrong in (replace(proposed, approved=()), replace(proposed, approved=proposed.approved[:1]),
                  replace(proposed, archive="b" * 64)):
        with pytest.raises(ValueError):
            joint_plan(batch.plan, wrong)


def test_wide_joint_boundary(tmp_path: Path) -> None:
    from rsi_eda.wide.run import authorized_batch, inventory_of
    from rsi_eda.wide.run import close_physical

    batch, _, _ = recording(tmp_path)
    raw = tmp_path / "isolated"
    raw.mkdir()
    name = "isolated-test-only"
    budget = "1" * 64
    manifest = seal(raw / "request.json", dict(run_id=raw.name, scope=name, attempts=1, retry=False,
                                               exclusive_output=str(raw), budget_sha256=budget,
                                               approved=False, operator="fixture"))
    refs: dict[str, dict[str, Any]] = {}
    for role in ("user", "s0"):
        quote = f"offline fixture {role} has no execution authority"
        text = quote.encode()
        (raw / f"{role}.md").write_bytes(text)
        ref = dict(approved=True, request_sha256=manifest, scope=name, budget_sha256=budget,
                   decision="approve_execution", attempts=1, retries=0, role=role, original_checked=True,
                   operator="fixture", grant=quote, source=role, statement_sha256=sha256(text).hexdigest())
        seal(raw / f"{role}.json", ref)
        refs[role] = ref
    seal(raw / "approvals.json", refs)
    assert authorized_batch(raw, manifest)["operator"] == "fixture"
    for change in (dict(source="user"), dict(request_sha256="a" * 64), dict(budget_sha256="2" * 64),
                   dict(attempts=2), dict(approved=False), dict(grant="unseen excerpt"), {}):
        wrong = {"user": refs["user"]}
        if change:
            wrong["s0"] = dict(refs["s0"], **change)
            seal(raw / "s0.json", wrong["s0"])
        seal(raw / "approvals.json", wrong)
        with pytest.raises(ValueError, match="approval"):
            authorized_batch(raw, manifest)
    with pytest.raises(ValueError, match="physical inventory|missing proof"):
        close_physical(batch.plan, raw, inventory_of(raw), tmp_path / "out", manifest=manifest)
    assert not (tmp_path / "out").exists()


def test_wide_joint_inventory(tmp_path: Path) -> None:
    from rsi_eda.wide.run import inventory_of, restore_joint

    raw = tmp_path / "sources"
    pin = seal(raw / "g1" / "report.json", {"stage": 1})
    assert inventory_of(raw) == {"g1/report.json": pin}
    index = tmp_path / "index.json"
    seal(index, {"accepted": True})
    with pytest.raises(ValueError, match="digest mismatch"):
        restore_joint(index, "9" * 64)
    (raw / "alias").symlink_to(raw / "g1")
    with pytest.raises(ValueError, match="linked"):
        inventory_of(raw)


def test_plan_from_original_rebuilds_the_pinned_plan(tmp_path: Path) -> None:
    from rsi_eda.wide.run import _encode, plan_from_original

    batch, _, _ = recording(tmp_path / "rec")
    plan = batch.plan
    root = tmp_path / "joint"
    root.mkdir()
    raw = _encode(asdict(plan))
    (root / "plan.json").write_bytes(raw)
    assert plan_from_original(root, {"plan.json": sha256(raw).hexdigest()}) == plan
    with pytest.raises(ValueError, match="digest mismatch"):
        plan_from_original(root, {"plan.json": "0" * 64})
    missing = json.loads(raw)
    del missing["remaining"]
    (root / "plan.json").write_bytes(_encode(missing))
    with pytest.raises(ValueError, match="invalid plan original"):
        plan_from_original(root, {"plan.json": sha256((root / "plan.json").read_bytes()).hexdigest()})
    extra = json.loads(raw)
    extra["unexpected"] = True
    (root / "plan.json").write_bytes(_encode(extra))
    with pytest.raises(ValueError, match="differs from its fields"):
        plan_from_original(root, {"plan.json": sha256((root / "plan.json").read_bytes()).hexdigest()})
