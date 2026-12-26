"""Offline Wide batches. Only recorded development tasks enter this module."""

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from queue import SimpleQueue
from typing import Any

from rsi_eda.actor.request import decode
from rsi_eda.actor.session import Message, Request
from rsi_eda.gates.g1 import Scenario, admit_markers
from rsi_eda.gates.g2 import Policy as GatePolicy, judge
from rsi_eda.gates.locations import Location
from rsi_eda.gates.target import Marker
from rsi_eda.memory.binding import BindingRequest
from rsi_eda.memory.history import Pointer, load_commit, pointer_bytes, read_history
from rsi_eda.memory.learn import LearnContext, ProposerDecision
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.settlement import SettlementPolicy
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot
from rsi_eda.runtime.binding import ActionRecord, MarkerFact, Verification
from rsi_eda.synthetic.pair import Target
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.allocation import BatchPlan, Funds, plan_batch
from rsi_eda.wide.coverage import CoverageReport, read_archive, read_proof, summarize_batch
from rsi_eda.wide.explore import CellProposals
from rsi_eda.wide.feedback import Policy as FeedbackPolicy, route_feedback
from rsi_eda.wide.prefix import Prefix, seal_prefix
from rsi_eda.wide.seeding import Sample, Slot, assign
from rsi_eda.wide.settlement import BatchLedger, Publisher, settle_batch
from rsi_eda.wide.signature import Feature, Scene, scene_signature
from rsi_eda.wide.stopping import StopPolicy, WideDecision, next_batch
from rsi_eda.wide.workers import TaskArchive, WorkerFunds, archive_locations


@dataclass(frozen=True)
class InitialRecord:
    seed: Sample
    scene: Scene
    markers: tuple[Marker, ...]


@dataclass(frozen=True)
class RecordedTask:
    archive: TaskArchive
    revisions: tuple[InitialRecord, ...]
    learn: ProposerDecision


@dataclass(frozen=True)
class Recording:
    plan: BatchPlan
    cells: CellProposals
    grid: GridPolicy
    version: str
    tasks: tuple[RecordedTask, ...]


@dataclass(frozen=True)
class Replay:
    prefix: Prefix
    decision: WideDecision
    finished: tuple[str, ...]


def _encode(value: object) -> bytes:
    return json.dumps(value, default=str, sort_keys=True, allow_nan=False).encode()


def _copy_opening(batch: Recording, source: ObjectStore, policy: SettlementPolicy,
                  output: Path) -> tuple[ObjectStore, BindingRequest]:
    """Copy only pinned history, never current.json or a source writer's audit."""
    opening = batch.plan.previous
    head = load_commit(source, opening.commit)
    if head.snapshot_sha256 != opening.snapshot_digest:
        raise ValueError("opening snapshot mismatch")
    pointer = Pointer(1, head.commit_id, head.snapshot_id, head.snapshot_sha256)
    history = read_history(source, pointer)
    output.mkdir(mode=0o700)
    private = ObjectStore(output / "memory")
    for commit in history.commits:
        name = commit.commit_id
        private.store(ObjectIdentity("commit", name), source.read_path(f"commits/{name}.json"))
        pin = SnapshotRef(commit.snapshot_id, commit.snapshot_sha256)
        snap = verify_snapshot(source, pin, policy.registry)
        private.store(ObjectIdentity("snapshot", snap.snapshot_id), source.read_path(snap.path, snap.sha256))
        for item in snap.entries:
            private.store(ObjectIdentity("experience", item.experience_id, item.revision),
                          source.read_path(item.path, item.sha256))
    with (private.root / "current.json").open("xb") as stream:
        stream.write(pointer_bytes(pointer))
    request = BindingRequest("repair", policy.registry, expected_commit=head.commit_id,
                             snapshot_ref=SnapshotRef(head.snapshot_id, head.snapshot_sha256))
    return private, request


def _gate(case: InitialRecord) -> GatePolicy:
    return GatePolicy("target_strict", tuple(Location(m.rule, m.key) for m in case.markers))


def _spacing(case: InitialRecord) -> int:
    """The controlled scene varies only the spacing of authorized placements."""
    left, right = case.scene.goals[0].roles
    roles = {f.role: f for f in case.scene.features}
    x0 = max(x for x, _ in roles[left].points)
    x1 = min(x for x, _ in roles[right].points)
    marker, = case.markers
    if (not roles[left].protected or roles[right].protected
            or (marker.bounds.x0, marker.bounds.x1) != (x0, x1)):
        raise ValueError("initial marker or revision permissions mismatch")
    lo, hi = marker.projection.lo, marker.projection.hi
    if (lo, hi) != (marker.bounds.y0, marker.bounds.y1) or marker.key != repr(
            [((x0, lo), (x0, hi)), ((x1, lo), (x1, hi))]):
        raise ValueError("initial location must use the candidate edge-pair key")
    return x1 - x0


def _shifted(scene: Scene, dx: int) -> Scene:
    def shift(f: Feature) -> Feature:
        if f.protected or "translate_x" not in f.actions:
            return f
        return replace(f, points=tuple((x + dx, y) for x, y in f.points))
    return replace(scene, features=tuple(shift(f) for f in scene.features))


def _ledger(row: dict[str, Any], gate: GatePolicy) -> None:
    """Require one completed charge per stage, in execution order."""
    admission = [c for step in row["steps"] for c in step["charges"]]
    requests = [e["request"] for e in row["events"] if e["state"] == "charged"]
    if len(requests) != len(admission) + 3:
        raise ValueError("candidate ledger incomplete")
    api, program, candidate = requests[-3:]
    turn = row["decision"]
    body = turn["request"]
    # Reconstruct the entire controlled request independently of the worker.
    view = dict(mode="wide", task_id=row["task_id"], parent=row["action"]["parent"])
    message = Message(role="user", content=json.dumps(view))
    request = Request(frozen="fixture", phase="act", messages=(message,))
    expected = dict(phase=request.phase, digest=request.digest, messages=[asdict(message)])
    decision = turn["decision"]
    response = json.loads(turn["response"])
    choice = decode(response, "act")
    if (turn["outcome"] != "ANSWERED" or turn["state"] != "completed"
            or turn["frozen"] != request.frozen or body != expected
            or choice.kind != "edit" or choice.references or choice.submit or not choice.program
            or not isinstance(decision, dict)):
        raise ValueError("unbound recorded decision")
    # Compact recordings omit the empty fields. Never infer a value from the saved decision.
    source = choice.program.source
    parsed = dict(kind=choice.kind, part=choice.part, reason=choice.reason, submit=choice.submit,
                  references=list(choice.references), program=dict(source=source, basis=response["edit"]))
    saved = {"part": None, "reason": "", "submit": False, "references": [], **decision}
    if _encode(saved) != _encode(parsed):
        raise ValueError("saved decision contradicts recorded response")
    basis = choice.program.basis
    if (not basis or basis.target not in {f"{t.rule}@{t.key}" for t in gate.targets}
            or row["action"]["role"] + ".delta" not in basis.parameters):
        raise ValueError("recorded edit outside declared basis")
    states = ("reserved", "charged", "started", "completed")
    if (requests[:-3] != admission or candidate != row["candidate"]["charge"]
            or (api["resource"], api["purpose"], api["event_id"], api["input_digest"]) !=
               ("api", "wide-act", turn["event_id"], turn["request"]["digest"])
            or (program["resource"], program["purpose"], program["input_digest"]) !=
               ("program", "wide-edit", sha256(source.encode()).hexdigest())
            or row["events"] != [dict(request=c, state=s) for c in requests for s in states]
            or _encode(row["spent"]) != _encode(dict(drc=len(admission) + 1, api=1, program=1))):
        raise ValueError("candidate ledger mismatch")


def _proposal(batch: Recording) -> None:
    data = dict(controlled=True, approved=[asdict(c) for c in batch.cells.approved],
                pending=[asdict(c) for c in batch.cells.pending])
    for task in batch.tasks:
        path = task.archive.path.parents[2] / "proposal.json"
        if (read_archive(task.archive)["artifacts"].get(str(path)) != batch.cells.archive
                or read_proof(path, batch.cells.archive) != _encode(data)):
            raise ValueError("recorded proposal mismatch")


def _family(scene: Scene, purpose: str) -> None:
    """The transfer goal must involve an editable, multiply placed definition."""
    if purpose == "mechanism":
        if any(f.path for f in scene.features):
            raise ValueError("expected flat mechanism")
        return
    role = scene.goals[0].roles[1]
    right, = (f for f in scene.features if f.role == role)
    if not right.path:
        raise ValueError("transfer without shared target")
    copies = [f for f in scene.features if f.path and f.source == right.source
              and f.path[-1].definition == right.path[-1].definition]
    if (len({f.path[-1].placement for f in copies}) < 2
            or any(f.protected or "translate_x" not in f.actions for f in copies)):
        raise ValueError("transfer without authorized placements")


def _admission(batch: Recording, index: int, task: RecordedTask, seen: set[str]) -> None:
    """Re-evaluate recorded normalized G1 facts, without sampling or invoking KLayout."""
    row = read_archive(task.archive)
    plan = batch.plan
    pick = plan.selected[index]
    if task.archive.task_id != pick.seed.task_id or len(task.revisions) != index + 1:
        raise ValueError("unexpected slot or revision count")
    if len(row["steps"]) != len(task.revisions) or index > plan.policy.max_revisions:
        raise ValueError("admission history mismatch")
    previous = ""
    original = task.revisions[0]
    for number, item in enumerate(task.revisions):
        step = row["steps"][number]
        seed, = assign((Slot(index + 1, pick.seed.purpose, number),), plan.policy.root,
                       plan.seeds.sampler_version, plan.policy.batch_id).rows
        key = scene_signature(item.scene, batch.grid, batch.version)
        if (item.seed != seed or step["revision"] != number or step["attempt_id"] != 0
                or key.digest != step["signature"] or step["previous_failure"] != previous
                or step["parent_revision"] != (number - 1 if number else None)):
            raise ValueError(f"revision identity: {task.archive.task_id}/{number}")
        # Controlled input receipts bind the normalized scene and observations.
        receipt = sha256(_encode(asdict(item))).hexdigest()
        checks = step["charges"]
        purposes = ["initial"] if number else ["baseline", "initial"]
        path = task.archive.path.parent.parent / f"initial-{number}.json"
        if (receipt != step["input_digest"] or row["artifacts"].get(str(path)) != receipt
                or any(step["result"][k] != receipt for k in ("verification_id", "gds_sha256", "report_sha256"))
                or [c["purpose"] for c in checks] != purposes
                or any(c["input_digest"] != receipt or c["resource"] != "drc" for c in checks)
                or _encode(step["cost"]) != _encode(asdict(Funds(1, int(not number), 1)))):
            raise ValueError(f"initial receipt mismatch: {task.archive.task_id}/{number}")
        gap = _spacing(item)
        if key.digest in seen:
            raise ValueError("duplicate scene in recorded batch")
        if (_encode(step["parameters"]) != _encode([["dx", gap]])
                or item.scene != _shifted(original.scene, gap - _spacing(original))):
            raise ValueError("revision parameters or permissions mismatch")
        seen.add(key.digest)
        goal, = item.scene.goals
        if (goal.rule != pick.cell.rule or goal.relation != pick.cell.relation
                or goal.layer is None or goal.datatype is None or goal.interval is None
                or item.scene.goals != task.revisions[0].scene.goals):
            raise ValueError("target changed")
        a, b = goal.roles
        target = Target(target_id=pick.cell.cell_id, rule=goal.rule, layer=goal.layer, datatype=goal.datatype,
                        window=goal.window, interval=goal.interval, min_count=goal.min_count, max_count=goal.max_count,
                        tolerance_dbu=goal.tolerance_dbu, allowed_incidental=goal.allowed_incidental,
                        object_roles=(a, b), relation=goal.relation, axis=goal.axis, expect=goal.expect,
                        match_policy=goal.match_policy, completion=goal.completion)
        result = admit_markers(Scenario((target,)), item.markers)
        saved = step["result"]
        if any(saved[k] != json.loads(_encode(v)) for k, v in asdict(result).items()
               if k in ("status", "reason", "goals", "incidental")):
            raise ValueError(f"G1 mismatch: {task.archive.task_id}/{number}")
        if number < index:
            if (result.status != "REJECTED" or not saved["report_sha256"] or not any(
                    g.reason in {"wrong_site", "missing_marker", "too_few", "too_many",
                                 "wrong_projection", "unexpected_marker"} for g in result.goals)):
                raise ValueError("revision without a verified initial deviation")
        elif result.status != "ADMITTED":
            raise ValueError("task not admitted")
        previous = result.reason
    _family(item.scene, pick.seed.purpose)
    ref = task.archive.path.parent.parent / f"admission-v{index}-t0.json"
    admission = json.loads(read_proof(ref, row["artifacts"].get(str(ref), "")))
    expected = dict(policy=asdict(_gate(item)), report=dict(gds_sha256=receipt, report_sha256=receipt))
    if (_encode(admission["ready"].get("parent")) != _encode(expected)
            or admission["slot"]["binding"]["charge"] != row["steps"][0]["charges"][0]):
        raise ValueError("parent report or binding mismatch")
    placement = admission["ready"]["sample"]["placement"]
    if (placement["family_id"] != pick.seed.purpose or placement["split"] != "development"
            or placement["key"] != json.loads(_encode(asdict(key)))
            or placement["sample"]["scene"] != json.loads(_encode(asdict(item.scene)))):
        raise ValueError("resolved scene mismatch")


def _candidate_facts(rule: str, markers: list[str]) -> tuple[MarkerFact, ...]:
    facts = []
    for marker in markers:
        edges = re.findall(r"\((-?\d+),(-?\d+);(-?\d+),(-?\d+)\)", marker)
        if len(edges) != 2:
            raise ValueError("invalid candidate marker")
        key = sorted(tuple(sorted(((int(x), int(y)), (int(u), int(v))))) for x, y, u, v in edges)
        facts.append(MarkerFact(rule, repr(key), 1))
    return tuple(facts)


def _check_move(scene: Scene, role: str, kind: str, delta: int) -> None:
    if (role != scene.goals[0].roles[1] or kind != "translate_x"
            or type(delta) is not int or not delta or scene.edit_step <= 0 or delta % scene.edit_step
            or (scene.max_delta is not None and abs(delta) > scene.max_delta)
            or (scene.max_actions is not None and scene.max_actions < 1)):
        raise ValueError("unauthorized recorded action")
    moved, = (f for f in scene.features if f.role == role)
    area = scene.bounds
    for f in scene.features:
        if f.source != moved.source:
            continue
        if f.protected or kind not in f.actions:
            raise ValueError("unauthorized placement in recorded action")
        if area and any(not (area.x0 <= x + delta <= area.x1 and area.y0 <= y <= area.y1)
                        for x, y in f.points):
            raise ValueError("recorded action outside scene bounds")


def _worker(task: RecordedTask) -> TaskArchive:
    """Check an independent recorded candidate and rejudge its G2 outcome."""
    row = read_archive(task.archive)
    for name, digest in row["artifacts"].items():
        read_proof(Path(name), digest)
    if task.archive.status not in {"SIMULATED_PASS", "REJECTED"} or not row.get("candidate"):
        raise ValueError("not a completed candidate")
    case = task.revisions[-1]
    gate = _gate(case)
    _ledger(row, gate)
    raw, trial = row["verification"], row["candidate"]
    action, charge = row["action"], trial["charge"]
    parent = row["steps"][-1]["input_digest"]
    name = f"candidate-{action['number']}-{parent}"
    audit = [e for e in row["events"] if e["request"] == charge]
    root = task.archive.path.parent / name
    if (charge["resource"] != "drc" or charge["purpose"] != name
            or charge["input_digest"] != trial["gds_sha256"] or action["parent"] != parent
            or [e["state"] for e in audit] != ["reserved", "charged", "started", "completed"]
            or any(Path(trial[k]).parent != root or row["artifacts"].get(trial[k]) != trial[k + "_sha256"]
                   for k in ("gds", "report"))):
        raise ValueError("candidate event or artifacts mismatch")

    def artifact(path: Path) -> object:
        return json.loads(read_proof(path, row["artifacts"].get(str(path), "")))

    report = artifact(Path(trial["report"]))
    evidence = artifact(root / "verification.json")
    if (not isinstance(report, dict) or not isinstance(evidence, dict)
            or artifact(root / "events.json") != audit or report["charge"] != charge
            or report["gds"] != trial["gds_sha256"] or report["after_sha256"] != trial["gds_sha256"]
            or report["scope"] != "full" or report["exit_code"] != 0 or report["markers"] != trial["markers"]
            or raw != evidence["verification"] or raw["status"] != "VERIFIED"
            or raw["parent_digest"] != parent or raw["parent_gds_sha256"] != parent
            or raw["parent_report_sha256"] != row["steps"][-1]["result"]["report_sha256"]
            or raw["candidate_digest"] != trial["gds_sha256"] or raw["candidate_path"] != trial["gds"]
            or raw["report_path"] != trial["report"] or raw["report_sha256"] != trial["report_sha256"]
            or raw["verification_id"] != trial["report_sha256"]):
        raise ValueError("candidate verification mismatch")
    # This recording format admits one literal edit and verify. Never run recorded code.
    source = row["decision"]["decision"]["program"]["source"]
    role, kind, delta = action["role"], action["kind"], action["delta"]
    _check_move(case.scene, role, kind, delta)
    if (type(action["number"]) is not int or action["number"] != 1
            or source != f"edit({role!r}, {kind!r}, {delta})\nverify()"
            or _encode(artifact(Path(trial["gds"]))) != _encode(dict(controlled=True, action=action))):
        raise ValueError("recorded action does not match program, permission or candidate")
    act = ActionRecord(**evidence["action"])
    if (act.parent_digest != parent or act.inputs != json.dumps(action, sort_keys=True)
            or act.sha256 != raw["action_sha256"] or act.revision != raw["revision"]
            or act.revision != sha256(act.inputs.encode()).hexdigest()):
        raise ValueError("candidate action mismatch")
    rule, = report["rules"]
    facts = dict(parent_facts=tuple(MarkerFact(m.rule, m.key, m.multiplicity) for m in case.markers),
                 candidate_facts=_candidate_facts(rule["name"], trial["markers"]))
    if rule["name"] != case.scene.goals[0].rule or any(
            raw[k] != [asdict(f) for f in items] for k, items in facts.items()):
        raise ValueError("candidate marker mismatch")
    if evidence["policy"] != json.loads(_encode(asdict(gate))):
        raise ValueError("G2 policy mismatch")
    result = judge(Verification(**{**raw, **facts}), gate)
    expected = asdict(replace(result, delta=None))
    if result.delta:
        expected["delta"] = {k: archive_locations(v) for k, v in vars(result.delta).items()}
    if (json.loads(_encode(expected)) != row["verdict"]
            or ("SIMULATED_PASS" if result.advance else result.decision) != task.archive.status):
        raise ValueError(f"G2 mismatch: {task.archive.task_id}")
    return task.archive


def _remaining(report: CoverageReport, calls: tuple[int, ...]) -> Funds:
    used: Counter[str] = Counter()
    for task, count in zip(report.tasks, calls, strict=True):
        for step in task.steps:
            used.update(asdict(step.cost))
        used.update(task.spent)
        used["settlement"] += count
    used["candidate"] = used.pop("drc", 0) - used["baseline"] - used["initial"]
    start = report.plan.remaining
    return replace(start, **{k: v - used[k] for k, v in asdict(start).items()})


def run_wide(recording: Recording, store: ObjectStore, *, policy: SettlementPolicy,
             output: Path, expected_digest: str, workers: int,
             dispatch: tuple[str, ...] | None = None) -> Replay:
    """Replay one frozen two-slot batch in an exclusive local output directory."""
    plan = recording.plan
    if sha256(_encode(asdict(recording))).hexdigest() != expected_digest:
        raise ValueError("recording digest mismatch")
    if (not output.is_absolute() or output.resolve() != output or output.is_relative_to(store.root.resolve())
            or any(output.is_relative_to(t.archive.path.resolve().parent.parent) for t in recording.tasks)):
        raise ValueError("output must be separate from the evidence and opening store")
    _proposal(recording)
    rebuilt = plan_batch(plan.previous, recording.cells, plan.policy, plan.remaining)
    if isinstance(plan.remaining, WorkerFunds):
        rebuilt = replace(rebuilt, spent=WorkerFunds())
    if (type(workers) is not int or not 1 <= workers <= plan.policy.workers
            or rebuilt != plan
            or tuple(p.seed.purpose for p in plan.selected) != ("mechanism", "transfer")
            or len(recording.tasks) != 2 or plan.skipped):
        raise ValueError("invalid recorded plan or workers")
    seen: set[str] = set()
    for index, task in enumerate(recording.tasks):
        _admission(recording, index, task, seen)
    slots = {task.archive.task_id: task for task in recording.tasks}
    order = tuple(slots) if dispatch is None else dispatch
    if len(order) != len(slots) or set(order) != set(slots):
        raise ValueError("invalid dispatch order")
    completed: SimpleQueue[TaskArchive] = SimpleQueue()

    def check(task: RecordedTask) -> None:
        completed.put(_worker(task))

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="wide-replay") as pool:
        for future in [pool.submit(check, slots[t]) for t in order]:
            future.result()
    archives = tuple(completed.get_nowait() for _ in order)
    report = summarize_batch(plan, archives)
    private, request = _copy_opening(recording, store, policy, output)
    replies = {t.archive.task_id: t.learn for t in recording.tasks}

    def recorded(context: LearnContext) -> ProposerDecision:
        return replies[context.task_id]

    publisher = Publisher(private, request, policy, recorded)
    settled = settle_batch(plan, archives, publisher, BatchLedger())
    if not settled.settled:
        raise ValueError("incomplete offline settlement")
    queues = route_feedback(report, (), FeedbackPolicy(1, 2))
    stop = StopPolicy(2, 1, 1, Funds(1, 0, 1, 1, 1, 1))
    decision = next_batch(settled, report, queues, stop, _remaining(report, settled.calls))
    prefix = seal_prefix(output / "controlled-prefix.json", (decision,), private, policy.registry)
    return Replay(prefix, decision, tuple(a.task_id for a in archives))
