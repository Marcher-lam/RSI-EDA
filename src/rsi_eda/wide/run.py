"""Wide development batches. Keep synthetic replay separate from physical evidence."""

import json
import os
import re
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from queue import SimpleQueue
from typing import Any

from rsi_eda.actor.request import decode
from rsi_eda.actor.session import Message, RecordedDecision, Request, Service, unique_fields
from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g1 import Scenario, _target_marker, admit_markers
from rsi_eda.gates.g2 import Policy as GatePolicy, judge
from rsi_eda.gates.locations import Location
from rsi_eda.gates.target import Marker
from rsi_eda.memory.binding import BindingRequest, bind
from rsi_eda.memory.coordinator import CoordinatorPolicy
from rsi_eda.memory.eligibility import LearningPermit
from rsi_eda.memory.evidence import ArtifactRef, EvidenceArchive, EvidenceRecord
from rsi_eda.memory.revision import FactRegistry
from rsi_eda.memory.writer import WriterPolicy
from rsi_eda.memory.history import Pointer, load_commit, pointer_bytes, read_history
from rsi_eda.memory.learn import LearnContext, ProposerDecision
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.settlement import SettlementPolicy
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot
from rsi_eda.runtime.binding import ActionRecord, MarkerFact, Verification
from rsi_eda.synthetic.pair import Target
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.allocation import (
    BatchPlan, Demand, Funds, Pick, Policy as BatchPolicy, Previous, Skip, plan_batch,
)
from rsi_eda.wide.coverage import CoverageReport, read_archive, read_proof, summarize_batch
from rsi_eda.wide.explore import Audit, Cell, CellProposals, Registry, _request, propose_cells
from rsi_eda.wide.feedback import Policy as FeedbackPolicy, route_feedback
from rsi_eda.wide.mechanism import DevelopmentRule
from rsi_eda.wide.mechanism_backend import _marker
from rsi_eda.wide.prefix import Prefix, restore_prefix, seal_prefix
from rsi_eda.wide.seeding import Sample, SeedTable, Slot, assign
from rsi_eda.wide.settlement import BatchLedger, Publisher, settle_batch
from rsi_eda.wide.signature import Feature, Goal, Instance, Scene, scene_signature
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


def _copy_opening(plan: BatchPlan, source: ObjectStore, policy: SettlementPolicy,
                  output: Path) -> tuple[ObjectStore, BindingRequest]:
    """Copy only pinned history, never current.json or a source writer's audit."""
    opening = plan.previous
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
    private, request = _copy_opening(plan, store, policy, output)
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


def joint_plan(base: BatchPlan, cells: CellProposals) -> BatchPlan:
    """W07 has its own one-call account. W08 holds exactly the two W10 limits."""
    demand = base.policy.demands
    if (tuple(d.kind for d in demand) != ("mechanism", "transfer")
            or cells.pending or Counter(cells.approved) != Counter(d.cell for d in demand)
            or cells.archive == "b" * 64):
        raise ValueError("two registered Explore cells required")
    cap = WorkerFunds(3, 2, 3, 2, 2, 2, preview=2, program=2, measure=4)
    plan = plan_batch(base.previous, cells, base.policy, cap)
    if (plan.skipped or plan.reserved != cap or plan.selected != base.selected or len(plan.selected) != 2):
        raise ValueError("joint reservation differs from frozen slots")
    return replace(plan, spent=WorkerFunds())


def authorized_batch(root: Path, manifest: str) -> dict[str, Any]:
    """Reconcile both original statements after the operator has verified their provenance."""
    proposal = _original(root, {"request.json": manifest}, "request.json")
    refs = json.loads((root / "approvals.json").read_bytes(), object_pairs_hook=unique_fields)
    if (root.resolve() != root or proposal["exclusive_output"] != str(root)
            or proposal["run_id"] != root.name or proposal["retry"] is not False
            or proposal["attempts"] != 1 or proposal.get("approved") is not False
            or set(refs) != {"user", "s0"} or refs["user"].get("source") == refs["s0"].get("source")):
        raise ValueError("missing independent approvals")
    for role, ref in refs.items():
        required = dict(role=role, scope=proposal["scope"], operator=proposal["operator"],
                        request_sha256=manifest, budget_sha256=proposal["budget_sha256"],
                        attempts=1, retries=0, approved=True, original_checked=True, decision="approve_execution")
        if (not ref.get("source") or not ref.get("grant")
                or _encode({k: ref.get(k) for k in required}) != _encode(required)
                or ref != json.loads((root / f"{role}.json").read_bytes(), object_pairs_hook=unique_fields)
                or ref["grant"] not in read_proof(root / f"{role}.md", ref["statement_sha256"]).decode()):
            raise ValueError("approval mismatch")
    return proposal


def launch_joint(root: Path, manifest: str, base: BatchPlan, registry: Registry,
                 audit: Audit, service: Service, dispatch: Callable[[BatchPlan], None],
                 *, propose: Callable[..., CellProposals] = propose_cells) -> None:
    """Only the exclusive, already claimed, jointly authorized local driver may dispatch.

    ``propose`` decodes the Explore reply; the default is W07's cell list and a
    formal external route passes :func:`rsi_eda.wide.formal_explore.propose_cells_formal`.
    """
    proposal = authorized_batch(root, manifest)
    request = _request(registry.frozen, registry, audit.frozen)
    charge = audit.budget.charge
    if (audit.path != root / "explore.json" or audit.replay_sha256 is not None
            or audit.budget.ledger.events or charge.run_id != root.name
            or charge.batch_id != base.policy.batch_id or proposal["batch_id"] != charge.batch_id
            or registry.frozen.snapshot != base.previous.snapshot_digest
            or _encode(proposal["explore"]) != _encode(dict(frozen=audit.frozen.sealed(),
                                                          request=asdict(request), digest=request.digest))):
        raise ValueError("unregistered Explore request")
    plan = joint_plan(base, propose(registry.frozen, service, registry, audit))
    _check_plan(plan, proposal, root)
    dispatch(plan)


def _check_plan(plan: BatchPlan, proposal: dict[str, Any], root: Path) -> None:
    if (_encode(asdict(plan)) != _encode(dict(proposal["plan_template"], archive=plan.archive))
            or plan.archive == "b" * 64 or not read_proof(root / "explore.json", plan.archive)):
        raise ValueError("joint plan mismatch")


# W10 workers record the route kind: the local LM Studio route or the DeepSeek
# model name (``DeepSeekActor`` writes ``route.model`` into the archive).
_WIDE_ROUTE_KINDS = ("local-model", "deepseek-flash")


def _formal_inputs(root: Path, manifest: str, plan: BatchPlan, inventory: dict[str, str],
                   report: CoverageReport) -> tuple[str, ...]:
    proposal = authorized_batch(root, manifest)
    _check_plan(plan, proposal, root)
    audit = _original(root, inventory, "audit.json")
    completion = _original(root, inventory, "completion.json")
    order = tuple(completion["finished"])
    if ([r["task"] for r in completion["seals"]] != list(order)
            or {s["task"]: s["digest"] for s in completion["seals"]} != {
                t.task_id: t.archive.digest for t in report.tasks}):
        raise ValueError("unconfirmed completion order")
    explore = _original(root, inventory, "explore.json")
    if ([e["state"] for e in explore["events"]] != ["reserved", "charged", "started", "completed"]
            or any(e["request"] != explore["charge"] for e in explore["events"])
            or explore["charge"]["run_id"] != root.name
            or explore["charge"]["input_digest"] != proposal["explore"]["digest"]
            or explore["request"] != proposal["explore"]["request"]
            or explore["frozen"] != proposal["explore"]["frozen"]):
        raise ValueError("unbound proposal")
    rows = [read_archive(t.archive) for t in report.tasks]
    if (inventory["explore.json"] != plan.archive or audit["manifest"] != manifest
            or audit["ok"] is not True or audit["audit_complete"] is not True or audit["accepted"] is not False
            or Counter(order) != Counter(t.task_id for t in report.tasks)
            or [t.archive.status for t in report.tasks] != ["SIMULATED_PASS", "REJECTED"]
            or rows[1]["verdict"]["reason"] != "new_location"
            or any(r["manifest"] != manifest or r["route_kind"] not in _WIDE_ROUTE_KINDS
                   or r["online_calls"] != 1 for r in rows)):
        raise ValueError("missing joint physical receipts")
    return order


def inventory_of(root: Path) -> dict[str, str]:
    """Every original, including the rejected revision and the opening store."""
    if not root.is_dir() or root.resolve() != root:
        raise ValueError("invalid evidence directory")
    result = {}
    for file in sorted(root.rglob("*")):
        if file.is_symlink():
            raise ValueError("linked evidence")
        if file.is_dir():
            continue
        if not file.is_file() or file.stat().st_nlink != 1:
            raise ValueError("invalid evidence file")
        result[str(file.relative_to(root))] = sha256(file.read_bytes()).hexdigest()
    return result


def _original(root: Path, inventory: dict[str, str], name: str) -> dict[str, Any]:
    doc = json.loads(read_proof(root / name, inventory.get(name, "")))
    if not isinstance(doc, dict):
        raise ValueError("expected original record")
    return doc


def _funds(data: dict[str, Any]) -> Funds:
    if set(data) == {"generation", "baseline", "initial", "candidate", "settlement", "api"}:
        return Funds(**data)
    if set(data) == {"generation", "baseline", "initial", "candidate", "settlement", "api",
                     "preview", "program", "measure"}:
        return WorkerFunds(**data)
    raise ValueError("invalid joint funds")


def _cell(data: dict[str, Any]) -> Cell:
    return Cell(rule=str(data["rule"]), relation=str(data["relation"]),
                restriction=str(data["restriction"]))


def _sample(data: dict[str, Any]) -> Sample:
    return Sample(task_id=str(data["task_id"]), revision=data["revision"],
                  purpose=str(data["purpose"]), seed=data["seed"])


def plan_from_original(root: Path, inventory: dict[str, str]) -> BatchPlan:
    """Rebuild the frozen joint ``BatchPlan`` from its pinned ``plan.json`` original."""
    raw = _original(root, inventory, "plan.json")
    try:
        previous = raw["previous"]
        policy = raw["policy"]
        seeds = raw["seeds"]
        plan = BatchPlan(
            previous=Previous(
                facts=tuple(str(item) for item in previous["facts"]),
                independent=tuple((str(name), int(count))
                                  for name, count in previous["independent"]),
                propositions=tuple(str(item) for item in previous["propositions"]),
                commit=str(previous["commit"]),
                snapshot_digest=str(previous["snapshot_digest"])),
            policy=BatchPolicy(
                batch_id=str(policy["batch_id"]), root=policy["root"],
                sampler_version=str(policy["sampler_version"]),
                batch_size=policy["batch_size"], max_revisions=policy["max_revisions"],
                workers=policy["workers"],
                categories=tuple((str(name), int(count)) for name, count in policy["categories"]),
                demands=tuple(Demand(
                    cell=_cell(item["cell"]), kind=str(item["kind"]),
                    category=str(item["category"]), base=item["base"], goal=item["goal"],
                    cost=_funds(item["cost"]), baseline_sha256=item["baseline_sha256"])
                    for item in policy["demands"])),
            archive=str(raw["archive"]),
            remaining=_funds(raw["remaining"]),
            selected=tuple(Pick(cell=_cell(item["cell"]), reason=str(item["reason"]),
                                seed=_sample(item["seed"]),
                                reserved=_funds(item["reserved"]))
                           for item in raw["selected"]),
            skipped=tuple(Skip(cell=_cell(item["cell"]), reason=str(item["reason"]))
                          for item in raw["skipped"]),
            seeds=SeedTable(root=seeds["root"],
                            sampler_version=str(seeds["sampler_version"]),
                            batch_id=str(seeds["batch_id"]),
                            rows=tuple(_sample(item) for item in seeds["rows"]),
                            algorithm=str(seeds["algorithm"])),
            reserved=_funds(raw["reserved"]),
            spent=_funds(raw["spent"]),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid plan original") from exc
    if _encode(asdict(plan)) != _encode(raw):
        raise ValueError("plan original differs from its fields")
    return plan


def _physical_candidate(row: dict[str, Any], task: TaskArchive) -> None:
    """Rejudge both W16 and W17 from the original marker and hard-check facts."""
    trial, parent, lock = row["candidate"], row["parent"], row["lock"]
    action, raw = row["action"], row["verification"]
    program, = (e["request"] for e in row["events"] if e["state"] == "completed"
                and e["request"]["resource"] == "program")
    expected_lock = {k: program[k] for k in ("run_id", "batch_id", "task_id", "revision", "attempt_id", "event_id")}
    if lock["binding"] != dict(expected_lock, parent_digest=parent["gds_sha256"], snapshot=row["snapshot"]):
        raise ValueError("program proof changed")
    target, = row["policy"]["targets"]
    gate = GatePolicy("target_strict", (Location(**target),))
    folder = task.path.parent / ("candidate-1-" + parent["gds_sha256"])
    report_file = folder / "report.json"
    report = json.loads(read_proof(report_file, trial["report_sha256"]))
    proof_file = folder / "verification.json"
    proof = json.loads(read_proof(proof_file, row["artifacts"].get(str(proof_file), "")))
    recorded = ActionRecord(**proof["action"])
    if (proof["verification"] != raw or raw["hard_status"] != "PASSED" or raw["status"] != "VERIFIED"
            or row["matched_geometry"] is not True or not row["isolation"]["reaped"]
            or lock["worker_id"] != row["isolation"]["worker_id"] or lock["draft"] != row["preview"]["draft_digest"]
            or any(action[k] != lock[k] for k in ("kind", "role", "delta"))
            or action["parent"] != parent["gds_sha256"] or action["number"] != 1
            or raw["parent_digest"] != action["parent"] or raw["parent_gds_sha256"] != action["parent"]
            or recorded.parent_digest != action["parent"] or recorded.sha256 != raw["action_sha256"]
            or recorded.inputs != json.dumps(action, sort_keys=True)
            or recorded.revision != raw["revision"] or recorded.revision != sha256(recorded.inputs.encode()).hexdigest()
            or raw["parent_report_sha256"] != parent["report_sha256"]
            or proof["policy"] != row["policy"] or _encode(row["policy"]) != _encode(asdict(gate))):
        raise ValueError("candidate not bound to locked program and parent")
    opened = Path(trial["gds"])
    events = folder / "events.json"
    if (opened != folder / "layout.gds" or not read_proof(opened, trial["gds_sha256"]).startswith(b"\x00\x06\x00\x02")
            or report["gds"] != trial["gds_sha256"] or report["after_sha256"] != report["gds"]
            or report["scope"] != "full" or report["exit_code"] != 0 or report["charge"] != trial["charge"]
            or trial["charge"]["input_digest"] != report["gds"] or report["markers"] != trial["markers"]
            or json.loads(read_proof(events, row["artifacts"].get(str(events), ""))) != [
                e for e in row["events"] if e["request"] == trial["charge"]]
            or raw["candidate_path"] != str(opened) or raw["candidate_digest"] != report["gds"]
            or raw["report_path"] != trial["report"] or trial["report"] != str(report_file)
            or raw["report_sha256"] != trial["report_sha256"] or raw["verification_id"] != trial["report_sha256"]):
        raise ValueError("candidate files or charge mismatch")
    facts = dict(parent_facts=_candidate_facts(target["rule"], parent["markers"]),
                 candidate_facts=_candidate_facts(target["rule"], trial["markers"]))
    if any(raw[k] != [asdict(m) for m in values] for k, values in facts.items()):
        raise ValueError("marker mismatch")
    verdict = judge(Verification(**{**raw, **facts}), gate)
    expected = asdict(replace(verdict, delta=None))
    if verdict.delta:
        expected["delta"] = {k: archive_locations(v) for k, v in vars(verdict.delta).items()}
    if (_encode(expected) != _encode(row["verdict"])
            or task.status != ("SIMULATED_PASS" if verdict.advance else verdict.decision)):
        raise ValueError("physical G2 verdict mismatch")


def _initial_facts(sample: dict[str, Any], binding: dict[str, Any], report: dict[str, Any],
                   result: dict[str, Any], cell_id: str) -> None:
    data = sample["initial"]
    goal, = data["goals"]
    if goal["allowed_incidental"] or data["bounds"] is not None or goal != binding["goal"]:
        raise ValueError("unsupported target")
    features = tuple(Feature(f["role"], f["source"], f["net"], f["layer"], f["datatype"],
                             tuple((x, y) for x, y in f["points"]), tuple(Instance(**p) for p in f["path"]),
                             tuple(f["actions"]), f["protected"]) for f in data["features"])
    typed: dict[str, Any] = dict(goal, roles=tuple(goal["roles"]), allowed_incidental=(),
                 window=Rect(**goal["window"]), interval=Interval(**goal["interval"]))
    scene = Scene(data["rule_bundle"], data["dbu_pm"], features, (Goal(**typed),),
                  None, data["edit_step"], data["max_delta"], data["max_actions"])
    registry = binding["registry"]
    key = scene_signature(scene, GridPolicy(**registry["grid"]), registry["version"])
    if _encode(asdict(key)) != _encode(sample["placement"]["key"]):
        raise ValueError("different geometry")
    rule = DevelopmentRule(**binding["rule"])
    target = Target(target_id=cell_id, object_roles=typed.pop("roles"), **typed)
    markers = tuple(_target_marker(_marker(m, scene, rule)) for m in report["markers"])
    actual = asdict(admit_markers(Scenario((target,)), markers))
    if any(_encode(result[k]) != _encode(actual[k]) for k in ("status", "reason", "goals", "incidental")):
        raise ValueError("G1 replay mismatch")


def _check_physical(root: Path, inventory: dict[str, str], side: str, row: dict[str, Any],
                    task: TaskArchive) -> None:
    i = int(side == "second")
    admission = _original(root, inventory, f"{side}/admission-v{i}-t0.json")
    ready = admission["ready"]
    groups: dict[str, list[str]] = {}
    for event in row["events"]:
        groups.setdefault(event["request"]["event_id"], []).append(event["state"])
    if (type(row["query"]["queries_used"]) is not int or row["query"]["queries_used"] != 1
            or any(g != ["reserved", "charged", "started", "completed"] for g in groups.values())):
        raise ValueError("unconfirmed query or charge")
    steps = row["steps"]
    if (len(steps) != i + 1 or row["parent"] != ready["parent"]["report"]
            or row["policy"] != ready["parent"]["policy"] or row["rule"] != ready["binding"]["rule"]
            or (i and (steps[0]["result"]["goals"][0]["reason"] != "wrong_site"
                        or steps[1]["previous_failure"] != steps[0]["result"]["reason"]
                        or steps[1]["parent_revision"] != 0))):
        raise ValueError("wrong revision or changed parent")
    for n, step in enumerate(steps):
        base = f"{side}/v{n}"
        stage = base + "/attempt-0/initial"
        sample = _original(root, inventory, base + "/sample.json")
        placement, result = sample["placement"], step["result"]
        report = _original(root, inventory, stage + "/report.json")
        if (step["attempt_id"] != 0 or step["revision"] != n
                or result["status"] != ("ADMITTED" if n == i else "REJECTED")
                or placement["key"]["digest"] != step["signature"] or not placement["allowed"]
                or placement["split"] != "development" or sample["initial"] != placement["sample"]["scene"]
                or placement["sample"]["input_digest"] != step["input_digest"]
                or inventory.get(stage + "/layout.gds") != result["gds_sha256"]
                or inventory.get(stage + "/report.json") != result["report_sha256"]
                or result["verification_id"] != result["report_sha256"] or report["gds"] != result["gds_sha256"]
                or report["charge"] != step["charges"][-1] or report["exit_code"] or report["scope"] != "full"):
            raise ValueError("missing or changed G1 evidence")
        _initial_facts(sample, admission["slot"]["binding"], report, result,
                       result["goals"][0]["target_id"])
        baseline = sample["baseline"]
        for key in ("gds", "report"):
            if inventory.get(str(Path(baseline[key]).relative_to(root))) != baseline[key + "_sha256"]:
                raise ValueError("missing baseline")
    turn = row["decision"]
    request = turn["request"]
    original = Request(frozen=turn["frozen"], phase="act", grammar=request.get("grammar"),
                       messages=tuple(Message(**m) for m in request["messages"]))
    choice = decode(json.loads(turn["response"], object_pairs_hook=unique_fields), "act")
    decoded = RecordedDecision(outcome="ANSWERED", state="completed", reason="", frozen=original.frozen,
                               request=original, response=turn["response"], decision=choice,
                               usage=turn["usage"], seconds=turn["seconds"], event_id=turn["event_id"]).sealed()
    if (_encode(turn) != _encode(decoded) or not any(
            e["request"]["input_digest"] == original.digest and e["request"]["resource"] == "api"
            and e["request"]["event_id"] == turn["event_id"] and e["state"] == "completed"
            for e in row["events"])):
        raise ValueError("unbound original Actor decision")
    if task.status != "STOPPED":
        if not choice.program or choice.kind != "edit":
            raise ValueError("missing Actor program")
        _physical_candidate(row, task)


def _physical_task(root: Path, inventory: dict[str, str], side: str) -> TaskArchive:
    name = f"{side}/worker/archive.json"
    row = _original(root, inventory, name)
    for path, pin in row["artifacts"].items():
        if inventory.get(str(Path(path).relative_to(root))) != pin:
            raise ValueError("unbound physical proof")
    task = TaskArchive(row["task_id"], row["status"], root / name, inventory[name])
    _check_physical(root, inventory, side, row, task)
    return task


def physical_report(plan: BatchPlan, root: Path, inventory: dict[str, str]) -> CoverageReport:
    return _read_pair(plan, root, inventory, None)[0]


def _read_pair(plan: BatchPlan, root: Path, inventory: dict[str, str],
               order: tuple[str, ...] | None) -> tuple[CoverageReport, tuple[str, ...]]:
    if (inventory_of(root) != inventory
            or _encode(_original(root, inventory, "plan.json")) != _encode(asdict(plan))):
        raise ValueError("physical inventory or plan mismatch")
    slots = {p.seed.task_id: side for p, side in zip(plan.selected, ("first", "second"), strict=True)}
    if order is not None and Counter(order) != Counter(tuple(slots)):
        raise ValueError("invalid replay order")
    completed: SimpleQueue[TaskArchive] = SimpleQueue()

    def collect(key: str) -> None:
        task = _physical_task(root, inventory, slots[key])
        if task.task_id != key:
            raise ValueError("foreign slot")
        completed.put(task)

    with ThreadPoolExecutor(max_workers=1 if order else 2, thread_name_prefix="physical-read") as pool:
        tuple(pool.map(collect, order or tuple(slots)))
    archives = tuple(completed.get() for _ in slots)
    report = summarize_batch(plan, archives)
    if any(t.run_id != root.name for t in report.tasks):
        raise ValueError("foreign run")
    return report, tuple(a.task_id for a in archives)


def _evidence(report: CoverageReport, archive: EvidenceArchive,
              formal: bool) -> tuple[tuple[str, tuple[str, ...]], ...]:
    refs = []
    for number, task in enumerate(report.tasks, 1):
        row = read_archive(task.archive)
        if task.archive.status == "STOPPED":
            continue
        before, after = row["parent"], row["candidate"]
        original = ArtifactRef("parent.gds", before["gds_sha256"])
        candidate = ArtifactRef("candidate.gds", after["gds_sha256"])
        check = ArtifactRef("report.json", after["report_sha256"])
        name = f"evidence-{number:05d}"
        lo, hi = row["query"]["target"]["interval"]
        record = EvidenceRecord(name, task.run_id, task.task_id, task.steps[-1].revision, 0,
                                "wide", "development", formal, True, original, candidate, check,
                                after["rule_bundle"], row["action"]["kind"], (lo, hi), "DBU",
                                row["verification"]["hard_status"], "passed" if task.completed else "failed")
        archive.seal(record, {original.path: read_proof(Path(before["gds"]), original.sha256),
                              candidate.path: read_proof(Path(after["gds"]), candidate.sha256),
                              check.path: read_proof(Path(after["report"]), check.sha256)})
        refs.append((task.task_id, (name,)))
    return tuple(refs)


def _learn(context: LearnContext, task: TaskArchive) -> ProposerDecision:
    """One observation cannot establish a rule. Route new-location disputes to review."""
    row = read_archive(task)
    if context.inputs[0] != task.digest or context.view_id != row["snapshot"] or context.task_id != task.task_id:
        raise ValueError("foreign learning context")
    if context.terminal == "STOPPED" and not context.actions:
        return ProposerDecision("no_update", "No verified edit was attempted", ())
    if not context.actions or not context.evidence:
        raise ValueError("missing task evidence")
    verdict = row["verdict"]
    if context.terminal == "REJECTED" and verdict["reason"] == "new_location" and verdict["added"] > 0:
        return ProposerDecision("dispute", "New location after the recorded edit requires a controlled comparison",
                                context.evidence)
    if context.terminal == "SIMULATED_PASS" and verdict["task_complete"] and not verdict["added"]:
        return ProposerDecision("no_update", "Single simulated success lacks independent confirmation",
                                context.evidence)
    raise ValueError("unsupported learning outcome")


def close_physical(plan: BatchPlan, root: Path, inventory: dict[str, str], output: Path,
                   *, manifest: str | None = None) -> Replay:
    """Process external W09/W10 archives without modifying the read-only opening store."""
    return _close(plan, root, inventory, output, manifest, None)


def _close(plan: BatchPlan, root: Path, inventory: dict[str, str], output: Path, manifest: str | None,
           prior: dict[str, Any] | None) -> Replay:
    reverse = tuple(reversed(prior["finished"])) if prior else None
    report, finished = _read_pair(plan, root, inventory, reverse)
    if manifest is not None:
        actual = _formal_inputs(root, manifest, plan, inventory, report)
        if prior is None:
            finished = actual
    if reverse and reverse != finished:
        raise ValueError("replay order not observed")
    if output.resolve() != output or output.is_relative_to(root):
        raise ValueError("output must be independent")
    evidence = EvidenceArchive(output / "proofs")
    permits = tuple(LearningPermit(t.task_id, ("learn", "dispute"), True) for t in report.tasks)
    permits += tuple(LearningPermit(f"evidence-{i:05d}", ("learn",), True) for i in (1, 2))
    policy = SettlementPolicy("publisher", WriterPolicy(("publisher",), 0), CoordinatorPolicy(),
                              FactRegistry({}, frozenset()), evidence, permits)
    private, request = _copy_opening(plan, ObjectStore(root / "memory"), policy, output)
    archives = {t.task_id: t.archive for t in report.tasks}

    proposals: dict[str, Any] = {}
    new_learn = 0

    def learn(context: LearnContext) -> ProposerDecision:
        nonlocal new_learn
        key = context.task_id
        if prior is None:
            new_learn += 1
            choice = _learn(context, archives[key])
        else:
            raw = prior["proposals"][key]
            choice = ProposerDecision(raw["operation"], raw["reason"], tuple(raw["citations"]))
        proposals[key] = asdict(choice)
        return choice

    publisher = Publisher(private, request, policy, learn, _evidence(report, evidence, manifest is not None))
    settled = settle_batch(plan, tuple(archives[k] for k in finished), publisher, BatchLedger())
    if not settled.settled or settled.calls != (1, 1):
        raise ValueError("incomplete joint settlement")
    queues = route_feedback(report, (), FeedbackPolicy(1, 2))
    stop = StopPolicy(2, 1, 1, Funds(1, 0, 1, 1, 1, 1))
    decision = next_batch(settled, report, queues, stop, _remaining(report, settled.calls))
    prefix = seal_prefix(output / "prefix.json", (decision,), private, policy.registry)
    costs = []
    for task, calls, receipt in zip(report.tasks, settled.calls, settled.receipts, strict=True):
        raw = read_archive(task.archive)
        costs.append(dict(task_id=task.task_id, **task.spent, tokens=raw["decision"]["usage"],
                          generation=sum(s.cost.generation for s in task.steps),
                          initial=sum(s.cost.initial for s in task.steps),
                          baseline=sum(s.cost.baseline for s in task.steps),
                          query=raw["query"]["queries_used"], candidate=int(raw.get("candidate") is not None),
                          learn=calls, settlement=1, settlement_event=receipt.event_id, status=receipt.status))
    explore = None
    if manifest:
        record = _original(root, inventory, "explore.json")
        explore = dict(api=sum(e["state"] == "charged" for e in record["events"]),
                       tokens=record["usage"], archive=plan.archive)
    index = dict(version=1, root=str(root), manifest=manifest, accepted=False, pid=os.getpid(),
                 inventory=inventory, finished=finished, workers=1 if prior else 2,
                 purpose="replay" if prior else ("pending_review" if manifest else "historical"),
                 proposals=proposals, new_learn=new_learn, costs=costs, explore=explore,
                 prefix=str(prefix.ref), digest=prefix.digest, outputs=inventory_of(output))
    if inventory_of(root) != inventory:
        raise ValueError("changed originals")
    with (output / "index.json").open("xb") as stream:
        stream.write(_encode(index))
        stream.flush()
        os.fsync(stream.fileno())
    return Replay(prefix, decision, finished)


def restore_joint(index: Path, expected: str) -> Prefix:
    """The caller supplies an independently retained index pin, never one read from the index."""
    data = _original(index.parent, {index.name: expected}, index.name)
    storage = index.parent
    if (index.name != "index.json" or data["version"] != 1 or data["prefix"] != str(storage / "prefix.json")
            or inventory_of(Path(data["root"])) != data["inventory"]
            or inventory_of(storage) != dict(data["outputs"], **{"index.json": expected})):
        raise ValueError("joint evidence changed")
    prefix = restore_prefix(Path(data["prefix"]), data["digest"])
    bound = bind(prefix.binding(FactRegistry({}, frozenset())), ObjectStore(storage / "memory"), None)
    if (bound.status != "LOADED" or bound.commit_id != prefix.state["commit"]
            or bound.snapshot_sha256 != prefix.state["snapshot"]["sha256"]
            or prefix.state["memory"] != str(storage / "memory")):
        raise ValueError("cannot restore joint snapshot")
    return prefix


def replay_joint(plan: BatchPlan, index: Path, expected: str, output: Path) -> Replay:
    """Consume recorded decisions once, with one worker in reverse observed order."""
    before = restore_joint(index, expected)
    prior = _original(index.parent, {index.name: expected}, index.name)
    if prior["workers"] != 2 or output.is_relative_to(index.parent):
        raise ValueError("not a two-worker source")
    result = _close(plan, Path(prior["root"]), prior["inventory"], output, prior["manifest"], prior)
    original, repeated = (p.state["batches"][0] for p in (before, result.prefix))
    a, b = (row.pop("receipts") for row in (original, repeated))
    keys = ("event_id", "request_digest", "status", "reason", "snapshot_id")
    if (original != repeated or [[r[k] for k in keys] for r in a] != [[r[k] for k in keys] for r in b]
            or json.loads((output / "index.json").read_bytes())["costs"] != prior["costs"]):
        raise ValueError("different settlement or accounting")
    restore_joint(index, expected)
    return result
