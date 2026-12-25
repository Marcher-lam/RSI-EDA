"""Wide development worker. Only fixed offline recordings may reach the Actor."""
import ast
import json
from tempfile import mkdtemp
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from rsi_eda.actor.request import Program
from rsi_eda.actor.session import Answer, ApiBudget, Request, Session, ask
from rsi_eda.gates.g2 import judge
from rsi_eda.memory.binding import Binding, BindingRequest, bind
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.match import Contributor, LocalFacts, Target
from rsi_eda.memory.retrieval import SUPPORTED_STRATEGIES, Retrieval
from rsi_eda.repair.diagnose import Opening
from rsi_eda.repair.guidance import Focus, FocusResult, Observation, query_focus
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.measure import measure
from rsi_eda.tools.preview import Parent
from rsi_eda.tools.rules import RuleBundle, RuleEntry
from rsi_eda.wide.admission import AdmissionTrace, Initial, verify_trace
from rsi_eda.runtime.budget import reserve
from rsi_eda.wide import mechanism, transfer
from rsi_eda.wide.mechanism_backend import Action, _evidence, box, edit_mechanism
from rsi_eda.wide.transfer_backend import TransferEnvironment, edit_transfer
from rsi_eda.wide.allocation import BatchPlan


@dataclass(frozen=True)
class RecordedActor:
    request: BindingRequest
    store: ObjectStore
    responses: tuple[tuple[str, Answer], ...]


@dataclass(frozen=True)
class RecordedService:
    response: Answer

    def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
        return lambda: self.response


@dataclass(frozen=True)
class TaskArchive:
    task_id: str
    status: str
    path: Path
    digest: str
    error: str = ""


def _lock(plan: BatchPlan, actor: RecordedActor) -> Binding:
    request = actor.request
    previous = plan.previous
    if (request.mode != "repair" or not request.snapshot_ref or request.allow_empty_fallback
            or request.view_id is not None or request.view_sha256 is not None
            or request.retrieval_strategy not in SUPPORTED_STRATEGIES
            or request.snapshot_ref.sha256 != previous.snapshot_digest
            or request.expected_commit != previous.commit):
        raise ValueError("unbound wide snapshot")
    locked = bind(request, actor.store, None)
    if (locked.status != "LOADED" or locked.commit_id != previous.commit
            or locked.snapshot_sha256 != previous.snapshot_digest):
        raise ValueError("invalid wide snapshot")
    return locked


def _query(initial: Initial, locked: Binding) -> FocusResult:
    parent, env = initial.parent, initial.env
    scene, report = parent.scene, parent.report
    rule, goal = env.rule, initial.binding.goal
    proof = _evidence(report, scene, initial.binding.material.top, env)
    objects = {f.role: ObjectView(f.role, f.layer, f.datatype, box(f), source=f.source,
                                  editable=bool(f.actions), protected=f.protected,
                                  polygon=len(f.points) != 4) for f in scene.features}
    rules = RuleBundle(rule.digest, rule.digest, {
        rule.name: RuleEntry(f"spacing >= {rule.spacing_dbu}", "DBU"),
    })
    opening = Opening(parent=Parent(report.gds_sha256, objects), report=proof, rules=rules)
    interval = goal.interval
    if interval is None:
        raise ValueError("missing interval")
    target = Target(report.gds_sha256, report.report_sha256, env.charge.revision,
                    "target", (interval.lo, interval.hi), goal.rule)
    side = next(f for f in scene.features if f.role == goal.roles[1])
    shared = [f for f in scene.features if f.source == side.source]
    metal = [f for f in scene.features if (f.layer, f.datatype) == (rule.layer, rule.datatype)]
    contributors = tuple(Contributor(f.net, (box(f).y0, box(f).y1)) for f in metal)
    facts = LocalFacts(
        target.revision, target.parent_digest, target.report_digest, rule.digest, rule.name,
        scene.dbu_pm, {rule.digest: scene.dbu_pm}, frozenset(),
        env.template.source.origin == "development", goal.relation, env.template.spec.complexity,
        side.net, contributors, side.protected, any(f.protected for f in shared),
        all(bool(f.actions) for f in shared), {},
    )
    targets = tuple(f"{loc.rule}@{loc.key}" for loc in parent.policy.targets)
    focus = Focus(parent.policy.targets[0].key, target, facts)
    calls: list[dict[str, object]] = []
    # Preserve mandatory W16 post-edit measurements. A polygon's box is never
    # treated as its contour to justify a recommendation.
    if isinstance(initial.sample, mechanism.ResolvedScene):
        nets = {f.role: f.net for f in metal}
        groups = tuple(tuple(f.role for f in metal if f.net == nets[r]) for r in goal.roles)
        # All W16 edits leave Y unchanged, so the two verification spans are known.
        extent = (max(min(objects[n].bounds.y0 for n in group) for group in groups),
                  min(max(objects[n].bounds.y1 for n in group) for group in groups))
        required = 1 if target.interval == extent else 2
        available = env.ledger.balance("measure").remaining
        if available < required:
            raise ValueError("missing mandatory measurement budget")
        if not locked.entries or available == required:
            return query_focus(locked, opening, targets, focus, 1)
        charge = replace(env.charge, resource="measure", purpose="wide-guidance",
                         event_id=env.charge.event_id + "/observe", input_digest=target.parent_digest)
        meter = reserve(env.ledger, charge)
        operation = meter.start(lambda _: measure)
        try:
            measured = operation("spacing", objects, interval, groups)
        except BaseException as exc:
            meter.fail(type(exc).__name__)
            raise
        meter.complete()
        focus = replace(focus, observations=(Observation("gap_dbu", "spacing", groups, side.role),))
        calls.append({
            "tool": "measure", "arguments": ("spacing", target.interval, groups), "keywords": {},
            "reply": {"outcome": "done", "value": {
                **asdict(measured), "revision": None, "parent_digest": target.parent_digest,
            }},
        })
    return query_focus(locked, opening, targets, focus, 1, calls)


def _visible(initial: Initial, found: Retrieval) -> str:
    parent, env = initial.parent, initial.env
    return json.dumps({
        "mode": "wide", "task_id": env.charge.task_id, "parent": parent.report.gds_sha256,
        "targets": [f"{t.rule}@{t.key}" for t in parent.policy.targets],
        "rule": asdict(env.rule), "dbu_pm": parent.scene.dbu_pm,
        "objects": [asdict(f) for f in parent.scene.features],
        "max_delta": env.max_delta, "bounds": asdict(env.bounds),
        "guidance": {"suggestions": [asdict(x) for x in found.suggestions],
                     "pending": [asdict(q) for q in found.pending],
                     "reminders": [asdict(r) for r in found.reminders]},
    }, sort_keys=True)


def _literal_action(program: Program, initial: Initial) -> Action:
    """Decode two fixed recording statements as data. Never execute model code."""
    if len(program.source.encode()) > 1024 or not program.basis:
        raise ValueError("recorded edit basis required")
    statements = ast.parse(program.source).body
    if (len(statements) != 2 or not isinstance(statements[0], ast.Expr)
            or not isinstance(statements[1], ast.Expr)):
        raise ValueError("expected one recorded edit and verify")
    edit, verify = statements[0].value, statements[1].value
    if (not isinstance(edit, ast.Call) or not isinstance(edit.func, ast.Name)
            or edit.func.id != "edit" or edit.keywords or len(edit.args) != 3
            or not isinstance(verify, ast.Call) or not isinstance(verify.func, ast.Name)
            or verify.func.id != "verify" or verify.args or verify.keywords):
        raise ValueError("unsupported recording")
    role, kind, delta = edit.args
    if (not isinstance(role, ast.Constant) or type(role.value) is not str
            or not isinstance(kind, ast.Constant) or type(kind.value) is not str
            or role.value + ".delta" not in program.basis.parameters
            or program.basis.target not in {f"{t.rule}@{t.key}" for t in initial.parent.policy.targets}):
        raise ValueError("edit outside declared basis")
    sign = 1
    if isinstance(delta, ast.UnaryOp) and isinstance(delta.op, ast.USub):
        sign, delta = -1, delta.operand
    if not isinstance(delta, ast.Constant) or type(delta.value) is not int:
        raise ValueError("literal integer delta required")
    return Action(role.value, kind.value, sign * delta.value, initial.parent.report.gds_sha256, 1)


def _simulate(initial: Initial, program: Program, out: Path, data: dict[str, object]) -> str:
    env = replace(initial.env, out=out)
    source = sha256(program.source.encode()).hexdigest()
    charge = replace(env.charge, resource="program", purpose="recorded-edit", input_digest=source,
                     event_id=env.charge.event_id + "/program")
    permit = reserve(env.ledger, charge)
    decode = permit.start(lambda _: _literal_action)
    try:
        action = decode(program, initial)
    except BaseException as exc:
        permit.fail(type(exc).__name__)
        raise
    permit.complete()
    data.update(action=asdict(action))
    parent = initial.parent
    if isinstance(initial.sample, mechanism.ResolvedScene):
        candidate = edit_mechanism(initial.sample, action, parent, env)
    elif isinstance(initial.binding, transfer.Binding):
        candidate = edit_transfer(initial.sample, action, parent, TransferEnvironment(env, initial.binding))
    else:
        raise ValueError("mismatched backend")
    verdict = judge(candidate.verification, parent.policy)
    outcome = asdict(replace(verdict, delta=None))
    if verdict.delta is not None:
        outcome["delta"] = {
            name: [{**asdict(loc), "count": n} for loc, n in sorted(items.items(), key=lambda p: p[0])]
            for name, items in vars(verdict.delta).items()
        }
    data.update(candidate=asdict(candidate.report), verification=asdict(candidate.verification),
                verdict=outcome)
    return "SIMULATED_PASS" if verdict.advance else verdict.decision


def _run(trace: AdmissionTrace, locked: Binding, responses: dict[str, Answer]) -> TaskArchive:
    task = trace.slot.pick.seed.task_id
    verify_trace(trace)
    out = trace.slot.binding.out / "worker"
    ready = trace.ready
    status = "NOT_ADMITTED"
    data: dict[str, object] = {
        "task_id": task, "mode": "wide", "reserved": asdict(trace.slot.pick.reserved), "commit": locked.commit_id,
        "snapshot": locked.snapshot_sha256, "snapshot_id": locked.snapshot_id,
        "binding_mode": locked.mode, "strategy": locked.retrieval_strategy,
        "steps": [asdict(s) for s in trace.steps], "decision": None, "online_calls": 0,
        "submission": "NOT_REQUESTED", "accepted": False,
    }
    try:
        out.mkdir()
    except OSError as exc:
        out = Path(mkdtemp(prefix="unverified-", dir=out.parent))
        status = "UNVERIFIED"
        data["error"] = f"output: {exc}"
    else:
        if ready is None:
            return _seal(trace, status, data, out)
        status = "UNVERIFIED"
        try:
            env = ready.env
            data.update(parent=asdict(ready.parent.report), policy=asdict(ready.parent.policy),
                        rule=asdict(env.rule), charge=asdict(env.charge))
            reserved = trace.slot.pick.reserved
            if (not reserved.api or not reserved.candidate or env.ledger.remaining_seconds <= 0
                    or env.ledger.balance("api").remaining < 1
                    or env.ledger.balance("program").remaining < 1
                    or env.ledger.balance("drc").remaining < 1):
                raise ValueError("task budget exhausted")
            focus = _query(ready, locked)
            found = focus.result
            data.update(query=asdict(found), observations=focus.observations)
            session = Session(RecordedService(responses[task]), "wide-offline-recording")
            data["session"] = session.frozen.sealed()
            charge = replace(env.charge, resource="api", purpose="wide-act",
                             event_id=env.charge.event_id + "/wide-act")
            decision = ask(session, _visible(ready, found), ApiBudget(env.ledger, charge))
            data["decision"] = decision.sealed()
            request = decision.decision
            visible = {key for item in found.suggestions for key in (item.short_id, item.experience_id)}
            visible.update(item.experience_id for item in found.reminders)
            refs = request.references if request else ()
            data.update(cited=[x for x in refs if x in visible], unavailable=[x for x in refs if x not in visible])
            if decision.outcome == "ANSWERED" and request and request.kind == "stop":
                status = "STOPPED"
            elif decision.outcome == "ANSWERED" and request and request.kind == "edit" and request.program:
                if request.submit:
                    data["submission"] = "SIMULATED"
                status = _simulate(ready, request.program, out, data)
        except Exception as exc:
            data["error"] = f"{type(exc).__name__}: {exc}"
    return _seal(trace, status, data, out)


def _seal(trace: AdmissionTrace, status: str, data: dict[str, object], out: Path) -> TaskArchive:
    task = trace.slot.pick.seed.task_id
    ready = trace.ready
    events = ready.env.ledger.events if ready else ()
    spent = {k: sum(e.state == "charged" and e.request.resource == k for e in events)
             for k in ("api", "drc", "measure", "program", "preview", "sanity")}
    if ready is None:
        spent["drc"] = sum(s.cost.baseline + s.cost.initial for s in trace.steps)
    step = trace.steps[-1]
    identity = trace.slot.binding.out / f"admission-v{step.revision}-t{step.attempt_id}.json"
    artifacts = {str(identity): sha256(identity.read_bytes()).hexdigest()}
    verify_trace(trace)
    if ready:
        report = ready.parent.report
        for path, expected in ((report.gds, report.gds_sha256), (report.report, report.report_sha256)):
            if not path.is_file() or path.is_symlink() or sha256(path.read_bytes()).hexdigest() != expected:
                status = "UNVERIFIED"
                data["error"] = "parent proof changed"
            else:
                artifacts[str(path)] = expected
    for path in out.glob("candidate-*/*"):
        if path.is_file() and not path.is_symlink():
            artifacts[str(path)] = sha256(path.read_bytes()).hexdigest()
    candidate = data.get("candidate")
    if isinstance(candidate, dict) and any(
        artifacts.get(str(candidate[k])) != candidate[k + "_sha256"] for k in ("gds", "report")
    ):
        status = "UNVERIFIED"
        data["error"] = "candidate proof changed"
    data["artifacts"] = artifacts
    data.update(status=status, events=[asdict(e) for e in events], spent=spent)
    body = json.dumps(data, default=str, sort_keys=True).encode()
    path = out / "archive.json"
    with path.open("xb") as stream:
        stream.write(body)
    return TaskArchive(task, status, path, sha256(body).hexdigest())


def run_admitted(plan: BatchPlan, admissions: tuple[AdmissionTrace, ...],
                 actor: RecordedActor, workers: int) -> tuple[TaskArchive, ...]:
    if (type(workers) is not int or not 1 <= workers <= plan.policy.workers
            or tuple(t.slot.pick for t in admissions) != plan.selected
            or any(t.plan != plan for t in admissions)):
        raise ValueError("invalid wide plan")
    locked = _lock(plan, actor)
    responses = dict(actor.responses)
    if len(responses) != len(actor.responses):
        raise ValueError("duplicate recording")
    ledgers = set()
    for trace in admissions:
        if trace.ready:
            ledger = trace.ready.env.ledger
            task = trace.slot.pick.seed.task_id
            initial_charges = tuple(c for s in trace.steps for c in s.charges)
            booked = tuple(e.request for e in ledger.events if e.state == "charged")
            if (not initial_charges or booked != initial_charges
                    or trace.result.status != "ADMITTED" or ledger in ledgers
                    or any(e.request.task_id != task for e in ledger.events)):
                raise ValueError("task ledger or admission mismatch")
            ledgers.add(ledger)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [(t, pool.submit(_run, t, locked, responses)) for t in admissions]
        results = []
        for trace, future in jobs:
            try:
                results.append(future.result())
            except Exception as exc:
                # Even a storage failure must not discard another task's sealed outcome.
                results.append(TaskArchive(trace.slot.pick.seed.task_id, "UNSEALED",
                                           trace.slot.binding.out / "worker/archive.json", "", str(exc)))
        return tuple(results)
