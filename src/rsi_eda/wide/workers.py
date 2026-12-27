"""Independent admitted tasks with distinct recording, loopback and external entries."""
import ast
import json
import math
import re
from tempfile import mkdtemp
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import klayout.db as db

from rsi_eda.actor.dispatch import Binding as EditBinding
from rsi_eda.actor.dispatch import Context, EditLock, EditScope, Workspace, run_bound_edit
from rsi_eda.actor.interpreter import Limits as ProgramLimits
from rsi_eda.actor.model_service import (
    FLASH_INPUT_LIMIT, Approval, DeepSeekApproval, DeepSeekRoute, DeepSeekService, DispatchGate,
    LocalRoute, LocalService,
)
from rsi_eda.actor.request import Program
from rsi_eda.actor.session import Answer, ApiBudget, Request, Session, ask
from rsi_eda.block.permissions import BLOCK_METAL_LAYERS, BLOCK_VIA_LAYERS
from rsi_eda.gates.g2 import judge
from rsi_eda.gates.locations import Location
from rsi_eda.gates.pair_checks import Endpoint
from rsi_eda.memory.binding import Binding, BindingRequest, bind
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.match import Contributor, LocalFacts, Target
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.retrieval import SUPPORTED_STRATEGIES, PendingItem, Reminder, Retrieval
from rsi_eda.repair.diagnose import Opening
from rsi_eda.repair.guidance import Focus, FocusResult, Observation, query_focus
from rsi_eda.tools.expand import Candidate
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.measure import measure
from rsi_eda.tools.preview import Draft, Parent
from rsi_eda.tools.preview import Limits as ViewLimits
from rsi_eda.tools.rules import RuleBundle, RuleEntry
from rsi_eda.wide.admission import AdmissionTrace, Initial, Slot, verify_trace
from rsi_eda.runtime.budget import Ledger, Resource, reserve
from rsi_eda.wide import mechanism, transfer
from rsi_eda.wide.catalog import register_template
from rsi_eda.wide.mechanism_backend import Action, _evidence, box, edit_mechanism
from rsi_eda.wide.mechanism_backend import Parent as AdmittedParent
from rsi_eda.wide.transfer_backend import TransferEnvironment, edit_transfer
from rsi_eda.wide.allocation import BatchPlan, Funds, plan_batch
from rsi_eda.wide.explore import CellProposals
from rsi_eda.wide.signature import Feature


@dataclass(frozen=True)
class ConnectionIntent:
    """Registered transfer partition, keyed to one admitted revision."""
    task_id: str
    revision: int
    material_digest: str
    template_digest: str
    parent_digest: str
    components: tuple[tuple[str, ...], ...]
    nonconductive: tuple[str, ...]


@dataclass(frozen=True)
class ConnectionBinding:
    """The trusted operator supplies the independent pin, never the Actor response."""
    intent: ConnectionIntent
    expected_sha256: str


@dataclass(frozen=True)
class RecordedActor:
    request: BindingRequest
    store: ObjectStore
    responses: tuple[tuple[str, Answer], ...]
    connections: tuple[ConnectionBinding, ...] = field(default=(), kw_only=True)


@dataclass(frozen=True)
class WorkerFunds(Funds):
    """Extend W08's additive reservation before W09 seals any slot."""
    preview: int = 0
    program: int = 0
    measure: int = 0

    def __add__(self, other: Funds) -> "WorkerFunds":
        return WorkerFunds(**{key: value + getattr(other, key, 0) for key, value in asdict(self).items()})

    def __radd__(self, other: Funds) -> "WorkerFunds":
        return self + other


def reserve_workers(plan: BatchPlan, *, previews: int) -> BatchPlan:
    """The two registered W10 base cells. Only the transfer slot may be revised."""
    demands = plan.policy.demands
    if (tuple(d.kind for d in demands) != ("mechanism", "transfer") or plan.skipped
            or any(d.base != 1 or d.goal != 1 or d.cost.api != 1 for d in demands)
            or tuple(d.cell for d in demands) != tuple(p.cell for p in plan.selected)):
        raise ValueError("expected two frozen W10 base cells")
    policy = replace(plan.policy, demands=tuple(
        replace(d, cost=WorkerFunds(**asdict(replace(d.cost, generation=i, initial=i)),
                                    preview=1, program=1, measure=2))
        for i, d in enumerate(demands, 1)
    ))
    total = WorkerFunds(**asdict(plan.remaining), preview=previews, program=2, measure=4)
    cells = CellProposals(tuple(d.cell for d in demands), (), plan.archive)
    chosen = plan_batch(plan.previous, cells, policy, total)
    return replace(chosen, spent=WorkerFunds(), reserved=chosen.reserved if chosen.selected else WorkerFunds())


def _quotas(funds: Funds) -> dict[Resource, int]:
    if not isinstance(funds, WorkerFunds):
        raise ValueError("missing program or preview reservation")
    return {"api": funds.api, "program": funds.program, "preview": funds.preview,
            "drc": funds.baseline + funds.initial + funds.candidate, "measure": funds.measure}


@dataclass(frozen=True, init=False)
class WorkerAccounts:
    """The batch ledger and the exact task ledgers supplied to admission."""

    plan: BatchPlan
    group: Ledger
    tasks: tuple[Ledger, ...]

    def __init__(self, plan: BatchPlan, *, seconds: float, api_timeout: float) -> None:
        held = WorkerFunds()
        for pick in plan.selected:
            funds = pick.reserved
            if (not isinstance(funds, WorkerFunds) or funds.preview != 1 or funds.api != 1
                    or funds.program != 1 or funds.measure != 2 or funds.candidate != 1):
                raise ValueError("wrong task reservation")
            held += funds
        if (held != plan.reserved or not isinstance(plan.remaining, WorkerFunds)
                or not held.fits(plan.remaining) or not 0 < api_timeout <= seconds or not math.isfinite(seconds)):
            raise ValueError("invalid batch reservation")
        group = Ledger(plan.policy.batch_id, _quotas(held), seconds=seconds)
        tasks = tuple(Ledger(p.seed.task_id, _quotas(p.reserved), parent=group,
                             seconds=seconds, api_timeout=api_timeout) for p in plan.selected)
        object.__setattr__(self, "plan", plan)
        object.__setattr__(self, "group", group)
        object.__setattr__(self, "tasks", tasks)


@dataclass(frozen=True)
class IsolatedRecords(RecordedActor):
    accounts: WorkerAccounts
    route: LocalRoute


@dataclass(frozen=True)
class LocalActor:
    request: BindingRequest
    store: ObjectStore
    accounts: WorkerAccounts
    route: LocalRoute
    approvals: tuple[tuple[str, Approval], ...]
    secret: str = field(default="", repr=False)
    connections: tuple[ConnectionBinding, ...] = field(default=(), kw_only=True)


@dataclass(frozen=True)
class DeepSeekActor:
    """The operator supplies a fresh external grant per visible request and an ephemeral credential."""
    request: BindingRequest
    store: ObjectStore
    accounts: WorkerAccounts
    route: DeepSeekRoute
    approvals: tuple[tuple[str, DeepSeekApproval], ...]
    secret: str = field(repr=False, kw_only=True)
    input_limit: int = field(default=FLASH_INPUT_LIMIT, kw_only=True)
    connections: tuple[ConnectionBinding, ...] = field(default=(), kw_only=True)


@dataclass(frozen=True)
class _ExternalTask:
    focus: FocusResult
    shown: str
    service: DeepSeekService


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


class ExternalPreflightError(ValueError):
    """Approval failed before dispatch. Keep terminal records for costs already incurred."""

    def __init__(self, reason: str, archives: tuple[TaskArchive, ...]) -> None:
        super().__init__(reason)
        self.archives = archives


def _lock(plan: BatchPlan, actor: RecordedActor | LocalActor | DeepSeekActor) -> Binding:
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


def _opening(initial: Initial) -> Opening:
    parent, env = initial.parent, initial.env
    scene, report = parent.scene, parent.report
    rule = env.rule
    proof = _evidence(report, scene, initial.binding.material.top, env)
    objects = {f.role: ObjectView(f.role, f.layer, f.datatype, box(f), source=f.source,
                                  instance=f.path[0].placement if f.path else None,
                                  editable=bool(f.actions), protected=f.protected,
                                  polygon=len(f.points) != 4) for f in scene.features}
    rules = RuleBundle(rule.digest, rule.digest, {
        rule.name: RuleEntry(f"spacing >= {rule.spacing_dbu}", "DBU"),
    })
    return Opening(parent=Parent(report.gds_sha256, objects), report=proof, rules=rules)


def _query(initial: Initial, locked: Binding) -> FocusResult:
    parent, env = initial.parent, initial.env
    scene, report = parent.scene, parent.report
    rule, goal = env.rule, initial.binding.goal
    opening = _opening(initial)
    objects = opening.parent.objects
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


def _check_miss_text(found: Retrieval, locked: Binding) -> None:
    """Only questions about registered facts and reminders from this view may cross."""
    if not found.pending and not found.reminders:
        return
    rejected = {(r.experience_id, r.revision) for r in found.rejections}
    eligible = [entry for entry in locked.entries if (entry.experience_id, entry.revision) not in rejected]
    if found.pending:
        questions = {f"observe {condition.fact}" for entry in eligible
                     for condition in entry.match.required_observations}
        allowed = {PendingItem("Q" + canonical_digest(q)[:6], q) for q in questions}
        allowed.add(PendingItem("Q-side", "observe proposed_edit_side_is_editable"))
        if not allowed.issuperset(found.pending):
            raise ValueError("unbound pending observation")
    if found.reminders:
        reminders = {Reminder(entry.experience_id, entry.revision, entry.guidance.claim)
                     for entry in eligible if entry.status == "pending"}
        if not reminders.issuperset(found.reminders):
            raise ValueError("unbound diagnostic reminder")


def _guidance(found: Retrieval, locked: Binding) -> dict[str, object]:
    if found.status not in ("hit", "miss") or (found.status == "hit") != bool(found.suggestions):
        raise ValueError("invalid Wide retrieval result")
    visible: dict[str, object] = {
        "status": found.status,
        "suggestions": [asdict(x) for x in found.suggestions],
        "pending": [asdict(q) for q in found.pending],
        "reminders": [asdict(r) for r in found.reminders],
    }
    if found.status == "miss":
        _check_miss_text(found, locked)
        # The retrieval log can include private rejection details and advice to re-query.
        # Wide has already spent its single query. Derive the hint from structured facts.
        reason = "hard_filtered" if found.rejections else "no_visible_match"
        hint = "diagnose locally without experience"
        if found.pending:
            side = any(item.short_id == "Q-side" for item in found.pending)
            reason = "unconfirmed_action_side" if side else "pending_observation"
            hint = "Treat pending observations as unknown. Use only evidence visible on this parent."
        visible.update(miss_reason=reason, follow_up=[
            hint,
            "Compare the visible target edges with the rule in DBU. Check permissions, bounds, "
            "protected objects and all affected placements. If evidence is insufficient, stop.",
        ])
    return visible


def visible_edge_index(features: tuple[Feature, ...]) -> dict[str, dict[str, list[str]]]:
    """Index full, undirected top-level DBU segments. Each occurrence keeps its role."""
    index: dict[str, dict[str, list[str]]] = {}
    for feature in features:
        edges = index.setdefault(f"{feature.layer}/{feature.datatype}", {})
        points = feature.points
        for i, end in enumerate(points):
            start = points[i - 1]  # Include the closing edge.
            if start == end:
                continue
            segment = (start, end) if start < end else (end, start)
            edges.setdefault(str(segment), []).append(feature.role)
    for edges in index.values():
        for roles in edges.values():
            roles.sort()
    return index


def _edge_identities(features: tuple[Feature, ...], semantics: str,
                     connection: ConnectionBinding | None) -> dict[str, dict[str, object]]:
    """Join visible roles to verified intent, never infer a net from a placement or source."""
    sources: dict[str, list[str]] = {}
    nets: dict[str, list[str]] = {}
    for feature in features:
        sources.setdefault(feature.source, []).append(feature.role)
        if semantics == "electrical" and feature.net.strip():
            nets.setdefault(feature.net, []).append(feature.role)
    for table in (sources, nets):
        for cohort in table.values():
            cohort.sort()
    groups: dict[str, list[str]] = {}
    if connection is not None:
        for component in connection.intent.components:
            members = sorted(component)
            groups.update(dict.fromkeys(component, members))
        for role in connection.intent.nonconductive:
            groups[role] = []

    result: dict[str, dict[str, object]] = {}
    for feature in features:
        role = feature.role
        if role in result:
            raise ValueError("conflicting feature role")
        state = "unknown"
        members = []
        if feature.net in nets:
            state, members = "named", nets[feature.net]
        elif role in groups:
            members = groups[role]
            state = "declared" if members else "nonconductive"
        result[role] = {
            "role": role, "source": feature.source, "same_source": sources[feature.source],
            "path": [asdict(instance) for instance in feature.path],
            "net_label": feature.net, "semantics": semantics, "state": state, "members": members,
        }
    return result


def _target_edge_facts(target: Location, rule: mechanism.DevelopmentRule,
                       index: dict[str, dict[str, list[str]]],
                       identities: dict[str, dict[str, object]]) -> dict[str, object]:
    """Decode only the bounded, exact repr of a pair of integer DBU segments."""
    label = f"{target.rule}@{target.key}"
    unknown: dict[str, object] = {"target": label, "status": "unknown", "edges": []}
    if target.rule != rule.name or len(target.key) > 2048:
        return unknown
    coords = re.findall(r"-?[0-9]+", target.key)
    if len(coords) != 8:
        return unknown
    a, b, c, d, e, f, g, h = map(int, coords)
    pair = [((a, b), (c, d)), ((e, f), (g, h))]
    if repr(pair) != target.key or any(start == end for start, end in pair):
        return unknown
    layer = index.get(f"{rule.layer}/{rule.datatype}", {})
    edges = []
    for start, end in pair:
        roles = layer.get(str(tuple(sorted((start, end)))), [])
        status = "multiple" if len(roles) > 1 else "unique" if roles else "unknown"
        edges.append({"edge": (start, end), "roles": roles, "status": status,
                      "identities": [identities[role] for role in roles]})
    result: dict[str, object] = {"target": label, "layer": rule.layer,
                                 "datatype": rule.datatype, "edges": edges}
    if (a == c and e == g and a != e and max(min(b, d), min(f, h)) < min(max(b, d), max(f, h))
            and all(item["status"] == "unique" for item in edges)):
        left, right = (0, 1) if a < e else (1, 0)
        owners = [layer[str(tuple(sorted(segment)))][0] for segment in pair]
        if owners[left] != owners[right]:
            result["x_spacing_dbu"] = dict(left_x=min(a, e), right_x=max(a, e),
                                           left_role=owners[left], right_role=owners[right],
                                           measured=abs(a - e), minimum=rule.spacing_dbu)
    return result


def connections_by_task(plan: BatchPlan, connections: tuple[ConnectionBinding, ...]) -> dict[str, ConnectionBinding]:
    """Reject ambiguous or foreign assignment before dispatch. Each worker checks its own pin."""
    eligible = {p.seed.task_id for p in plan.selected if p.seed.purpose == "transfer"}
    indexed = {c.intent.task_id: c for c in connections}
    if len(indexed) != len(connections) or not eligible.issuperset(indexed):
        raise ValueError("duplicate or foreign connection declaration")
    return indexed


def _connectivity(slot: Slot, parent: AdmittedParent, connection: ConnectionBinding | None) -> dict[str, object]:
    binding, report = slot.binding, parent.report
    template = binding.template
    if isinstance(binding, mechanism.Binding):
        if connection is not None:
            raise ValueError("transfer connection supplied for mechanism")
        return {"net_semantics": "electrical"}
    if connection is None:
        return {"net_semantics": "placement", "status": "unknown"}

    intent = connection.intent
    if (canonical_digest(intent) != connection.expected_sha256
            or intent.task_id != slot.pick.seed.task_id
            or type(intent.revision) is not int or intent.revision != report.charge.revision
            or intent.parent_digest != report.gds_sha256
            or intent.material_digest != binding.material.digest
            or intent.material_digest != template.source.material_digest
            or intent.material_digest != report.material_digest
            or intent.template_digest != template.digest or intent.template_digest != report.registration
            or template.spec.kind != "transfer"
            or template != register_template(template.spec, template.source, binding.permissions)):
        raise ValueError("unbound connection declaration")

    groups, excluded = intent.components, intent.nonconductive
    if (type(groups) is not tuple or not groups or type(excluded) is not tuple
            or any(type(group) is not tuple or not group for group in groups)):
        raise ValueError("invalid connection groups")
    roles = [role for group in groups for role in group] + list(excluded)
    if (any(type(role) is not str for role in roles) or len(roles) != len(set(roles))
            or sorted(roles) != sorted(template.spec.roles)
            or sorted(roles) != sorted(f.role for f in parent.scene.features)):
        raise ValueError("connection roles must partition this parent")
    return {"net_semantics": "placement", "status": "declared",
            "components": groups, "nonconductive": excluded}


def _orientation(feature: Feature) -> db.Trans:
    if not feature.path:
        return db.Trans()
    instance, = feature.path
    return db.Trans(instance.rotation, instance.mirror, 0, 0)


def _endpoint_constraints(slot: Slot, features: tuple[Feature, ...]) -> dict[str, object]:
    """Fixed top-level DBU points and necessary endpoint-only limits, never a verdict."""
    unknown: dict[str, object] = {"status": "unknown", "by_role": {}, "delta_bounds": {}}
    limit = slot.max_delta
    if not slot.endpoints or type(limit) is not int or limit <= 0:
        return unknown
    roles = {f.role: f for f in features}
    points: dict[str, list[tuple[int, int]]] = {}
    for endpoint in slot.endpoints:
        if (type(endpoint) is not Endpoint or type(endpoint.role) is not str or endpoint.role not in roles
                or type(endpoint.x) is not int or type(endpoint.y) is not int):
            return unknown
        points.setdefault(endpoint.role, []).append((endpoint.x, endpoint.y))
    if isinstance(slot.binding, mechanism.Binding):
        by_net: dict[str, set[tuple[int, int]]] = {}
        for item in features:
            by_net.setdefault(item.net, set()).update(points.get(item.role, ()))
        if any(len(anchors) < 2 for anchors in by_net.values()):
            return unknown
    elif not set(slot.binding.goal.roles).issubset(points):
        return unknown
    rectangles = set()
    for role, group in points.items():
        vertices = roles[role].points
        # KLayout stores integer DBU in signed 32-bit coordinates. Reject wraparound
        # before testing the actual contour, including nonrectangular fixed objects.
        if any(not -(2**31) <= c < 2**31 for pair in (*vertices, *group) for c in pair):
            return unknown
        polygon = db.Polygon([db.Point(*p) for p in vertices])
        if not all(polygon.inside(db.Point(*p)) for p in group):
            return unknown
        if len(vertices) == 4 and polygon.is_box():
            rectangles.add(role)
        group.sort()

    sources: dict[str, list[Feature]] = {}
    for feature in features:
        sources.setdefault(feature.source, []).append(feature)
    bounds: dict[str, dict[str, tuple[int, int]]] = {}
    for feature in features:
        if feature.protected or not feature.actions:
            continue
        peers = sources[feature.source]
        if any(p.role not in rectangles or len(p.path) > 1 for p in peers):
            return unknown
        lo, hi = -limit, limit
        # Express each placement along the selected role's +x. Only orientation
        # matters as the offsets cancel in the anchor-to-edge distances.
        normal = _orientation(feature).inverted() * db.Vector(1, 0)
        for peer in peers:
            axis = _orientation(peer) * normal
            contour = [axis.x * x + axis.y * y for x, y in peer.points]
            anchors = [axis.x * x + axis.y * y for x, y in points[peer.role]]
            lo = max(lo, max(anchors) - max(contour))
            hi = min(hi, min(anchors) - min(contour))
        actions = set(feature.actions)
        if "move_edge" in actions:
            actions.update(("move_left", "move_right"))
        intervals = {"translate_x": (lo, hi), "move_left": (-limit, hi), "move_right": (lo, limit)}
        bounds[feature.role] = {k: v for k, v in intervals.items() if k in actions}
    return {"status": "known", "by_role": points, "delta_bounds": bounds}


def visible_task(slot: Slot, parent: AdmittedParent, found: Retrieval, locked: Binding,
                 *, connection: ConnectionBinding | None = None) -> str:
    """Render a single verified admission for the worker or offline request audit."""
    report, target = parent.report, found.target
    origin, charge = slot.binding.charge, report.charge
    if (slot.pick.seed.task_id != charge.task_id or origin.task_id != charge.task_id
            or slot.pick.seed.purpose != slot.binding.template.spec.kind
            or origin.run_id != charge.run_id or origin.batch_id != charge.batch_id
            or charge.purpose != "initial" or charge.input_digest != report.gds_sha256
            or target.parent_digest != report.gds_sha256 or target.report_digest != report.report_sha256
            or target.revision != charge.revision):
        raise ValueError("connection context differs from admission")
    connectivity = _connectivity(slot, parent, connection)
    index = visible_edge_index(parent.scene.features)
    identities = _edge_identities(parent.scene.features, str(connectivity["net_semantics"]), connection)
    return json.dumps({
        "connectivity": connectivity,
        "endpoint_constraints": _endpoint_constraints(slot, parent.scene.features),
        "mode": "wide", "task_id": slot.pick.seed.task_id, "parent": parent.report.gds_sha256,
        "targets": [f"{t.rule}@{t.key}" for t in parent.policy.targets],
        "rule": asdict(slot.binding.rule), "dbu_pm": parent.scene.dbu_pm,
        "objects": [asdict(f) for f in parent.scene.features],
        "edge_index": index,
        "target_edge_facts": [_target_edge_facts(t, slot.binding.rule, index, identities)
                              for t in parent.policy.targets],
        "max_delta": slot.max_delta, "bounds": asdict(slot.bounds),
        "guidance": _guidance(found, locked),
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
    return _verify_action(initial, action, out, data, None)


def _check_preview(locked: Candidate, lock: EditLock) -> list[str]:
    """Resolve conservative rectangle warnings only with stronger source evidence."""
    if lock.draft != locked.first.draft_digest:
        raise ValueError("different preview draft")
    resolved = []
    covered = set()
    if lock.grant.action == "move_edge":
        # A fully uncovered cut disappears from preview's overlap list.
        for role in lock.grant.placements:
            pad = locked.parent.objects[role]
            for key, cut in locked.parent.objects.items():
                if (cut.polygon or not cut.protected or cut.layer not in BLOCK_VIA_LAYERS
                        or pad.layer not in BLOCK_METAL_LAYERS or cut.datatype or pad.datatype
                        or not cut.instance or cut.instance != pad.instance
                        or not cut.source or not cut.source.startswith(lock.grant.owner + "/")):
                    continue
                rect, r = cut.bounds, pad.bounds
                if r.x0 <= rect.x0 < rect.x1 <= r.x1 and r.y0 <= rect.y0 < rect.y1 <= r.y1:
                    new = locked.draft.objects[role].bounds
                    if (cut != locked.draft.objects[key]
                            or not (new.x0 <= rect.x0 < rect.x1 <= new.x1
                                    and new.y0 <= rect.y0 < rect.y1 <= new.y1)):
                        raise ValueError(f"protected_overlap: lost enclosure of {key}")
                    covered.add((role, key))
                    resolved.append(f"{role}: existing protected cut {key} remains enclosed")
    for blocker in locked.first.blockers:
        role = blocker.moved
        if role not in lock.grant.placements or lock.kind not in ("move_left", "move_right"):
            raise ValueError("preview blocker")
        if blocker.kind == "deformed":
            resolved.append(f"{role}: authorized single-edge resize")
        elif blocker.kind != "protected_overlap" or (role, blocker.neighbor) not in covered:
            raise ValueError(f"preview blocker: {role} {blocker.kind}")
    return resolved


def _argument(value: object) -> object:
    """Preserve rejected arguments too, including mixed and tuple dictionary keys."""
    if isinstance(value, dict):
        return ["dict", [[_argument(k), _argument(v)] for k, v in value.items()]]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [_argument(v) for v in value]]
    return value


def _isolated_edit(initial: Initial, program: Program, out: Path, data: dict[str, object],
                   snapshot: str) -> str:
    env, parent, source = initial.env, initial.parent, program.source
    spec, material = env.template.spec, initial.binding.material
    opening = _opening(initial)
    work = Workspace(opening.parent, opening.report, opening.rules, bounds=env.bounds)
    charge = replace(env.charge, resource="program", purpose="wide-edit",
                     input_digest=sha256(source.encode()).hexdigest(),
                     event_id=env.charge.event_id + "/program")
    binding = EditBinding(run_id=charge.run_id, task_id=charge.task_id, revision=charge.revision,
                          attempt_id=charge.attempt_id, event_id=charge.event_id,
                          parent_digest=parent.report.gds_sha256, batch_id=charge.batch_id,
                          snapshot=snapshot)
    targets = tuple(f"{t.rule}@{t.key}" for t in parent.policy.targets)
    grants = tuple(g for g in spec.actions if g in env.permissions.grants)
    scope = EditScope(binding, targets, grants, env.max_delta, spec.grid)
    if isinstance(initial.binding, mechanism.Binding) and isinstance(initial.sample, mechanism.ResolvedScene):
        scope = replace(scope, flat=tuple(
            (p.role, material.top, "via" if p.via else "rect") for p in initial.binding.material.plates
        ))
    elif isinstance(initial.binding, transfer.Binding) and isinstance(initial.sample, transfer.ResolvedScene):
        scope = replace(scope, placements=transfer.map_hierarchy(initial.sample.material),
                        policy=initial.binding.policy, policy_source=initial.binding.policy_source)
    else:
        raise ValueError("unbound task material")
    context = Context(binding=binding, work=work, ledger=env.ledger,
                      limits=ViewLimits(256, 64), basis=program.basis)
    permit = reserve(env.ledger, charge)
    launch = permit.start(lambda _: run_bound_edit)
    try:
        limits = ProgramLimits(source_bytes=4096, nodes=256, steps=512, depth=16, calls=3,
                               values=20000, seconds=min(5, env.ledger.remaining_seconds))
        data["program_limits"] = asdict(limits)
        result = launch(context, scope, program, limits)
        ran = result.execution.program
        data["program"] = {**vars(ran), "exchanges": [
            dict(tool=e.tool, arguments=[_argument(a) for a in e.arguments],
                 keywords={k: _argument(v) for k, v in e.keywords.items()}, reply=asdict(e.reply))
            for e in ran.exchanges
        ]}
        if result.execution.isolation:
            data["isolation"] = asdict(result.execution.isolation)
        if work.locked:
            data["preview"] = asdict(work.locked.first)
        lock = result.lock
        if not work.locked or not lock or lock.binding != binding:
            raise ValueError(f"no verified program lock: {ran.outcome} {ran.reason}")
        data["lock"] = asdict(lock)
        locked = work.locked
        data["preview_review"] = _check_preview(locked, lock)
        action = Action(lock.role, lock.kind, lock.delta, binding.parent_digest, 1)
    except BaseException as exc:
        permit.fail(type(exc).__name__)
        raise
    permit.complete()
    return _verify_action(initial, action, out, data, locked.draft)


def archive_locations(counts: Mapping[Location, int]) -> list[dict[str, object]]:
    """Order G2 evidence by its stable identity, retaining each marker count."""
    return [
        {"rule": loc.rule, "key": loc.key, "count": counts[loc]}
        for loc in sorted(counts, key=lambda item: (item.rule, item.key))
    ]


def _verify_action(initial: Initial, action: Action, out: Path, data: dict[str, object],
                   draft: Draft | None) -> str:
    env = replace(initial.env, out=out)
    data.update(action=asdict(action))
    parent = initial.parent
    if isinstance(initial.sample, mechanism.ResolvedScene):
        candidate = edit_mechanism(initial.sample, action, parent, env)
    elif isinstance(initial.binding, transfer.Binding):
        candidate = edit_transfer(initial.sample, action, parent, TransferEnvironment(env, initial.binding))
    else:
        raise ValueError("mismatched backend")
    if draft:
        actual = {f.role: (f.layer, f.datatype, box(f), f.source) for f in candidate.scene.features}
        expected = {k: (v.layer, v.datatype, v.bounds, v.source) for k, v in draft.objects.items()}
        if actual != expected or candidate.verification.parent_gds_sha256 != draft.parent_digest:
            raise ValueError("different candidate from the locked draft")
        data["matched_geometry"] = True
    verdict = judge(candidate.verification, parent.policy)
    outcome = asdict(replace(verdict, delta=None))
    if verdict.delta is not None:
        outcome["delta"] = {name: archive_locations(items) for name, items in vars(verdict.delta).items()}
    data.update(candidate=asdict(candidate.report), verification=asdict(candidate.verification),
                verdict=outcome)
    return "SIMULATED_PASS" if verdict.advance else verdict.decision


def _run(trace: AdmissionTrace, locked: Binding, responses: dict[str, Answer],
         isolated: IsolatedRecords | LocalActor | DeepSeekActor | None, account: Ledger | None,
         connection: ConnectionBinding | None, external: _ExternalTask | None) -> TaskArchive:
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
    if isinstance(isolated, DeepSeekActor):
        data["route_kind"] = isolated.route.model
    elif isolated:
        data["route_kind"] = "local-model" if isinstance(isolated, LocalActor) else "isolated-recording"
    try:
        out.mkdir()
    except OSError as exc:
        if external:
            external.service.cancel_pending()
        out = Path(mkdtemp(prefix="unverified-", dir=out.parent))
        status = "UNVERIFIED"
        data["error"] = f"output: {exc}"
    else:
        if ready is None:
            return _seal(trace, status, data, out, account)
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
            if isinstance(isolated, DeepSeekActor) and external is None:
                raise ValueError("external approval preflight blocked")
            focus = external.focus if external else _query(ready, locked)
            found = focus.result
            data.update(query=asdict(found), observations=focus.observations)
            shown = external.shown if external else visible_task(trace.slot, ready.parent, found, locked,
                                                                  connection=connection)
            if connection is not None:
                data["connection_sha256"] = connection.expected_sha256
            service: LocalService | DeepSeekService | None = None
            if isolated and env.ledger.balance("preview").remaining < 1:
                raise ValueError("preview unavailable")
            if isinstance(isolated, DeepSeekActor):
                assert external is not None
                service = external.service
                data["manifest"] = service.approval.manifest
                session = service.session(env.charge.run_id, task)
            elif isinstance(isolated, LocalActor):
                approval = dict(isolated.approvals)[task]
                data["manifest"] = approval.manifest
                service = LocalService(isolated.route, approval, secret=isolated.secret)
                session = service.session(env.charge.run_id, task)
            elif isolated:
                config = isolated.route.frozen
                session = Session(RecordedService(responses[task]), config.route, config.prompt,
                                  parameters=config.parameters, task=(env.charge.run_id, task))
            else:
                session = Session(RecordedService(responses[task]), "wide-offline-recording")
            data["session"] = session.frozen.sealed()
            charge = replace(env.charge, resource="api", purpose="wide-act",
                             event_id=env.charge.event_id + "/wide-act")
            decision = ask(session, shown, ApiBudget(env.ledger, charge))
            data["decision"] = decision.sealed()
            if service:
                data.update(online_calls=int(service.started), provider_reply=service.received,
                            provider_usage=service.usage,
                            transport=asdict(service.receipt) if service.receipt else None)
            if isinstance(isolated, DeepSeekActor):
                assert external is not None
                exceeded = external.service.usage.get("prompt_tokens", 0) > isolated.input_limit
                data.update(input_limit=isolated.input_limit, input_limit_exceeded=exceeded)
                if exceeded:
                    raise ValueError("external input token limit exceeded")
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
                if isolated:
                    status = _isolated_edit(ready, request.program, out, data, trace.plan.previous.snapshot_digest)
                else:
                    status = _simulate(ready, request.program, out, data)
        except Exception as exc:
            if external:
                external.service.cancel_pending()
            data["error"] = f"{type(exc).__name__}: {exc}"
    if external and status == "UNVERIFIED":
        external.service.cancel_pending()
    return _seal(trace, status, data, out, account, external)


def _seal(trace: AdmissionTrace, status: str, data: dict[str, object], out: Path,
          account: Ledger | None, external: _ExternalTask | None = None) -> TaskArchive:
    task = trace.slot.pick.seed.task_id
    ready = trace.ready
    events = ready.env.ledger.events if ready else account.events if account else ()
    spent = {k: sum(e.state == "charged" and e.request.resource == k for e in events)
             for k in ("api", "drc", "measure", "program", "preview", "sanity")}
    if ready is None and account is None:
        spent["drc"] = sum(s.cost.baseline + s.cost.initial for s in trace.steps)
    step = trace.steps[-1]
    identity = trace.slot.binding.out / f"admission-v{step.revision}-t{step.attempt_id}.json"
    artifacts = {str(identity): sha256(identity.read_bytes()).hexdigest()}
    verify_trace(trace)
    if ready:
        report = ready.parent.report
        for path, expected in ((report.gds, report.gds_sha256), (report.report, report.report_sha256)):
            if not path.is_file() or path.is_symlink() or sha256(path.read_bytes()).hexdigest() != expected:
                if external:
                    external.service.cancel_pending()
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
        if external:
            external.service.cancel_pending()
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
    if type(actor) is not RecordedActor:
        raise ValueError("legacy literal recordings only")
    return _batch(plan, admissions, actor, workers)


def run_isolated_records(plan: BatchPlan, admissions: tuple[AdmissionTrace, ...],
                         actor: IsolatedRecords, workers: int) -> tuple[TaskArchive, ...]:
    if type(actor) is not IsolatedRecords:
        raise ValueError("isolated recordings required")
    return _batch(plan, admissions, actor, workers)


def run_local(plan: BatchPlan, admissions: tuple[AdmissionTrace, ...],
              actor: LocalActor, workers: int) -> tuple[TaskArchive, ...]:
    """Only a trusted operator may supply the two approvals from the frozen driver."""
    if (type(actor) is not LocalActor or type(actor.route) is not LocalRoute
            or any(type(a) is not Approval for _, a in actor.approvals)):
        raise ValueError("local approvals required")
    ready = tuple(t.slot.pick.seed.task_id for t in admissions if t.ready)
    if (tuple(key for key, _ in actor.approvals) != ready
            or len({a.manifest for _, a in actor.approvals}) > 1
            or any(not a.manifest or a.user != a.manifest or a.s0 != a.manifest
                   for _, a in actor.approvals)):
        raise ValueError("missing or mismatched approval")
    return _batch(plan, admissions, actor, workers)


def run_deepseek(plan: BatchPlan, admissions: tuple[AdmissionTrace, ...],
                 actor: DeepSeekActor, workers: int) -> tuple[TaskArchive, ...]:
    """Dispatch only the externally approved bytes. The operator enforces the one-run grant."""
    if (plan.skipped or tuple(p.seed.purpose for p in plan.selected) != ("mechanism", "transfer")
            or len({p.seed.task_id for p in plan.selected}) != 2):
        raise ValueError("external approval requires a complete pair")
    ready = tuple(t.slot.pick.seed.task_id for t in admissions if t.ready)
    if (type(actor) is not DeepSeekActor or type(actor.route) is not DeepSeekRoute
            or tuple(key for key, _ in actor.approvals) != ready
            or any(type(a) is not DeepSeekApproval or not isinstance(a.manifest, str)
                   or not re.fullmatch("[0-9a-f]{64}", a.manifest)
                   or a.manifest != a.user or a.manifest != a.s0
                   for _, a in actor.approvals)
            or len({a.manifest for _, a in actor.approvals}) > 1):
        raise ValueError("missing or mismatched external approval")
    return _batch(plan, admissions, actor, workers)


def _prepare_external(actor: DeepSeekActor, trace: AdmissionTrace, locked: Binding,
                      connection: ConnectionBinding | None, gate: DispatchGate) -> _ExternalTask:
    verify_trace(trace)
    ready = trace.ready
    if not ready:
        raise ValueError("missing admission")
    task = trace.slot.pick.seed.task_id
    approval = dict(actor.approvals)[task]
    service = DeepSeekService(actor.route, approval, secret=actor.secret, gate=gate, input_limit=actor.input_limit)
    focus = _query(ready, locked)
    shown = visible_task(trace.slot, ready.parent, focus.result, locked, connection=connection)
    request = actor.route.request(shown)
    request.check_wide_secrets((actor.secret,), external=True)
    if request.digest != approval.request_digest:
        raise ValueError("external request differs from approval")
    return _ExternalTask(focus, shown, service)


def _batch(plan: BatchPlan, admissions: tuple[AdmissionTrace, ...],
           actor: RecordedActor | LocalActor | DeepSeekActor, workers: int) -> tuple[TaskArchive, ...]:
    isolated = actor if isinstance(actor, (IsolatedRecords, LocalActor, DeepSeekActor)) else None
    if isolated and (isolated.accounts.plan != plan
                     or any(t.ready and t.ready.env.ledger is not account for t, account in
                            zip(admissions, isolated.accounts.tasks, strict=True))):
        raise ValueError("unbound worker accounts")
    if (type(workers) is not int or not 1 <= workers <= plan.policy.workers
            or tuple(t.slot.pick for t in admissions) != plan.selected
            or any(t.plan != plan for t in admissions)):
        raise ValueError("invalid wide plan")
    locked = _lock(plan, actor)
    connections = connections_by_task(plan, actor.connections)
    records = actor.responses if isinstance(actor, RecordedActor) else ()
    responses = dict(records)
    if len(responses) != len(records):
        raise ValueError("duplicate recording")
    ledgers = set()
    for i, trace in enumerate(admissions):
        if isolated or trace.ready:
            if isolated:
                ledger = isolated.accounts.tasks[i]
            else:
                assert trace.ready
                ledger = trace.ready.env.ledger
            task = trace.slot.pick.seed.task_id
            initial_charges = tuple(c for s in trace.steps for c in s.charges)
            booked = tuple(e.request for e in ledger.events if e.state == "charged")
            if (booked != initial_charges or ledger in ledgers
                    or (trace.ready and (not initial_charges or trace.result.status != "ADMITTED"))
                    or any(e.request.task_id != task for e in ledger.events)):
                raise ValueError("task ledger or admission mismatch")
            ledgers.add(ledger)
    # Validate the entire pair before reserving either API call. W00 may already
    # have charged a measurement, so a failed gate still needs both final ledgers.
    external: dict[str, _ExternalTask] = {}
    blocked = ""
    if isinstance(actor, DeepSeekActor):
        gate = DispatchGate()
        for trace in admissions:
            task = trace.slot.pick.seed.task_id
            try:
                external[task] = _prepare_external(actor, trace, locked, connections.get(task), gate)
            except Exception as exc:
                blocked = f"external approval preflight failed for {task} ({type(exc).__name__})"
                external.clear()
                break
    def run_one(i: int, trace: AdmissionTrace) -> TaskArchive:
        task = trace.slot.pick.seed.task_id
        pending = external.get(task)
        try:
            return _run(trace, locked, responses, isolated, isolated.accounts.tasks[i] if isolated else None,
                        connections.get(task), pending)
        except BaseException:
            # The collector waits in task order. Close the gate here, including on seal failures.
            if pending:
                pending.service.cancel_pending()
            raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [(t, pool.submit(run_one, i, t)) for i, t in enumerate(admissions)]
        results = []
        for trace, future in jobs:
            try:
                results.append(future.result())
            except Exception as exc:
                # Even a storage failure must not discard another task's sealed outcome.
                results.append(TaskArchive(trace.slot.pick.seed.task_id, "UNSEALED",
                                           trace.slot.binding.out / "worker/archive.json", "", str(exc)))
        if blocked:
            raise ExternalPreflightError(blocked, tuple(results))
        return tuple(results)
