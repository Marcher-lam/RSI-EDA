"""Read-back and bound verification for the registered Wide development deck."""
import json
import re
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import klayout.db as db

from rsi_eda.gates.locations import Location
from rsi_eda.gates.pair_checks import CheckEvidence
from rsi_eda.physical.full_drc import DrcEvidence, Marker
from rsi_eda.physical.preflight import ProcessProfile, ProbeRecord, probe
from rsi_eda.runtime.binding import ActionRecord, Candidate, CheckStatus, EvidenceSet, bind
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.preview import may_edit
from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g2 import Policy
from rsi_eda.gates.pair_checks import Endpoint
from rsi_eda.runtime.binding import Verification
from rsi_eda.runtime.budget import Charge, Ledger, reserve
from rsi_eda.tools.measure import Measurement, measure
from rsi_eda.wide.catalog import Permissions, TemplateRef, register_template
from rsi_eda.wide.mechanism import Baseline, DevelopmentRule, ResolvedScene, check_development, flat_gds
from rsi_eda.wide.signature import Feature, Scene


@dataclass(frozen=True)
class Environment:
    template: TemplateRef
    permissions: Permissions
    rule: DevelopmentRule
    ledger: Ledger
    charge: Charge
    out: Path
    bounds: Rect
    max_delta: int
    endpoints: tuple[Endpoint, ...]
    via_links: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = ()


@dataclass(frozen=True)
class Action:
    role: str
    kind: str
    delta: int
    parent: str
    number: int


@dataclass(frozen=True)
class Parent:
    scene: Scene
    report: Baseline
    policy: Policy


@dataclass(frozen=True)
class CandidateEvidence:
    scene: Scene
    report: Baseline
    verification: Verification
    interval: Interval | None = None
    measurement: Measurement | None = None
    global_measurement: Measurement | None = None


@dataclass(frozen=True)
class Layout:
    top_cell: str
    dbu: float
    layer: int
    datatype: int
    objects: dict[str, Rect]


@dataclass(frozen=True)
class Bound:
    path: Path
    sha256: str
    layout: Layout


@dataclass(frozen=True)
class Checks:
    parent_digest: str
    candidate: Layout
    objects: CheckEvidence
    authorization: CheckEvidence
    protection: CheckEvidence
    reachability: CheckEvidence
    partitions: CheckEvidence
    no_shorts: CheckEvidence

    @property
    def status(self) -> CheckStatus:
        states = {c.status for c in (self.objects, self.authorization, self.protection,
                                     self.reachability, self.partitions, self.no_shorts)}
        if "REJECTED" in states:
            return "REJECTED"
        return "UNVERIFIED" if "UNVERIFIED" in states else "PASSED"


def box(f: Feature) -> Rect:
    xs, ys = zip(*f.points)
    return Rect(min(xs), min(ys), max(xs), max(ys))


def layout_of(scene: Scene, top: str, env: Environment) -> Layout:
    return Layout(top, scene.dbu_pm / 1_000_000, env.rule.layer, env.rule.datatype,
                  {f.role: box(f) for f in scene.features})


def _marker(raw: str, scene: Scene, rule: DevelopmentRule) -> Marker:
    edges = re.findall(r"\((-?\d+),(-?\d+);(-?\d+),(-?\d+)\)", raw)
    if len(edges) != 2:
        raise ValueError("unsupported edge pair")
    pair = sorted(tuple(sorted(((int(x), int(y)), (int(u), int(v))))) for x, y, u, v in edges)
    xs, ys = zip(*(pt for side in pair for pt in side))
    bounds = Rect(min(xs), min(ys), max(xs), max(ys))
    left, right = pair
    lo, hi = max(left[0][1], right[0][1]), min(left[1][1], right[1][1])
    overlap = Interval(lo, hi) if hi > lo else Interval(min(ys), max(ys))

    def contributors(x: int) -> tuple[str, ...]:
        return tuple(f.role for f in scene.features
                     if (f.layer, f.datatype) == (rule.layer, rule.datatype)
                     and any(u == v == x and min(a, b) < hi and max(a, b) > lo
                             for (u, a), (v, b) in zip(f.points, f.points[1:] + f.points[:1])))

    roles = tuple((a, b) for a in contributors(bounds.x0) for b in contributors(bounds.x1))
    return Marker(rule.name, rule.layer, rule.datatype, raw, repr(pair), bounds, overlap, roles, 1)


def _evidence(proof: Baseline, scene: Scene, top: str, env: Environment) -> DrcEvidence:
    rule, template, request = env.rule, env.template, proof.charge
    grid = template.spec.grid
    data = proof.report.read_bytes()
    body = json.loads(data)
    states = [e.state for e in env.ledger.events if e.request == request]
    if (proof.scope != "full" or proof.rule_bundle != rule.digest or scene.rule_bundle != rule.digest
            or template.digest != proof.registration or proof.material_digest != template.source.material_digest
            or sha256(data).hexdigest() != proof.report_sha256 or body["scope"] != "full"
            or body["exit_code"] != 0 or body["markers"] != list(proof.markers)
            or body["rules"] != [asdict(rule)] or body["engine"] != rule.klayout_version
            or body["registration"] != template.digest or body["material"] != proof.material_digest
            or body["charge"] != asdict(request) or request.input_digest != proof.gds_sha256
            or body["gds"] != proof.gds_sha256 or body["after_sha256"] != proof.gds_sha256
            or sha256(proof.gds.read_bytes()).hexdigest() != proof.gds_sha256
            or states != ["reserved", "charged", "started", "completed"]):
        raise ValueError("unverified development evidence")
    deck = proof.report.with_name("rule.json").resolve()
    actual = ProbeRecord(
        source="local klayout.db", klayout_path=str(Path(db.__file__).resolve()),
        klayout_version=getattr(db, "__version__"), deck_path=str(deck),
        deck_sha256=sha256(deck.read_bytes()).hexdigest(),
        spacing_rules=frozenset({(rule.name, rule.layer, rule.datatype)}),
    )
    profile = probe(ProcessProfile(
        observed=actual, approval_source="S0-physical/local", permission_source=template.digest,
        klayout_path=actual.klayout_path, klayout_version=rule.klayout_version,
        deck_sha256=rule.digest, top_cell=top, layer=rule.layer, datatype=rule.datatype,
        dbu_nm=Decimal(scene.dbu_pm) / 1000, grid_dbu=grid.step,
        grid_origin_dbu=(grid.origin_x, grid.origin_y), spacing_rule=rule.name, scope="full",
    ))
    if not profile.runnable:
        raise ValueError(profile.gaps)
    return DrcEvidence(
        proof.report_sha256, Bound(proof.gds, proof.gds_sha256, layout_of(scene, top, env)),
        profile, request, ("klayout.db.Region.space_check", str(rule.spacing_dbu)),
        proof.report, 0, proof.elapsed_seconds, proof.report_sha256, (rule.name,),
        tuple(_marker(m, scene, rule) for m in proof.markers),
    )


def verify_layout(data: bytes, env: Environment, name: str) -> Baseline:
    charge = replace(env.charge, event_id=f"{env.charge.event_id}/{name}", purpose=name)
    report = check_development(data, env.template, env.rule, charge, env.ledger, env.out / name)
    with (env.out / name / "rule.json").open("x") as deck:
        json.dump(asdict(env.rule), deck, sort_keys=True, separators=(",", ":"))
    return report


def open_parent(scene: Scene, data: bytes, top: str, env: Environment) -> Parent:
    template = env.template
    if (register_template(template.spec, template.source, env.permissions) != template
            or len(scene.goals) != 1 or scene.rule_bundle != env.rule.digest):
        raise ValueError("unbound scene")
    report = verify_layout(data, env, "initial")
    checked = _evidence(report, scene, top, env)
    goal = scene.goals[0]
    matches = [
        m for m in checked.markers or ()
        if m.rule == goal.rule and goal.roles in m.role_pairs and m.decidable
        and goal.window.x0 <= m.bounds.x0 < m.bounds.x1 <= goal.window.x1
        and goal.window.y0 <= m.bounds.y0 < m.bounds.y1 <= goal.window.y1
        and (not goal.interval or m.projection == goal.interval)
    ]
    valid = goal.min_count <= len(matches) <= goal.max_count and len(matches) == len(report.markers)
    targets = tuple(dict.fromkeys(Location(m.rule, m.key) for m in matches)) if valid else ()
    return Parent(scene, report, Policy("target_strict", targets))


def bind_candidate(parent: Parent, current: Scene, proof: Baseline, checks: Checks,
                   action: Action, env: Environment) -> Verification:
    top = checks.candidate.top_cell
    previous = _evidence(parent.report, parent.scene, top, env)
    after = _evidence(proof, current, top, env)
    body = json.dumps(asdict(action), sort_keys=True)
    record = ActionRecord(action.parent, sha256(body.encode()).hexdigest(), body)
    bound = bind(Candidate(action.parent, record.revision, record, after.gds),
                 EvidenceSet(parent.report.gds_sha256, parent.report.gds_sha256,
                             previous, after, checks, (env.rule.name,)))
    with proof.report.with_name("verification.json").open("x") as out:
        json.dump({"action": asdict(record), "policy": asdict(parent.policy),
                   "checks": asdict(checks), "verification": asdict(bound),
                   "endpoints": [asdict(ep) for ep in env.endpoints], "vias": env.via_links}, out, sort_keys=True)
    return bound


def _top(env: Environment) -> str:
    owners = {g.owner for g in env.template.spec.actions}
    if len(owners) != 1 or env.template.spec.kind != "mechanism":
        raise ValueError("expected one flat owner")
    return next(iter(owners))


def open_mechanism(scene: ResolvedScene, env: Environment) -> Parent:
    if (not scene.placement.allowed or scene.initial != scene.placement.sample.scene
            or scene.baseline.registration != env.template.digest):
        raise ValueError("unbound sample")
    return open_parent(scene.initial, flat_gds(_top(env), scene.initial), _top(env), env)


def _objects(scene: Scene) -> dict[str, ObjectView]:
    return {f.role: ObjectView(f.role, f.layer, f.datatype, box(f), f.source,
                               editable=bool(f.actions), protected=f.protected)
            for f in scene.features}


def _move(scene: Scene, action: Action, env: Environment) -> Scene:
    obj = _objects(scene).get(action.role)
    if (obj is None or not may_edit(obj) or type(action.delta) is not int or not action.delta
            or abs(action.delta) > env.max_delta or type(action.number) is not int
            or not 1 <= action.number <= env.template.spec.limits.max_actions
            or not any(g.action == action.kind and g.placements == (obj.object_id,)
                       and (g.layer, g.datatype) == (obj.layer, obj.datatype)
                       and g in env.permissions.grants for g in env.template.spec.actions)):
        raise ValueError("unauthorized edit")
    b, dx = obj.bounds, action.delta
    if action.kind == "translate_x":
        new = Rect(b.x0 + dx, b.y0, b.x1 + dx, b.y1)
    elif action.kind == "move_left":
        new = Rect(b.x0 + dx, b.y0, b.x1, b.y1)
    elif action.kind == "move_right":
        new = Rect(b.x0, b.y0, b.x1 + dx, b.y1)
    else:
        raise ValueError("unsupported edit")
    env.template.spec.grid.check_rect(action.role, new)
    area = env.bounds
    if not (area.x0 <= new.x0 < new.x1 <= area.x1 and area.y0 <= new.y0 < new.y1 <= area.y1):
        raise ValueError("outside edit window")
    points = ((new.x0, new.y0), (new.x1, new.y0), (new.x1, new.y1), (new.x0, new.y1))
    return replace(scene, features=tuple(
        replace(f, points=points) if f.role == action.role else f for f in scene.features
    ))


def edit_mechanism(scene: ResolvedScene, action: Action, parent: Parent,
                   env: Environment) -> CandidateEvidence:
    top = _top(env)
    if (parent.scene != scene.initial or parent.report.gds_sha256 != action.parent
            or not parent.policy.targets or flat_gds(top, parent.scene) != parent.report.gds.read_bytes()):
        raise ValueError("stale or ineligible parent")
    _evidence(parent.report, parent.scene, top, env)
    current = _move(parent.scene, action, env)
    data = flat_gds(top, current)
    name = f"candidate-{action.number}-{action.parent}"
    proof = verify_layout(data, env, name)
    goal = scene.initial.goals[0]
    span = goal.interval
    if not span or len(goal.roles) != 2:
        raise ValueError("unknown measurement scope")
    metal = [f for f in current.features if (f.layer, f.datatype) == (goal.layer, goal.datatype)]
    nets = {f.role: f.net for f in metal}
    groups = tuple(tuple(f.role for f in metal if f.net == nets[r]) for r in goal.roles)
    objects = _objects(current)
    total = Interval(max(min(objects[n].bounds.y0 for n in group) for group in groups),
                     min(max(objects[n].bounds.y1 for n in group) for group in groups))
    start = len(env.ledger.events)

    def observe(region: Interval, part: str) -> Measurement:
        request = replace(proof.charge, resource="measure",
                          event_id=f"{proof.charge.event_id}/measure/{part}")
        meter = reserve(env.ledger, request)
        operation = meter.start(lambda _: measure)
        try:
            value = operation("spacing", objects, region, groups)
        except BaseException as error:
            meter.fail(type(error).__name__)
            raise
        meter.complete()
        return value

    measured = observe(span, "original")
    global_result = measured if span == total else observe(total, "global")
    with proof.report.with_name("measurement.json").open("x") as archive:
        json.dump({
            "interval": asdict(span), "measurement": asdict(measured),
            "global_interval": asdict(total), "global": asdict(global_result),
            "worst": asdict(global_result.worst) if global_result.worst else None,
            "events": [asdict(e) for e in env.ledger.events[start:]
                       if e.request.event_id.startswith(proof.charge.event_id + "/measure/")],
        }, archive, sort_keys=True, default=str)
    checks = _checks(parent, current, env, action)
    return CandidateEvidence(current, proof, bind_candidate(parent, current, proof, checks, action, env),
                             span, measured, global_result)


def observed(ok: bool, detail: str) -> CheckEvidence:
    return CheckEvidence("PASSED" if ok else "REJECTED", (detail,))


def _checks(parent: Parent, current: Scene, env: Environment, action: Action) -> Checks:
    links = dict(env.via_links)
    layout = layout_of(current, _top(env), env)
    shapes = {f.role: f for f in current.features}
    original = {f.role: f for f in parent.scene.features}
    stable = all(shapes.get(k) == f for k, f in original.items() if k != action.role)
    if not set(links) <= set(shapes):
        raise ValueError("missing via mapping")
    neighbors = {role: {role} for role in shapes}
    for a in current.features:
        for b in current.features:
            if a == b:
                continue
            r, s = layout.objects[a.role], layout.objects[b.role]
            dx, dy = min(r.x1, s.x1) - max(r.x0, s.x0), min(r.y1, s.y1) - max(r.y0, s.y0)
            if a.role in links:
                touch = (b.layer, b.datatype) in links[a.role] and min(dx, dy) > 0
            else:
                touch = ((a.layer, a.datatype) == (b.layer, b.datatype)
                         and min(dx, dy) >= 0 and max(dx, dy) > 0)
            if touch:
                neighbors[a.role].add(b.role)
                neighbors[b.role].add(a.role)
    for role in shapes:
        for group in neighbors.values():
            if role in group:
                group.update(neighbors[role])
    split = [name for name, group in neighbors.items()
             if not {f.role for f in current.features if f.net == shapes[name].net} <= group]
    shorts = [name for name, group in neighbors.items()
              if any(shapes[member].net != shapes[name].net for member in group)]
    missing: list[str] = []
    anchors: dict[str, set[tuple[int, int]]] = {f.net: set() for f in parent.scene.features}
    valid = True
    for endpoint in env.endpoints:
        if (endpoint.role not in original or type(endpoint.x) is not int
                or type(endpoint.y) is not int):
            valid = False
            continue
        shape = original[endpoint.role]
        old = box(shape)
        if not (old.x0 <= endpoint.x <= old.x1 and old.y0 <= endpoint.y <= old.y1):
            valid = False
            continue
        anchors[shape.net].add((endpoint.x, endpoint.y))
        rect = layout.objects[endpoint.role]
        if not (rect.x0 <= endpoint.x <= rect.x1 and rect.y0 <= endpoint.y <= rect.y1):
            missing.append(endpoint.role)
    reach = observed(not missing, f"missing endpoints {missing}")
    if not valid or any(len(points) < 2 for points in anchors.values()):
        reach = CheckEvidence("UNVERIFIED", ("incomplete registered endpoints",))
    metal = (env.rule.layer, env.rule.datatype)
    expected_vias = {f.role for f in current.features if (f.layer, f.datatype) != metal}
    partition = observed(not split, f"split {split}")
    if (set(links) != expected_vias or len(links) != len(env.via_links)
            or any(layers != (metal,) for layers in links.values())):
        partition = CheckEvidence("UNVERIFIED", ("incomplete development VIA map",))
    return Checks(
        action.parent, layout, observed(shapes.keys() == original.keys(), "readback identities"),
        observed(action.kind in original[action.role].actions, action.kind),
        observed(stable, "all unedited roles"), reach,
        partition, observed(not shorts, f"short {shorts}"),
    )
