"""Project one authorized source edge into every transfer placement."""
import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256

import klayout.db as db

from rsi_eda.block.connectivity import Endpoint, Extraction, compare_routes, route_layout
from rsi_eda.block.placement import EdgeRef
from rsi_eda.gates.pair_checks import CheckEvidence
from rsi_eda.wide.mechanism_backend import (
    Action, CandidateEvidence, Checks, Environment, Parent, bind_candidate, box,
    layout_of, observed, open_parent, verify_layout,
)
from rsi_eda.wide.transfer import (
    Binding, ResolvedScene, describe, hierarchy_bytes, map_hierarchy, read_hierarchy, shift_edge, permit_edge,
)


@dataclass(frozen=True)
class TransferEnvironment:
    physical: Environment
    binding: Binding


def open_transfer(scene: ResolvedScene, env: TransferEnvironment) -> Parent:
    b, run = env.binding, env.physical
    data = scene.gds.read_bytes()
    if (not scene.placement.allowed or scene.placement.sample.scene != scene.initial
            or scene.placement.sample.source != run.template.source
            or run.template != b.template or run.permissions != b.permissions
            or run.rule != b.rule or b.material.digest != run.template.source.material_digest
            or scene.baseline.registration != run.template.digest
            or scene.initial != describe(scene.material, b)
            or sha256(data).hexdigest() != scene.gds_sha256):
        raise ValueError("transfer identity mismatch")
    read_hierarchy(data, scene.material)
    return open_parent(scene.initial, data, scene.material.top, run)


def edit_transfer(scene: ResolvedScene, action: Action, parent: Parent,
                  env: TransferEnvironment) -> CandidateEvidence:
    run, binding = env.physical, env.binding
    if (action.parent != scene.gds_sha256 or action.parent != parent.report.gds_sha256
            or parent.scene != scene.initial or not parent.policy.targets
            or run.template != binding.template or run.permissions != binding.permissions
            or run.rule != binding.rule or type(action.number) is not int
            or not 1 <= action.number <= run.template.spec.limits.max_actions
            or type(action.delta) is not int or not 0 < abs(action.delta) <= run.max_delta
            or action.kind not in ("move_left", "move_right")):
        raise ValueError("unbound transfer action")
    data = parent.report.gds.read_bytes()
    if (sha256(data).hexdigest() != action.parent or data != scene.gds.read_bytes()
            or sha256(parent.report.report.read_bytes()).hexdigest() != parent.report.report_sha256):
        raise ValueError("parent bytes changed")
    original = read_hierarchy(data, scene.material)
    target = next((f for f in parent.scene.features if f.role == action.role), None)
    if target is None:
        raise ValueError("unknown role")
    rect = box(target)
    x = rect.x0 if action.kind == "move_left" else rect.x1
    edge = EdgeRef(target.layer, target.datatype, "x", x, rect.y0, rect.y1)
    mapped = permit_edge(scene.material, edge, action.delta, binding)
    if (not target.source or not scene.affected or set(mapped) != set(scene.affected)
            or parent.scene != describe(scene.material, binding)):
        raise ValueError("missing or stale source mapping")
    originals = {f.role: f for f in parent.scene.features}
    required = set(mapped).union(binding.goal.roles)
    if not required <= {e.role for e in run.endpoints}:
        raise ValueError("missing endpoint")
    for e in run.endpoints:
        if e.role not in originals or type(e.x) is not int or type(e.y) is not int:
            raise ValueError("unknown endpoint role")
        if not db.Polygon([db.Point(*p) for p in originals[e.role].points]).inside(db.Point(e.x, e.y)):
            raise ValueError("invalid original endpoint")
    candidate, affected = shift_edge(scene.material, edge, action.delta, binding)
    current = describe(candidate, binding)
    changed = tuple(f.role for f in current.features if f not in parent.scene.features)
    if set(changed) != set(affected) or action.role not in affected:
        raise ValueError("unexpected affected placements")
    for f in current.features:
        if f.role in affected and any(
            not (run.bounds.x0 <= u <= run.bounds.x1 and run.bounds.y0 <= v <= run.bounds.y1)
            for u, v in f.points
        ):
            raise ValueError("out of permitted area")
    data = hierarchy_bytes(candidate)
    name = f"candidate-{action.number}-{action.parent}"
    proof = verify_layout(data, run, name)
    actual = read_hierarchy(proof.gds.read_bytes(), candidate)
    old_routes = route_layout(map_hierarchy(original).index)
    new_routes = route_layout(map_hierarchy(actual).index)
    extraction = Extraction(require_lvs=False)
    fixed = tuple(Endpoint(s.layer, s.points) for s in old_routes.shapes
                  if s.layer in extraction.vias and s.datatype == 0)
    routes = compare_routes(old_routes, new_routes, replace(extraction, endpoints=fixed))
    features = {f.role: f for f in current.features}
    detached = []
    for endpoint in run.endpoints:
        f = features[endpoint.role]
        polygon = db.Polygon([db.Point(*pt) for pt in f.points])
        if not polygon.inside(db.Point(endpoint.x, endpoint.y)):
            detached.append(endpoint.role)
    protected = (actual.copies == original.copies and actual.labels == original.labels
                 and all(not features[role].protected for role in affected))
    reach = observed(not detached, f"detached {detached}")
    if routes.missing_endpoints or not run.endpoints:
        reach = CheckEvidence("UNVERIFIED", ("missing endpoints",))
    checks = Checks(
        action.parent, layout_of(current, actual.top, run),
        observed(set(features) == {f.role for f in parent.scene.features}, "GDS roles"),
        observed(action.role in affected, "D04/D05: " + repr(affected)),
        observed(protected, "unchanged labels, transforms and protected placements"),
        reach, observed(not routes.splits, routes.reason), observed(not routes.shorts, routes.reason),
    )
    verification = bind_candidate(parent, current, proof, checks, action, run)
    with proof.report.with_name("projection.json").open("x") as out:
        json.dump({"source_edge": asdict(edge), "affected": affected, "changed": changed,
                   "candidate": asdict(actual), "projected": asdict(current),
                   "routes": asdict(routes), "endpoints": [asdict(e) for e in fixed],
                   "policy_source": binding.policy_source, "gds_sha256": proof.gds_sha256},
                  out, sort_keys=True)
    return CandidateEvidence(current, proof, verification)
