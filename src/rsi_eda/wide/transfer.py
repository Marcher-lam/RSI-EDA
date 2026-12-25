"""Authorized one-level development cells with shared VIA definitions."""
import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path

import klayout.db as db

from rsi_eda.block.permissions import BlockAction, BlockPolicy, authorize_block
from rsi_eda.block.placement import (
    EdgeRef, PlacementMap, Projection, TopGeometry, TopShape, map_placements, project_shapes,
)
from rsi_eda.block.script import CellDef, Placement as CellPlacement, PolygonDef, ScriptIndex, SourceSpan
from rsi_eda.runtime.budget import Charge, Ledger
from rsi_eda.wide.catalog import Permissions, TemplateRef
from rsi_eda.wide.mechanism import Baseline, DevelopmentRule, clean_baseline, resolve_delta
from rsi_eda.wide.partition import Material, Placement, Registry, place_family
from rsi_eda.wide.seeding import Sample, SeedTable
from rsi_eda.wide.signature import Feature, Goal, Instance, Point, Scene


@dataclass(frozen=True)
class Member:
    owner: str
    name: str
    layer: int
    datatype: int
    points: tuple[Point, ...]


@dataclass(frozen=True)
class Copy:
    definition: str
    rotation: int
    mirror: bool
    dx: int
    dy: int


@dataclass(frozen=True)
class Label:
    owner: str
    layer: int
    datatype: int
    text: str
    x: int
    y: int


@dataclass(frozen=True)
class Hierarchy:
    top: str
    dbu_pm: int
    members: tuple[Member, ...]
    copies: tuple[Copy, ...]
    labels: tuple[Label, ...]

    @property
    def digest(self) -> str:
        return sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Binding:
    template: TemplateRef
    permissions: Permissions
    seeds: SeedTable
    registry: Registry
    charge: Charge
    out: Path
    material: Hierarchy
    edge: EdgeRef
    goal: Goal
    rule: DevelopmentRule
    policy: BlockPolicy
    policy_source: str
    fixed: tuple[str, ...] = ()
    cache: Baseline | None = None


@dataclass(frozen=True)
class ResolvedScene:
    material: Hierarchy
    before: Scene
    initial: Scene
    baseline: Baseline
    placement: Placement
    affected: tuple[str, ...]
    gds: Path
    gds_sha256: str


def map_hierarchy(material: Hierarchy) -> PlacementMap:
    """D04 projection over declarations. No script is executed or edited."""
    span = SourceSpan(0, 0, 0)
    cells = {material.top, *(c.definition for c in material.copies)}
    if (len({(m.owner, m.name) for m in material.members}) != len(material.members)
            or {m.owner for m in material.members} != cells
            or any(c.definition == material.top for c in material.copies)):
        raise ValueError("ambiguous or missing definition")
    definitions = {
        name: CellDef(name, 0, tuple(
            PolygonDef(m.name, m.owner, m.layer, m.datatype, m.points, 0, span, span)
            for m in material.members if m.owner == name
        )) for name in cells
    }
    copies = tuple(
        CellPlacement(material.top, c.definition, c.rotation, c.mirror, c.dx, c.dy, 0, span)
        for c in material.copies
    )
    dbu = material.dbu_pm / 1_000_000
    index = ScriptIndex(material.top, dbu, definitions, copies, None, None, None, ())
    shapes = tuple(TopShape(p.layer, p.datatype, p.vertices) for p in project_shapes(index))
    return map_placements(index, TopGeometry(material.top, dbu, None, shapes))


def _ring(points: tuple[Point, ...]) -> tuple[Point, ...]:
    if len(set(points)) != len(points) or len(points) < 4 or any(
        (x == u) == (y == v) for (x, y), (u, v) in zip(points, points[1:] + points[:1])
    ):
        raise ValueError("expected orthogonal contour")
    k = points.index(min(points))
    ordered = points[k:] + points[:k]
    return min(ordered, ordered[:1] + ordered[:0:-1])


def hierarchy_bytes(material: Hierarchy) -> bytes:
    layout = db.Layout()
    layout.dbu = material.dbu_pm / 1_000_000
    cells = {n: layout.create_cell(n) for n in sorted(map_hierarchy(material).index.cells)}
    for m in material.members:
        polygon = db.Polygon([db.Point(x, y) for x, y in m.points])
        cells[m.owner].shapes(layout.layer(m.layer, m.datatype)).insert(polygon).set_property(1, m.name)
    for item in material.labels:
        text = db.Text(item.text, db.Trans(item.x, item.y))
        cells[item.owner].shapes(layout.layer(item.layer, item.datatype)).insert(text)
    for i, c in enumerate(material.copies, 1):
        transform = db.Trans(c.rotation, c.mirror, c.dx, c.dy)
        instance = db.CellInstArray(cells[c.definition].cell_index(), transform)
        cells[material.top].insert(instance).set_property(2, i)
    options = db.SaveLayoutOptions()
    options.format = "GDS2"
    options.gds2_write_timestamps = False
    data = layout.write_bytes(options)
    read_hierarchy(data, material)
    return data


def read_hierarchy(data: bytes, expected: Hierarchy) -> Hierarchy:
    disk = db.Layout()
    disk.read_bytes(data)
    if (disk.dbu != expected.dbu_pm / 1_000_000 or disk.top_cell().name != expected.top
            or set(c.name for c in disk.each_cell()) != {m.owner for m in expected.members}):
        raise ValueError("unexpected hierarchy header")
    copies: dict[int, Copy] = {}
    labels: list[Label] = []
    members: dict[tuple[str, str], Member] = {}
    for cell in disk.each_cell():
        for inst in cell.each_inst():
            t = inst.trans
            key = int(inst.property(2))
            if cell.name != expected.top or key in copies or inst.is_regular_array() or inst.is_complex():
                raise ValueError("unsupported placement")
            copies[key] = Copy(inst.cell.name, t.angle, t.is_mirror(), t.disp.x, t.disp.y)
        for layer in disk.layer_indexes():
            info = disk.get_info(layer)
            for shape in cell.shapes(layer).each():
                if shape.is_text():
                    label = shape.text
                    if label.trans.angle or label.trans.is_mirror():
                        raise ValueError("label orientation changed")
                    labels.append(Label(cell.name, info.layer, info.datatype, label.string,
                                        label.x, label.y))
                elif shape.is_box() or shape.is_polygon():
                    name = str(shape.property(1))
                    if (cell.name, name) in members or shape.polygon.holes():
                        raise ValueError("ambiguous member")
                    points = tuple((p.x, p.y) for p in shape.polygon.each_point_hull())
                    members[cell.name, name] = Member(cell.name, name, info.layer, info.datatype,
                                                      _ring(points))
                else:
                    raise ValueError("unsupported member")
    actual = tuple(copies[i] for i in sorted(copies))
    if (set(copies) != set(range(1, len(expected.copies) + 1)) or actual != expected.copies
            or sorted(labels, key=repr) != sorted(expected.labels, key=repr)
            or members != {(m.owner, m.name): replace(m, points=_ring(m.points))
                           for m in expected.members}):
        raise ValueError("hierarchy differs from registration")
    return Hierarchy(expected.top, expected.dbu_pm,
                     tuple(members[m.owner, m.name] for m in expected.members),
                     actual, tuple(labels))


def role(p: Projection) -> str:
    return p.polygon if p.instance == "top" else f"{p.instance}_{p.polygon}"


def _editable(material: Hierarchy, item: Projection, binding: Binding) -> bool:
    """A declaration is only an upper bound. Probe D05 and the complete source group."""
    if not any(role(item) in g.placements for g in binding.template.spec.actions):
        return False
    points = item.vertices
    for (x, y), (u, v) in zip(points, points[1:] + points[:1]):
        if x == u:
            edge = EdgeRef(item.layer, item.datatype, "x", x, min(y, v), max(y, v))
        else:
            edge = EdgeRef(item.layer, item.datatype, "y", y, min(x, u), max(x, u))
        try:
            if role(item) in permit_edge(material, edge, binding.template.spec.grid.step, binding):
                return True
        except ValueError:
            continue
    return False


def describe(material: Hierarchy, binding: Binding) -> Scene:
    spec = binding.template.spec
    features = []
    for p in map_hierarchy(material).projections:
        path = () if p.instance == "top" else (
            Instance(p.instance, p.cell, p.transform[0], p.transform[1]),
        )
        moves = ("move_edge",) if _editable(material, p, binding) else ()
        features.append(Feature(role(p), p.cell + "/" + p.polygon, p.instance + "/" + p.polygon,
                                p.layer, p.datatype, p.vertices, path, moves, not moves))
    grid = spec.grid
    if any(type(x) is not int or type(y) is not int
           or (x - grid.origin_x) % grid.step or (y - grid.origin_y) % grid.step
           for f in features for x, y in f.points):
        raise ValueError("off grid placement")
    goal, rule = binding.goal, binding.rule
    if (not goal.roles or not set(goal.roles) <= set(spec.roles)
            or (goal.layer, goal.datatype) != (rule.layer, rule.datatype)
            or any((f.layer, f.datatype) != (rule.layer, rule.datatype)
                   for f in features if f.role in goal.roles)):
        raise ValueError("target layer or role mismatch")
    if sorted(f.role for f in features) != sorted(spec.roles):
        raise ValueError("unbound placement roles")
    return Scene(binding.rule.digest, material.dbu_pm, tuple(features), (binding.goal,),
                 edit_step=spec.grid.step, max_actions=spec.limits.max_actions)


def permit_edge(material: Hierarchy, edge: EdgeRef, delta: int,
                binding: Binding) -> tuple[str, ...]:
    mapping = map_hierarchy(material)
    action = BlockAction("move_edge", edge=edge, delta=delta)
    permit = authorize_block(action, mapping, binding.policy, binding.policy_source)
    source = permit.source
    if not permit.allowed or source is None:
        name = source.polygon if source else str(edge)
        raise ValueError(f"{name}: D05 {permit.reason}")
    affected = tuple(role(p) for p in mapping.projections
                     if (p.cell, p.polygon) == (source.cell, source.polygon))
    blocked = set(affected).intersection(binding.fixed)
    if blocked:
        raise ValueError(f"{sorted(blocked)}: protected_placement")
    if not any(
        (g.owner, g.definition, g.layer, g.datatype, g.action)
        == (source.cell, source.polygon, edge.layer, edge.datatype, "move_edge")
        and set(g.placements) == set(affected) and g in binding.permissions.grants
        for g in binding.template.spec.actions
    ):
        raise ValueError(f"{source.polygon}: no_grant")
    return affected


def shift_edge(material: Hierarchy, edge: EdgeRef, delta: int,
               binding: Binding) -> tuple[Hierarchy, tuple[str, ...]]:
    affected = permit_edge(material, edge, delta, binding)
    mapping = map_hierarchy(material)
    match = mapping.inverse_edge(edge, delta)
    source, shifted = match.source, match.shifted
    if source is None or shifted is None:
        raise ValueError("missing or ambiguous mapping")
    axis = 0 if source.axis == "x" else 1
    updated = []
    for member in material.members:
        if (member.owner, member.name) == (source.cell, source.polygon):
            points = list(member.points)
            for i, p in enumerate(points):
                if p[axis] == source.coord and p[1-axis] in (source.lo, source.hi):
                    points[i] = (shifted.coord, p[1]) if axis == 0 else (p[0], shifted.coord)
            member = replace(member, points=tuple(points))
            _ring(member.points)
        updated.append(member)
    return replace(material, members=tuple(updated)), affected


def sample_transfer(template: TemplateRef, seed: Sample, binding: Binding,
                    ledger: Ledger) -> ResolvedScene:
    original, spec = binding.material, template.spec
    if (template != binding.template or spec.kind != "transfer"
            or original.digest != template.source.material_digest
            or original.dbu_pm != spec.grid.dbu_pm or binding.goal.rule != binding.rule.name):
        raise ValueError("unbound hierarchy")
    delta = resolve_delta(template, binding.permissions, binding.seeds, seed, binding.charge,
                          binding.registry, binding.rule)
    try:
        permit_edge(original, binding.edge, delta, binding)
    except ValueError as error:
        binding.out.mkdir(parents=True, exist_ok=True)
        with (binding.out / "denied.json").open("x") as audit:
            json.dump({"edge": asdict(binding.edge), "source": binding.policy_source,
                       "template": template.digest, "reason": str(error)}, audit)
        raise
    before = describe(original, binding)
    data = hierarchy_bytes(original)
    proof = clean_baseline(data, template, binding.rule, binding.charge, ledger,
                           binding.out / "baseline", binding.cache)
    material, affected = shift_edge(original, binding.edge, delta, binding)
    initial = describe(material, binding)
    placement = place_family(Material(template.source, initial, material.digest, 1),
                             "development", "new", binding.registry)
    if not placement.allowed:
        raise ValueError(placement.reason)
    encoded = hierarchy_bytes(material)
    binding.out.mkdir(parents=True, exist_ok=True)
    gds = binding.out / "initial.gds"
    with gds.open("xb") as stream:
        stream.write(encoded)
    actual = gds.read_bytes()
    if actual != encoded:
        raise ValueError("transfer bytes changed")
    observed = read_hierarchy(actual, material)
    result = ResolvedScene(material, before, initial, proof, placement, affected, gds,
                           sha256(actual).hexdigest())
    with (binding.out / "sample.json").open("x") as archive:
        json.dump({**asdict(result), "seed": asdict(seed), "table": asdict(binding.seeds),
                   "template": asdict(template), "readback": asdict(observed),
                   "policy_source": binding.policy_source, "edge": asdict(binding.edge),
                   "dx": delta}, archive, default=str, sort_keys=True)
    return result
