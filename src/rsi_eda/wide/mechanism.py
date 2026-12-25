"""Resolve a deterministic flat development sample against a clean baseline."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import monotonic

import klayout.db as db

from rsi_eda.core.geometry import Rect
from rsi_eda.runtime.budget import Charge, Ledger, reserve
from rsi_eda.synthetic.pair import Grid
from rsi_eda.wide.catalog import Permissions, TemplateRef, register_template
from rsi_eda.wide.partition import Material, Placement, Registry, place_family
from rsi_eda.wide.seeding import Sample, SeedTable, Slot, assign
from rsi_eda.wide.signature import Feature, Goal, Scene


def _digest(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


@dataclass(frozen=True)
class DevelopmentRule:
    name: str
    layer: int
    datatype: int
    spacing_dbu: int
    version: str = "klayout-space-v1"
    klayout_version: str = "0.30.14"

    @property
    def digest(self) -> str:
        return _digest(asdict(self))


@dataclass(frozen=True)
class Plate:
    role: str
    net: str
    layer: int
    datatype: int
    pm: Rect
    via: bool = False


@dataclass(frozen=True)
class FlatMaterial:
    top: str
    plates: tuple[Plate, ...]

    @property
    def digest(self) -> str:
        return _digest(asdict(self))


@dataclass(frozen=True)
class Baseline:
    material_digest: str
    rule_bundle: str
    scope: str
    gds: Path
    gds_sha256: str
    report: Path
    report_sha256: str
    markers: tuple[str, ...]
    charge: Charge
    registration: str
    elapsed_seconds: float


@dataclass(frozen=True)
class Binding:
    template: TemplateRef
    permissions: Permissions
    seeds: SeedTable
    registry: Registry
    charge: Charge
    out: Path
    material: FlatMaterial
    moving: str
    goal: Goal
    rule: DevelopmentRule
    cache: Baseline | None = None


@dataclass(frozen=True)
class ResolvedScene:
    grid: Grid
    before: Scene
    initial: Scene
    baseline: Baseline
    parameters: tuple[tuple[str, int], ...]
    placement: Placement


def flat_gds(top: str, scene: Scene) -> bytes:
    """Write all layers with role properties and verify every rectangle on readback."""
    layout = db.Layout()
    layout.dbu = scene.dbu_pm / 1_000_000
    cell = layout.create_cell(top)
    expected = []
    for f in scene.features:
        rect = Rect(*f.points[0], *f.points[2])
        if f.path or f.points != _outline(rect):
            raise ValueError("expected flat rectangle")
        box = db.Box(rect.x0, rect.y0, rect.x1, rect.y1)
        cell.shapes(layout.layer(f.layer, f.datatype)).insert(box).set_property(1, f.role)
        expected.append((f.role, f.layer, f.datatype, str(box)))
    options = db.SaveLayoutOptions()
    options.format = "GDS2"
    options.gds2_write_timestamps = False
    data = layout.write_bytes(options)
    if sorted(expected) != _read_flat(data, top, layout.dbu):
        raise ValueError("flat GDS readback")
    return data


def _read_flat(data: bytes, top: str, dbu: float) -> list[tuple[str, int, int, str]]:
    disk = db.Layout()
    disk.read_bytes(data)
    if disk.cells() != 1 or disk.top_cell().name != top or disk.dbu != dbu:
        raise ValueError("flat GDS header")
    observed = []
    for index in disk.layer_indexes():
        info = disk.get_info(index)
        for shape in disk.top_cell().shapes(index).each():
            if not shape.is_box():
                raise ValueError("unexpected geometry")
            observed.append((shape.property(1), info.layer, info.datatype, str(shape.box)))
    return sorted(observed)


def _outline(r: Rect) -> tuple[tuple[int, int], ...]:
    return ((r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1))


def _spacing(data: bytes, rule: DevelopmentRule) -> tuple[str, ...]:
    disk = db.Layout()
    disk.read_bytes(data)
    layer = disk.find_layer(rule.layer, rule.datatype)
    if layer is None or layer < 0:
        raise ValueError("missing development rule layer")
    whole = db.Region(disk.top_cell().begin_shapes_rec(layer))
    return tuple(sorted(str(edge) for edge in whole.space_check(rule.spacing_dbu).each()))


def _report(proof: Baseline, rule: DevelopmentRule) -> bytes:
    body = {
        "engine": getattr(db, "__version__"), "rules": [asdict(rule)], "scope": proof.scope,
        "elapsed_seconds": proof.elapsed_seconds, "exit_code": 0,
        "after_sha256": proof.gds_sha256, "registration": proof.registration, "material": proof.material_digest,
        "gds": proof.gds_sha256, "markers": proof.markers, "charge": asdict(proof.charge),
    }
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def check_development(data: bytes, template: TemplateRef, rule: DevelopmentRule,
                      charge: Charge, ledger: Ledger, out: Path) -> Baseline:
    """Run only the registered local spacing bundle, over the entire decoded hierarchy."""
    if (rule.version != "klayout-space-v1" or getattr(db, "__version__") != rule.klayout_version
            or type(rule.spacing_dbu) is not int or rule.spacing_dbu < 1
            or charge.resource != "drc"):
        raise ValueError("invalid local DRC registration")
    out.mkdir(parents=True, exist_ok=False)
    gds, report = out / "layout.gds", out / "report.json"
    digest = sha256(data).hexdigest()
    gds.write_bytes(data)
    if gds.read_bytes() != data:
        raise ValueError("GDS bytes changed")
    request = replace(charge, input_digest=digest)
    offset = len(ledger.events)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            permit = reserve(ledger, request)
            start = monotonic()
            future, timeout = permit.start(lambda t: (executor.submit(_spacing, data, rule), t))
            try:
                markers = future.result(timeout=timeout)
                if gds.read_bytes() != data:
                    raise ValueError("GDS changed during DRC")
                proof = Baseline(template.source.material_digest, rule.digest, "full", gds,
                                 digest, report, "", markers, request, template.digest,
                                 monotonic() - start)
                body = _report(proof, rule)
                report.write_bytes(body)
                if gds.read_bytes() != data or report.read_bytes() != body:
                    raise ValueError("development check artifacts changed")
            except BaseException as exc:
                permit.fail(type(exc).__name__)
                raise
            permit.complete()
    finally:
        events = [asdict(e) for e in ledger.events[offset:] if e.request == request]
        with (out / "events.json").open("x") as audit:
            json.dump(events, audit, default=str, sort_keys=True)
    return replace(proof, report_sha256=sha256(body).hexdigest())


def clean_baseline(data: bytes, template: TemplateRef, rule: DevelopmentRule, charge: Charge,
                   ledger: Ledger, out: Path, cache: Baseline | None) -> Baseline:
    proof = cache or check_development(data, template, rule, charge, ledger, out)
    body = _report(proof, rule)
    if (proof.scope != "full" or proof.registration != template.digest
            or proof.material_digest != template.source.material_digest
            or proof.rule_bundle != rule.digest or proof.charge.purpose != "baseline"
            or proof.gds_sha256 != sha256(data).hexdigest()
            or proof.charge.input_digest != proof.gds_sha256
            or proof.report_sha256 != sha256(body).hexdigest()
            or proof.gds.is_symlink() or proof.report.is_symlink()
            or not proof.gds.is_file() or not proof.report.is_file()
            or proof.gds.read_bytes() != data or proof.report.read_bytes() != body):
        raise ValueError("baseline evidence mismatch")
    if proof.markers:
        raise ValueError("unclean baseline")
    return proof


def resolve_delta(template: TemplateRef, policy: Permissions, seeds: SeedTable, seed: Sample,
                  charge: Charge, registry: Registry, rule: DevelopmentRule) -> int:
    """The wide-v1 sampler draws one nonzero integer translation in a registered domain."""
    spec = template.spec
    if register_template(spec, template.source, policy) != template:
        raise ValueError("invalid template reference")
    if (seeds.sampler_version != "wide-v1" or seed not in seeds.rows
            or seed.purpose != spec.kind or charge.batch_id != seeds.batch_id
            or (charge.task_id, charge.revision) != (seed.task_id, seed.revision)
            or charge.resource != "drc" or charge.purpose != "baseline"
            or registry.grid.rule_bundle != rule.digest or template.source not in registry.sources):
        raise ValueError("unbound sample")
    slot = Slot(int(seed.task_id.removeprefix("w-")), seed.purpose, seed.revision)
    expected = assign((slot,), seeds.root, seeds.sampler_version, seeds.batch_id)
    if expected.rows != (seed,) or seeds.algorithm != expected.algorithm:
        raise ValueError("seed mismatch")
    if len(spec.domains) != 1 or spec.domains[0].name != "dx":
        raise ValueError("expected one dx domain")
    domain = spec.domains[0]
    delta = domain.lo + seed.seed % (domain.hi - domain.lo + 1)
    if not delta or delta % spec.grid.step:
        raise ValueError("invalid translation")
    return delta


def sample_mechanism(template: TemplateRef, seed: Sample, binding: Binding,
                     ledger: Ledger) -> ResolvedScene:
    spec, material = template.spec, binding.material
    if (template != binding.template or spec.kind != "mechanism"
            or template.source.material_digest != material.digest
            or sorted(spec.roles) != sorted(p.role for p in material.plates)
            or binding.goal.rule != binding.rule.name):
        raise ValueError("unbound flat material")
    goal = binding.goal
    target_layer = (binding.rule.layer, binding.rule.datatype)
    if (not goal.roles or not set(goal.roles) <= set(spec.roles)
            or (goal.layer, goal.datatype) != target_layer
            or any((p.layer, p.datatype) != target_layer
                   for p in material.plates if p.role in goal.roles)):
        raise ValueError("target binding mismatch")
    delta = resolve_delta(template, binding.permissions, binding.seeds, seed, binding.charge,
                          binding.registry, binding.rule)
    grid = spec.grid
    features = []
    for plate in material.plates:
        pm = plate.pm
        coordinates = (pm.x0, pm.y0, pm.x1, pm.y1)
        if any(value % grid.dbu_pm for value in coordinates):
            raise ValueError("material coordinate not exact in DBU")
        rect = Rect(*(value // grid.dbu_pm for value in coordinates))
        grid.check_rect(plate.role, rect)
        actions = []
        for grant in spec.actions:
            if plate.role not in grant.placements:
                continue
            if (grant.owner != material.top or grant.placements != (plate.role,)
                    or grant.definition != ("via" if plate.via else "rect")
                    or (grant.layer, grant.datatype) != (plate.layer, plate.datatype)):
                raise ValueError("wrong placement grant")
            actions.append(grant.action)
        features.append(Feature(plate.role, plate.role, plate.net, plate.layer, plate.datatype,
                                _outline(rect), actions=tuple(actions), protected=not actions))
    if not any(f.role == binding.moving and "translate_x" in f.actions for f in features):
        raise ValueError("unauthorized perturbation")
    before = Scene(binding.rule.digest, grid.dbu_pm, tuple(features), (binding.goal,),
                   edit_step=grid.step, max_actions=spec.limits.max_actions)
    data = flat_gds(material.top, before)
    event_offset = len(ledger.events)
    proof = clean_baseline(data, template, binding.rule, binding.charge, ledger,
                           binding.out, binding.cache)
    initial = replace(before, features=tuple(
        replace(f, points=tuple((x + delta, y) for x, y in f.points))
        if f.role == binding.moving else f for f in features
    ))
    inputs = _digest((template.digest, asdict(initial)))
    placement = place_family(Material(template.source, initial, inputs, 1),
                             "development", "new", binding.registry)
    result = ResolvedScene(grid, before, initial, proof, (("dx", delta),), placement)
    if binding.cache is not None:
        binding.out.mkdir(parents=True, exist_ok=False)
    record = {
        **asdict(result), "template": asdict(template), "sample": asdict(seed),
        "seeds": asdict(binding.seeds), "material": asdict(material), "moving": binding.moving,
        "cache_hit": binding.cache is not None,
        "readback": _read_flat(proof.gds.read_bytes(), material.top, grid.dbu_pm / 1_000_000),
        "events": [asdict(e) for e in ledger.events[event_offset:] if e.request == proof.charge],
    }
    with (binding.out / "sample.json").open("x") as archive:
        json.dump(record, archive, sort_keys=True, default=str)
    return result
