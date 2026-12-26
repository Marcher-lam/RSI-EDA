"""Two-target repair fixture: four-object layout, checks and prefix assignment."""

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from math import isfinite
from pathlib import Path
from struct import unpack_from
from types import MappingProxyType
from typing import Any, Literal, cast

import klayout.db as db

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.gates.g1 import Admission, Scenario, admit_initial
from rsi_eda.gates.locations import Location
from rsi_eda.gates.pair_checks import CheckEvidence, Endpoint
from rsi_eda.physical.full_drc import DockerConfig, DrcEvidence, check
from rsi_eda.physical.preflight import Preflight, ProbeRecord, ProcessProfile, probe
from rsi_eda.runtime.binding import CheckStatus
from rsi_eda.runtime.budget import Balance, Charge, Event, Ledger, reserve
from rsi_eda.runtime.history import DraftState, start
from rsi_eda.synthetic.pair import (
    Budget,
    Grant,
    Grid,
    PairCase,
    PairProfile,
    PairSpec,
    Target,
    Task,
    resolve,
)

_ROLE_PROPERTY = 1
_GDS_HEADER = b"\x00\x06\x00\x02"
_UNITS = 0x0305
_ENDEL = 0x1100
_DIGEST = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class RepairLayout:
    """Flat multi-object layout used by the independent repair regression."""

    top_cell: str
    dbu: float
    layer: int
    datatype: int
    objects: Mapping[str, Rect]

    def __post_init__(self) -> None:
        if not self.top_cell.strip():
            raise ValueError("expected a named top cell")
        if isinstance(self.dbu, bool) or not isfinite(self.dbu) or self.dbu <= 0:
            raise ValueError("DBU must be finite and positive")
        for value in (self.layer, self.datatype):
            if type(value) is not int or not 0 <= value <= 65535:
                raise ValueError("GDS layer and datatype must be unsigned 16-bit integers")
        objects = dict(self.objects)
        if len(objects) < 2 or any(not role.strip() for role in objects):
            raise ValueError("expected named objects")
        object.__setattr__(self, "objects", MappingProxyType(objects))


@dataclass(frozen=True)
class RepairBound:
    """File bytes and the four-object layout read back from exactly those bytes."""

    path: Path
    sha256: str
    layout: RepairLayout


def _encode(layout: RepairLayout) -> bytes:
    source = db.Layout()
    source.dbu = layout.dbu
    top = source.create_cell(layout.top_cell)
    layer = source.layer(layout.layer, layout.datatype)
    for role, rect in layout.objects.items():
        box = db.Box(rect.x0, rect.y0, rect.x1, rect.y1)
        top.shapes(layer).insert(box).set_property(_ROLE_PROPERTY, role)
    options = db.SaveLayoutOptions()
    options.format = "GDS2"
    options.gds2_write_timestamps = False
    return source.write_bytes(options)


def _stream_units(raw: bytes, expected_objects: int) -> bytes:
    offset = elements = 0
    units = b""
    while offset + 4 <= len(raw):
        size, tag = unpack_from(">HH", raw, offset)
        if size < 4 or size % 2 or offset + size > len(raw):
            raise ValueError("invalid GDSII record length")
        if tag == _UNITS:
            if units or size != 20:
                raise ValueError("invalid GDS DBU record")
            units = raw[offset + 4 : offset + size]
        elif tag == _ENDEL:
            elements += 1
        offset += size
    if offset != len(raw) or not units:
        raise ValueError("incomplete GDSII stream")
    if elements != expected_objects:
        raise ValueError(
            f"expected {expected_objects} GDS objects, found {elements}"
        )
    return units


def _readback(raw: bytes, expected: RepairLayout, units: bytes) -> RepairLayout:
    if not raw.startswith(_GDS_HEADER):
        raise ValueError("missing GDSII HEADER record")
    disk = db.Layout()
    disk.read_bytes(raw)
    if disk.dbu != expected.dbu * 1e-6 * 1e6:
        raise ValueError(f"GDS DBU mismatch: {disk.dbu} != {expected.dbu}")
    if disk.cells() != 1:
        raise ValueError("expected one flat GDS cell")
    cell = disk.top_cell()
    if cell.name != expected.top_cell:
        raise ValueError(f"GDS top cell mismatch: {cell.name!r} != {expected.top_cell!r}")
    layers = [(info.layer, info.datatype) for info in disk.layer_infos()]
    if layers != [(expected.layer, expected.datatype)]:
        raise ValueError(f"GDS layer/datatype mismatch: {layers}")
    objects: dict[str, Rect] = {}
    for shape in cell.each_shape(disk.layer_indexes()[0]):
        if not shape.is_box():
            raise ValueError("expected a GDS rectangle")
        properties = disk.properties(shape.prop_id)
        if len(properties) != 1 or properties[0][0] != _ROLE_PROPERTY:
            raise ValueError("expected exactly one GDS role property")
        role = properties[0][1]
        if not isinstance(role, str) or role not in expected.objects:
            raise ValueError(f"missing or unknown GDS role: {role!r}")
        if role in objects:
            raise ValueError(f"duplicate GDS object for {role!r}")
        box = shape.bbox()
        objects[role] = Rect(box.left, box.bottom, box.right, box.top)
    if objects != dict(expected.objects):
        raise ValueError(f"GDS role or geometry mismatch: {objects}")
    if _stream_units(raw, len(expected.objects)) != units:
        raise ValueError("GDS DBU or user unit changed on disk")
    return RepairLayout(
        cell.name, expected.dbu, expected.layer, expected.datatype, objects
    )


def read_repair_gds(path: Path, expected: RepairLayout) -> RepairBound:
    """Recheck archived bytes against the expected full layout without writing."""
    raw = path.read_bytes()
    units = _stream_units(_encode(expected), len(expected.objects))
    actual = _readback(raw, expected, units)
    return RepairBound(path, sha256(raw).hexdigest(), actual)


def round_trip(layout: RepairLayout, out: Path) -> RepairBound:
    """Create a new GDSII file. Only a matching readback earns a binding."""
    payload = _encode(layout)
    with out.open("xb") as stream:
        stream.write(payload)
    raw = out.read_bytes()
    actual = _readback(
        raw, layout, _stream_units(payload, len(layout.objects))
    )
    return RepairBound(out, sha256(raw).hexdigest(), actual)


def _touches(left: Rect, right: Rect) -> bool:
    return max(left.x0, right.x0) <= min(left.x1, right.x1) and max(
        left.y0, right.y0
    ) <= min(left.y1, right.y1)


def _contains(rect: Rect, point: Endpoint) -> bool:
    return rect.x0 <= point.x <= rect.x1 and rect.y0 <= point.y <= rect.y1


@dataclass(frozen=True)
class RepairRules:
    """Registered edit permissions, endpoints and partition nets for the fixture."""

    top_cell: str
    dbu: float
    layer: int
    datatype: int
    roles: tuple[str, ...]
    fixed_roles: tuple[str, ...]
    editable_roles: tuple[str, ...]
    base: Mapping[str, Rect]
    max_dx: int
    grid_step: int
    grid_origin: tuple[int, int]
    bounds: Rect
    endpoints: tuple[Endpoint, ...]
    partitions: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class RepairChecks:
    """Four-object hard checks compatible with M11 evidence binding."""

    parent_digest: str
    candidate: RepairLayout
    endpoints: tuple[Endpoint, ...] | None
    objects: CheckEvidence
    authorization: CheckEvidence
    protection: CheckEvidence
    reachability: CheckEvidence
    partitions: CheckEvidence
    no_shorts: CheckEvidence
    components: tuple[tuple[str, ...], ...]

    @property
    def status(self) -> CheckStatus:
        items = (
            self.objects,
            self.authorization,
            self.protection,
            self.reachability,
            self.partitions,
            self.no_shorts,
        )
        if any(item.status == "REJECTED" for item in items):
            return "REJECTED"
        if any(item.status == "UNVERIFIED" for item in items):
            return "UNVERIFIED"
        return "PASSED"


def _components(
    roles: tuple[str, ...], objects: Mapping[str, Rect]
) -> tuple[tuple[str, ...], ...]:
    seen: set[str] = set()
    component_list: list[tuple[str, ...]] = []
    for role in roles:
        if role in seen:
            continue
        stack = [role]
        component: list[str] = []
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            component.append(current)
            for other in roles:
                if other not in seen and _touches(
                    objects[current], objects[other]
                ):
                    stack.append(other)
        component_list.append(tuple(component))
    return tuple(component_list)


def inspect_layout(
    rules: RepairRules, parent_digest: str, candidate: RepairLayout
) -> RepairChecks:
    """Check the four-object readback against registered protection and nets."""
    expected = set(rules.roles)
    objects = CheckEvidence(
        "PASSED" if set(candidate.objects) == expected else "REJECTED",
        (f"readback roles: {tuple(sorted(candidate.objects))!r}",),
    )
    unknown = CheckEvidence("UNVERIFIED", ("required role mapping unavailable",))
    authorization = protection = reachability = partitions = no_shorts = unknown
    components: tuple[tuple[str, ...], ...] = ()
    if objects.status == "PASSED":
        metadata_ok = (
            candidate.top_cell == rules.top_cell
            and candidate.dbu == rules.dbu
            and candidate.layer == rules.layer
            and candidate.datatype == rules.datatype
        )
        if not metadata_ok:
            reachability = CheckEvidence(
                "UNVERIFIED",
                ("fixed endpoint coordinate/layer binding differs from readback",),
            )
        auth_reasons: list[str] = []
        if not metadata_ok:
            auth_reasons.append("top cell, DBU or layer/datatype differs")
        prot_reasons: list[str] = []
        if not metadata_ok:
            prot_reasons.append("top cell, DBU or layer/datatype differs")
        for role in rules.roles:
            base = rules.base[role]
            moved = candidate.objects[role]
            if role in rules.editable_roles:
                dx = moved.x0 - base.x0
                if (
                    moved.y0 != base.y0
                    or moved.y1 != base.y1
                    or moved.x1 - moved.x0 != base.x1 - base.x0
                ):
                    auth_reasons.append(f"deformed editable role {role}")
                    prot_reasons.append(f"editable role {role} changed shape")
                elif abs(dx) > rules.max_dx or dx % rules.grid_step:
                    auth_reasons.append(f"displacement {dx} outside registered range for {role}")
                bounds = rules.bounds
                if not (
                    bounds.x0 <= moved.x0
                    and moved.x1 <= bounds.x1
                    and bounds.y0 <= moved.y0
                    and moved.y1 <= bounds.y1
                ):
                    auth_reasons.append(f"role {role} outside edit bounds")
            else:
                if moved != base:
                    auth_reasons.append(f"fixed role {role} changed")
                    prot_reasons.append(f"fixed role {role} changed")
        authorization = CheckEvidence(
            "PASSED" if not auth_reasons else "REJECTED",
            ("registered rigid translate_x per editable role",)
            if not auth_reasons
            else tuple(auth_reasons),
        )
        protection = CheckEvidence(
            "PASSED" if not prot_reasons else "REJECTED",
            ("protected roles and rigid shapes compared exactly",)
            if not prot_reasons
            else tuple(prot_reasons),
        )
        if not metadata_ok:
            pass
        elif not rules.endpoints:
            reachability = CheckEvidence(
                "UNVERIFIED", ("missing fixed endpoint registration",)
            )
        else:
            gaps: list[str] = []
            detached: list[str] = []
            registered: dict[str, set[tuple[int, int]]] = {
                role: set() for role in rules.roles
            }
            for point in rules.endpoints:
                if (
                    not isinstance(point, Endpoint)
                    or point.role not in rules.roles
                    or type(point.x) is not int
                    or type(point.y) is not int
                ):
                    gaps.append(f"invalid endpoint registration: {point!r}")
                elif not _contains(rules.base[point.role], point):
                    gaps.append(f"endpoint not on original role: {point!r}")
                else:
                    registered[point.role].add((point.x, point.y))
                    if not _contains(candidate.objects[point.role], point):
                        detached.append(f"fixed endpoint detached: {point!r}")
            for role in rules.roles:
                if len(registered[role]) < 2:
                    gaps.append(f"need two distinct fixed endpoints for {role}")
            if detached:
                reachability = CheckEvidence("REJECTED", tuple(detached + gaps))
            elif gaps:
                reachability = CheckEvidence("UNVERIFIED", tuple(gaps))
            else:
                reachability = CheckEvidence(
                    "PASSED",
                    (f"fixed endpoints on each solid rectangle: {rules.endpoints!r}",),
                )
        components = _components(rules.roles, candidate.objects)
        nets = rules.partitions
        flat = [role for group in nets for role in group]
        if (
            len(nets) < 2
            or any(not group for group in nets)
            or sorted(flat) != sorted(rules.roles)
        ):
            partitions = no_shorts = CheckEvidence(
                "UNVERIFIED", ("missing distinct net registration",)
            )
        else:
            net_of = {
                role: index
                for index, group in enumerate(nets)
                for role in group
            }
            contacts = [
                (first, second)
                for index, first in enumerate(rules.roles)
                for second in rules.roles[index + 1 :]
                if net_of[first] != net_of[second]
                and _touches(
                    candidate.objects[first], candidate.objects[second]
                )
            ]
            connected = set(map(frozenset, components)) == set(map(frozenset, nets))
            partitions = CheckEvidence(
                "PASSED" if connected else "REJECTED",
                (f"required nets {nets!r}; components {components!r}",),
            )
            no_shorts = CheckEvidence(
                "REJECTED" if contacts else "PASSED",
                (f"cross-net contact={bool(contacts)}",),
            )
    return RepairChecks(
        parent_digest,
        candidate,
        rules.endpoints,
        objects,
        authorization,
        protection,
        reachability,
        partitions,
        no_shorts,
        components,
    )


@dataclass(frozen=True)
class FixtureTarget:
    """One declared fixture target, its frozen initial location and window."""

    target_id: str
    target: Target
    location: Location
    keys: tuple[str, ...]
    window: Rect


@dataclass(frozen=True)
class RepairFixture:
    """Reusable four-object fixture with verified initial evidence."""

    out: Path
    profile_sha256: str
    registration: str
    config_version: str
    task: Task
    scenario: Scenario
    targets: tuple[FixtureTarget, ...]
    assignment: tuple[str, ...]
    layout: RepairLayout
    bound: RepairBound
    evidence: DrcEvidence
    admission: Admission
    initial_checks: RepairChecks
    rules: RepairRules
    preflight: Preflight
    catalog: tuple[str, ...]
    docker: DockerConfig | None
    parent_digest: str
    initial_balance: Balance
    initial_charges: tuple[Event, ...]
    ledger: Ledger
    budget: Budget

    def target(self, target_id: str) -> FixtureTarget:
        for item in self.targets:
            if item.target_id == target_id:
                return item
        raise ValueError(f"unknown target: {target_id}")


def layout_digest(layout: RepairLayout) -> str:
    payload = {
        "top": layout.top_cell,
        "dbu": layout.dbu,
        "layer": layout.layer,
        "datatype": layout.datatype,
        "objects": {
            role: {"x0": rect.x0, "y0": rect.y0, "x1": rect.x1, "y1": rect.y1}
            for role, rect in sorted(layout.objects.items())
        },
    }
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _rect(data: object) -> Rect:
    if not isinstance(data, dict):
        raise ValueError("rectangle must be an object")
    raw = cast(dict[str, Any], data)
    values = []
    for key in ("x0", "y0", "x1", "y1"):
        value = raw.get(key)
        if type(value) is not int:
            raise ValueError(f"rectangle {key} must be an integer")
        values.append(value)
    return Rect(*values)


def _interval(data: object) -> Interval:
    if not isinstance(data, dict):
        raise ValueError("interval must be an object")
    raw = cast(dict[str, Any], data)
    lo, hi = raw.get("lo"), raw.get("hi")
    if type(lo) is not int or type(hi) is not int:
        raise ValueError("interval endpoints must be integers")
    return Interval(lo, hi)


def _target(data: object, layout_roles: set[str], catalog: tuple[str, ...]) -> Target:
    if not isinstance(data, dict):
        raise ValueError("target must be an object")
    raw = cast(dict[str, Any], data)
    roles = raw.get("object_roles")
    if (
        not isinstance(roles, list)
        or len(roles) != 2
        or not all(isinstance(role, str) for role in roles)
        or any(role not in layout_roles for role in roles)
    ):
        raise ValueError("target object_roles must name two layout roles")
    fields = {
        key: raw.get(key)
        for key in ("target_id", "rule", "layer", "datatype", "min_count",
                    "max_count", "tolerance_dbu")
    }
    if not all(isinstance(fields[key], str) for key in ("target_id", "rule")):
        raise ValueError("target_id and rule must be strings")
    if any(type(fields[key]) is not int for key in ("layer", "datatype")):
        raise ValueError("target layer and datatype must be integers")
    if any(
        type(fields[key]) is not int
        for key in ("min_count", "max_count", "tolerance_dbu")
    ):
        raise ValueError("target counts and tolerance must be integers")
    if fields["rule"] not in catalog:
        raise ValueError("target rule must come from the full catalog")
    if fields["min_count"] != 1 or fields["max_count"] != 1:
        raise ValueError("M20 requires one marker per target")
    if raw.get("expect", "violation") != "violation":
        raise ValueError("M20 targets expect a violation")
    if raw.get("allowed_incidental", []) != []:
        raise ValueError("M20 fixture requires an empty incidental list")
    return Target(
        target_id=cast(str, fields["target_id"]),
        rule=cast(str, fields["rule"]),
        layer=cast(int, fields["layer"]),
        datatype=cast(int, fields["datatype"]),
        window=_rect(raw.get("window")),
        interval=_interval(raw.get("interval")),
        min_count=cast(int, fields["min_count"]),
        max_count=cast(int, fields["max_count"]),
        tolerance_dbu=cast(int, fields["tolerance_dbu"]),
        allowed_incidental=(),
        object_roles=(cast(list[str], roles)[0], cast(list[str], roles)[1]),
        expect="violation",
    )


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate profile field")
    return data


def _finite_float(value: str) -> float:
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"non-finite JSON number: {value}")
    return number


def _process(data: object) -> Preflight:
    if not isinstance(data, dict):
        raise ValueError("process must be an object")
    raw = dict(cast(dict[str, Any], data))
    observed_raw = raw.pop("observed", None)
    if not isinstance(observed_raw, dict):
        raise ValueError("process.observed must be an object")
    observed = dict(cast(dict[str, Any], observed_raw))
    rules = observed.pop("spacing_rules", None)
    if not isinstance(rules, list):
        raise ValueError("spacing_rules must be an array")
    normalized: list[tuple[object, ...]] = []
    for row in cast(list[object], rules):
        if not isinstance(row, list | tuple) or len(row) != 3:
            raise ValueError("spacing_rules rows must have three fields")
        normalized.append(tuple(cast(list[object] | tuple[object, ...], row)))
    observed["spacing_rules"] = frozenset(normalized)
    dbu_nm = raw.get("dbu_nm")
    if not isinstance(dbu_nm, str):
        raise ValueError("dbu_nm requires an exact decimal string")
    try:
        raw["dbu_nm"] = Decimal(dbu_nm)
    except InvalidOperation as exc:
        raise ValueError(f"invalid dbu_nm: {exc}") from exc
    origin = raw.get("grid_origin_dbu")
    if (
        not isinstance(origin, list)
        or len(origin) != 2
        or any(type(value) is not int for value in origin)
    ):
        raise ValueError("grid_origin_dbu must be two integers")
    raw["grid_origin_dbu"] = (origin[0], origin[1])
    try:
        return probe(ProcessProfile(observed=ProbeRecord(**observed), **raw))
    except TypeError as exc:
        raise ValueError(f"invalid process fields: {exc}") from exc


def _docker(data: object) -> DockerConfig | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("docker must be an object or null")
    raw = dict(cast(dict[str, Any], data))
    allowed = {"executable", "deck", "cpus", "memory_bytes", "platform"}
    extra = set(raw) - allowed
    if extra:
        raise ValueError(f"unregistered docker fields: {sorted(extra)}")
    if (
        not all(type(raw.get(key)) is int and cast(int, raw.get(key)) > 0
                for key in ("cpus", "memory_bytes"))
        or not isinstance(raw.get("platform"), str)
        or not cast(str, raw["platform"]).strip()
        or not isinstance(raw.get("deck"), str)
        or not Path(cast(str, raw["deck"])).is_absolute()
        or not isinstance(raw.get("executable"), str)
        or not Path(cast(str, raw["executable"])).is_absolute()
    ):
        raise ValueError(
            "Docker requires explicit limits, platform and absolute host paths"
        )
    deck = Path(cast(str, raw.pop("deck")))
    return DockerConfig(deck=deck, **raw)


@dataclass(frozen=True)
class RepairRegistration:
    profile_sha256: str
    registration: str
    config_version: str
    attempt_id: int
    task: Task
    preflight: Preflight
    catalog: tuple[str, ...]
    docker: DockerConfig | None
    top_cell: str
    dbu_pm: int
    layer: int
    datatype: int
    objects: Mapping[str, Rect]
    targets: tuple[Target, ...]
    assignment: tuple[str, ...]
    fixed_roles: tuple[str, ...]
    editable_roles: tuple[str, ...]
    max_dx: int
    grid_step: int
    bounds: Rect
    partitions: tuple[tuple[str, ...], ...]
    endpoints: tuple[Endpoint, ...]
    max_drc: int
    timeout_s: int

    @property
    def layout(self) -> RepairLayout:
        return RepairLayout(
            self.top_cell,
            self.dbu_pm / 1_000_000,
            self.layer,
            self.datatype,
            self.objects,
        )

    @property
    def rules(self) -> RepairRules:
        layout = self.layout
        return RepairRules(
            top_cell=layout.top_cell,
            dbu=layout.dbu,
            layer=layout.layer,
            datatype=layout.datatype,
            roles=tuple(layout.objects),
            fixed_roles=self.fixed_roles,
            editable_roles=self.editable_roles,
            base=MappingProxyType(dict(layout.objects)),
            max_dx=self.max_dx,
            grid_step=self.grid_step,
            grid_origin=cast(tuple[int, int], self.preflight.profile.grid_origin_dbu),
            bounds=self.bounds,
            endpoints=self.endpoints,
            partitions=self.partitions,
        )

    @property
    def budget(self) -> Budget:
        return Budget(max_actions=1, max_drc=self.max_drc, timeout_s=self.timeout_s)

    def case_for(self, target_id: str) -> PairCase:
        for target in self.targets:
            if target.target_id == target_id:
                return _pair_case(
                    self.task, self.layout, self.rules, target, self.profile_sha256, self.budget
                )
        raise ValueError(f"unknown target: {target_id}")


def _load_profile(data: object, profile_sha256: str) -> RepairRegistration:
    if not isinstance(data, dict):
        raise ValueError("profile must be an object")
    raw = dict(cast(dict[str, Any], data))
    registration = raw.get("registration")
    if registration not in ("M20", "M20-offline"):
        raise ValueError("not an M20 registration")
    config_version = raw.get("config_version")
    if not isinstance(config_version, str) or not config_version.strip():
        raise ValueError("missing config_version")
    attempt_id = raw.get("attempt_id")
    if type(attempt_id) is not int or attempt_id < 0:
        raise ValueError("invalid attempt_id")
    try:
        task_data = cast(dict[str, Any], raw["task"])
        task = Task(
            run_id=cast(str, task_data["run_id"]),
            batch_id=cast(str, task_data["batch_id"]),
            task_id=cast(str, task_data["task_id"]),
            revision=cast(int, task_data["revision"]),
            family_id=cast(str, task_data["family_id"]),
            root_seed=cast(int, task_data["root_seed"]),
        )
        task.validate()
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid task: {exc}") from exc
    preflight = _process(raw.get("process"))
    if not preflight.runnable:
        raise ValueError(f"preflight: {preflight.gaps}")
    catalog_raw = raw.get("catalog")
    if (
        not isinstance(catalog_raw, list)
        or not catalog_raw
        or any(not isinstance(name, str) or not name.strip() for name in catalog_raw)
        or len(set(catalog_raw)) != len(catalog_raw)
    ):
        raise ValueError("invalid full rule catalog")
    catalog = tuple(cast(list[str], catalog_raw))
    docker = _docker(raw.get("docker"))
    layout_data = raw.get("layout")
    if not isinstance(layout_data, dict):
        raise ValueError("layout must be an object")
    layout_raw = cast(dict[str, Any], layout_data)
    top = layout_raw.get("top")
    layer = layout_raw.get("layer")
    datatype = layout_raw.get("datatype")
    dbu_pm = layout_raw.get("dbu_pm")
    if not isinstance(top, str) or not top.strip():
        raise ValueError("layout top must be a name")
    if type(layer) is not int or type(datatype) is not int:
        raise ValueError("layout layer and datatype must be integers")
    if type(dbu_pm) is not int or dbu_pm <= 0:
        raise ValueError("layout dbu_pm must be a positive integer")
    objects_raw = layout_raw.get("objects")
    if not isinstance(objects_raw, dict):
        raise ValueError("layout objects must be an object")
    objects: dict[str, Rect] = {}
    for role, value in cast(dict[str, object], objects_raw).items():
        if not isinstance(role, str) or not role.strip():
            raise ValueError("layout role must be a name")
        objects[role] = _rect(value)
    layout_roles = set(objects)
    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, list):
        raise ValueError("targets must be an array")
    targets = tuple(_target(item, layout_roles, catalog) for item in targets_raw)
    if len(targets) != 2:
        raise ValueError("M20 requires exactly two targets")
    pair_roles = {role for target in targets for role in target.object_roles}
    if len(pair_roles) != 4 or pair_roles != layout_roles:
        raise ValueError("two pairs must cover four distinct roles")
    target_ids = [target.target_id for target in targets]
    if len(set(target_ids)) != len(target_ids):
        raise ValueError("duplicate target ids")
    assignment_raw = raw.get("assignment")
    if (
        not isinstance(assignment_raw, list)
        or len(assignment_raw) != len(targets)
        or not all(isinstance(item, str) for item in assignment_raw)
        or sorted(cast(list[str], assignment_raw)) != sorted(target_ids)
    ):
        raise ValueError("assignment must be a permutation of target ids")
    assignment = tuple(cast(list[str], assignment_raw))
    fixed_raw = raw.get("fixed_roles")
    editable_raw = raw.get("editable_roles")
    if (
        not isinstance(fixed_raw, list)
        or not isinstance(editable_raw, list)
        or not all(isinstance(role, str) and role in layout_roles for role in fixed_raw + editable_raw)
    ):
        raise ValueError("roles must come from the layout objects")
    fixed_roles = tuple(cast(list[str], fixed_raw))
    editable_roles = tuple(cast(list[str], editable_raw))
    if len(fixed_roles) != 2 or len(editable_roles) != 2:
        raise ValueError("fixed and editable groups each require exactly two distinct roles")
    if set(fixed_roles) & set(editable_roles) or (
        set(fixed_roles) | set(editable_roles)
    ) != layout_roles:
        raise ValueError("fixed and editable roles must partition the layout objects")
    for target in targets:
        left_role, right_role = target.object_roles
        if left_role not in fixed_roles or right_role not in editable_roles:
            raise ValueError("target roles must match fixed left and editable right")
    max_dx = raw.get("max_dx")
    grid_step = raw.get("grid_step")
    if type(max_dx) is not int or max_dx <= 0:
        raise ValueError("max_dx must be a positive integer")
    if type(grid_step) is not int or grid_step <= 0:
        raise ValueError("grid_step must be a positive integer")
    if max_dx < grid_step:
        raise ValueError("max_dx must permit at least one grid step")
    bounds = _rect(raw.get("bounds"))
    partitions_raw = raw.get("partitions")
    if not isinstance(partitions_raw, list) or len(partitions_raw) < 2:
        raise ValueError("partitions must list at least two nets")
    partitions: list[tuple[str, ...]] = []
    for group in partitions_raw:
        if (
            not isinstance(group, list)
            or not group
            or not all(isinstance(role, str) and role in layout_roles for role in group)
        ):
            raise ValueError("partition nets must list layout roles")
        partitions.append(tuple(cast(list[str], group)))
    if sorted(role for group in partitions for role in group) != sorted(layout_roles):
        raise ValueError("partitions must cover each layout role once")
    endpoints_raw = raw.get("endpoints")
    if not isinstance(endpoints_raw, list):
        raise ValueError("endpoints must be an array")
    endpoints: list[Endpoint] = []
    for item in endpoints_raw:
        if not isinstance(item, dict):
            raise ValueError("endpoint must be an object")
        entry = cast(dict[str, Any], item)
        point_role, x, y = entry.get("role"), entry.get("x"), entry.get("y")
        if not isinstance(point_role, str) or point_role not in layout_roles:
            raise ValueError("endpoint role must be a layout role")
        if type(x) is not int or type(y) is not int:
            raise ValueError("endpoint coordinates must be integers")
        endpoints.append(Endpoint(role=point_role, x=x, y=y))
    budget_raw = raw.get("budget")
    if not isinstance(budget_raw, dict):
        raise ValueError("budget must be an object")
    budget = cast(dict[str, Any], budget_raw)
    max_drc, timeout_s = budget.get("max_drc"), budget.get("timeout_s")
    if type(max_drc) is not int or max_drc < 1:
        raise ValueError("budget.max_drc must be a positive integer")
    if type(timeout_s) is not int or timeout_s < 1:
        raise ValueError("budget.timeout_s must be a positive integer")
    approved = preflight.profile
    if approved.top_cell != top or approved.layer != layer or approved.datatype != datatype:
        raise ValueError("process and layout registration mismatch")
    if approved.dbu_nm != Decimal(dbu_pm) / 1000:
        raise ValueError("process and layout DBU mismatch")
    if approved.spacing_rule != targets[0].rule or any(
        target.rule != targets[0].rule
        or target.layer != layer
        or target.datatype != datatype
        for target in targets
    ):
        raise ValueError("targets must match the approved rule and layer")
    if not preflight.actual.spacing_rules & {(approved.spacing_rule, layer, datatype)}:
        raise ValueError("approved rule missing from probe")
    if bool(preflight.actual.image_digest) != (docker is not None):
        raise ValueError("Docker binding mismatch")
    origin = approved.grid_origin_dbu
    if (
        not isinstance(origin, tuple)
        or len(origin) != 2
        or any(type(value) is not int for value in origin)
    ):
        raise ValueError("process grid origin is missing")
    if approved.grid_dbu != grid_step:
        raise ValueError("process grid and layout grid_step mismatch")
    grid = Grid(
        dbu_pm=dbu_pm,
        step=grid_step,
        origin_x=origin[0],
        origin_y=origin[1],
        rounding="exact",
    )
    try:
        grid.check_rect("bounds", bounds)
        for role, rect in objects.items():
            grid.check_rect(f"object {role}", rect)
        for target in targets:
            grid.check_rect(f"target {target.target_id} window", target.window)
            grid.check_interval(target.interval)
    except ValueError as exc:
        raise ValueError(f"layout is off the registered grid: {exc}") from exc
    return RepairRegistration(
        profile_sha256=profile_sha256,
        registration=cast(str, registration),
        config_version=config_version,
        attempt_id=attempt_id,
        task=task,
        preflight=preflight,
        catalog=catalog,
        docker=docker,
        top_cell=top,
        dbu_pm=dbu_pm,
        layer=layer,
        datatype=datatype,
        objects=MappingProxyType(objects),
        targets=targets,
        assignment=assignment,
        fixed_roles=fixed_roles,
        editable_roles=editable_roles,
        max_dx=max_dx,
        grid_step=grid_step,
        bounds=bounds,
        partitions=tuple(partitions),
        endpoints=tuple(endpoints),
        max_drc=max_drc,
        timeout_s=timeout_s,
    )


def _write_json(path: Path, payload: object) -> None:
    raw = json.dumps(payload, sort_keys=True, indent=2) + "\n"
    with path.open("x") as stream:
        stream.write(raw)


def parse_repair_profile(raw: bytes) -> RepairRegistration:
    """Decode the predeclared layout and checks offline without launching a tool."""
    try:
        data = json.loads(
            raw,
            object_pairs_hook=_unique,
            parse_float=_finite_float,
            parse_constant=_finite_float,
        )
    except (ValueError, InvalidOperation) as exc:
        raise ValueError(f"invalid profile: {exc}") from exc
    try:
        registration = _load_profile(data, sha256(raw).hexdigest())
    except (KeyError, TypeError, InvalidOperation) as exc:
        raise ValueError(f"invalid profile: {exc}") from exc
    for target_id in registration.assignment:
        try:
            registration.case_for(target_id)
        except ValueError as exc:
            raise ValueError(f"unusable draft for {target_id}: {exc}") from exc
    return registration


def prepare_repair_fixture(profile: Path, out: Path) -> RepairFixture:
    """Materialize the four-object fixture, run its initial check and admit it."""
    raw = profile.read_bytes()
    registration = parse_repair_profile(raw)
    out = out.absolute()
    out.mkdir(mode=0o700)
    (out / "profile.json").write_bytes(raw)
    profile_sha256 = registration.profile_sha256
    initial_dir = out / "initial"
    initial_dir.mkdir(mode=0o700)
    bound = round_trip(registration.layout, initial_dir / "layout.gds")
    layout = bound.layout
    ledger = Ledger(
        "M20", {"drc": registration.max_drc}, seconds=registration.timeout_s
    )
    try:
        permit = reserve(
            ledger,
            Charge(
                "drc",
                registration.task.run_id,
                registration.task.task_id,
                registration.task.revision,
                registration.attempt_id,
                "initial",
                "initial",
                bound.sha256,
                batch_id=registration.task.batch_id,
            ),
        )
        evidence = check(
            bound,
            registration.preflight,
            out / "checks",
            permit=permit,
            docker=registration.docker,
        )
    finally:
        _write_json(
            initial_dir / "fees.json",
            {
                "balance": asdict(ledger.balance("drc")),
                "events": [
                    {**asdict(event), "timestamp": event.timestamp.isoformat()}
                    for event in ledger.events
                ],
            },
        )
    if evidence.status != "VERIFIED":
        raise ValueError(
            f"initial check unverified: {evidence.reason or 'missing report'}"
        )
    if sorted(evidence.categories) != sorted(registration.catalog):
        raise ValueError("initial report does not match the registered rule catalog")
    report_copy = initial_dir / "report.lyrdb"
    with report_copy.open("xb") as stream:
        stream.write(evidence.report.read_bytes())
    if (
        evidence.report_sha256 is None
        or sha256(report_copy.read_bytes()).hexdigest() != evidence.report_sha256
    ):
        raise ValueError("copied report digest mismatch")
    parent_digest = layout_digest(layout)
    rules = registration.rules
    checks = inspect_layout(rules, parent_digest, layout)
    if checks.status != "PASSED":
        raise ValueError(f"initial hard checks failed: {checks.status}")
    grant = Grant(
        owner=layout.top_cell,
        definition="rect",
        layer=layout.layer,
        datatype=layout.datatype,
        action="translate_x",
        placements=registration.editable_roles,
    )
    scenario = Scenario(
        targets=registration.targets,
        grant=grant,
        max_dx=registration.max_dx,
        fixed_roles=registration.fixed_roles,
        bounds=registration.bounds,
        solvability="open",
    )
    admission = admit_initial(scenario, evidence)
    if admission.status != "ADMITTED":
        raise ValueError(f"initial admission failed: {admission.reason}")
    goals = {goal.target_id: goal for goal in admission.goals}
    targets: list[FixtureTarget] = []
    for target_id in registration.assignment:
        target = next(item for item in registration.targets if item.target_id == target_id)
        goal = goals.get(target_id)
        if goal is None or goal.count != 1 or len(goal.marker_keys) != 1:
            raise ValueError(
                f"target {target_id} must trigger exactly once at initial state"
            )
        targets.append(
            FixtureTarget(
                target_id=target_id,
                target=target,
                location=Location(target.rule, goal.marker_keys[0]),
                keys=goal.marker_keys,
                window=target.window,
            )
        )
    balance = ledger.balance("drc")
    charges = ledger.events
    _write_json(
        initial_dir / "binding.json",
        {
            "verification_id": evidence.verification_id,
            "status": evidence.status,
            "gds_sha256": bound.sha256,
            "report_sha256": evidence.report_sha256,
            "categories": list(evidence.categories),
            "markers": [
                {
                    "rule": marker.rule,
                    "key": marker.key,
                    "multiplicity": marker.multiplicity,
                }
                for marker in (evidence.markers or ())
            ],
        },
    )
    _write_json(
        out / "fixture.json",
        {
            "profile_sha256": profile_sha256,
            "config_version": registration.config_version,
            "parent_digest": parent_digest,
            "verification_id": evidence.verification_id,
            "gds_sha256": bound.sha256,
            "report_sha256": evidence.report_sha256,
            "assignment": list(registration.assignment),
            "targets": [
                {
                    "target_id": item.target_id,
                    "rule": item.location.rule,
                    "key": item.location.key,
                }
                for item in targets
            ],
            "fees": {
                "limit": balance.limit,
                "reserved": balance.reserved,
                "charged": balance.charged,
                "started": balance.started,
                "completed": balance.completed,
                "failed": balance.failed,
                "not_started": balance.not_started,
            },
        },
    )
    return RepairFixture(
        out=out,
        profile_sha256=profile_sha256,
        registration=registration.registration,
        config_version=registration.config_version,
        task=registration.task,
        scenario=scenario,
        targets=tuple(targets),
        assignment=registration.assignment,
        layout=layout,
        bound=bound,
        evidence=evidence,
        admission=admission,
        initial_checks=checks,
        rules=rules,
        preflight=registration.preflight,
        catalog=registration.catalog,
        docker=registration.docker,
        parent_digest=parent_digest,
        initial_balance=balance,
        initial_charges=charges,
        ledger=ledger,
        budget=registration.budget,
    )


def pair_case_for(fixture: RepairFixture, target_id: str) -> PairCase:
    """Build an M15 draft case for one target pair inside the four-object fixture."""
    return _pair_case(
        fixture.task, fixture.layout, fixture.rules, fixture.target(target_id).target,
        fixture.profile_sha256, fixture.budget,
    )


def _pair_case(
    task: Task, layout: RepairLayout, rules: RepairRules, target: Target,
    profile_sha256: str, budget: Budget,
) -> PairCase:
    left_role, right_role = target.object_roles
    left = layout.objects[left_role]
    right = layout.objects[right_role]
    dx = -rules.grid_step
    declared_right = Rect(right.x0 - dx, right.y0, right.x1 - dx, right.y1)
    grid = Grid(
        dbu_pm=round(layout.dbu * 1_000_000),
        step=rules.grid_step,
        origin_x=rules.grid_origin[0],
        origin_y=rules.grid_origin[1],
        rounding="exact",
    )
    profile = PairProfile(
        cell_id=task.task_id,
        template_version="pair-v1",
        sampler_version="declared-v1",
        source="synthetic",
        source_license="fixture",
        material_digest=profile_sha256,
        grid=grid,
        rule_bundle="fixture",
        top=layout.top_cell,
        layer=layout.layer,
        datatype=layout.datatype,
        rule=target.rule,
        tolerance_dbu=target.tolerance_dbu,
        grant=Grant(
            owner=layout.top_cell,
            definition="rect",
            layer=layout.layer,
            datatype=layout.datatype,
            action="translate_x",
            placements=("right_route",),
        ),
        partitions=("net-a", "net-b"),
        bounds=rules.bounds,
        max_dx=rules.max_dx,
        budget=budget,
        allowed_incidental=(),
    )
    spec = PairSpec(
        task=task,
        profile=profile,
        left=left,
        right=declared_right,
        move_role="right_route",
        dx=dx,
        target_id=target.target_id,
        window=target.window,
        interval=target.interval,
        min_count=target.min_count,
        max_count=target.max_count,
    )
    return resolve(spec)


def draft_for(
    fixture: RepairFixture,
    target_id: str,
    *,
    xor_limit_dbu2: int,
    parent_digest: str | None = None,
) -> DraftState:
    """Start an M15 draft state for one target pair of the fixture."""
    return start(
        pair_case_for(fixture, target_id),
        xor_limit_dbu2=xor_limit_dbu2,
        parent_digest=fixture.parent_digest if parent_digest is None else parent_digest,
    )
