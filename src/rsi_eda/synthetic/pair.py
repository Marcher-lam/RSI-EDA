"""Resolve a registered, flat, open spacing task in integer DBU."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from typing import TypedDict

from rsi_eda.core.geometry import Interval, Rect, gap

_LEFT = "left_route"
_RIGHT = "right_route"


def _require_type(name: str, value: object, expected: type[object]) -> None:
    if type(value) is not expected:
        raise ValueError(f"{name} must be a {expected.__name__}")


def _registered(name: str, value: object, expected: object) -> None:
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"{name} must be {expected!r}")


def _identifier(name: str, value: str) -> None:
    _require_type(name, value, str)
    if not re.fullmatch(r"[\w-]+", value):
        raise ValueError(f"{name} may contain only letters, digits, '_' and '-'")


def _rule_name(name: str, value: str) -> None:
    # Only registered rule names may have dot-separated components.
    _require_type(name, value, str)
    file_suffixes = (".py", ".pyw", ".sh", ".tcl", ".rb", ".lym", ".drc", ".lydrc")
    if not re.fullmatch(r"[\w-]+(?:\.[\w-]+)*", value) or value.lower().endswith(file_suffixes):
        raise ValueError(f"{name} must be a rule name")


def _integer(name: str, value: int, minimum: int | None = None) -> None:
    _require_type(name, value, int)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Task:
    run_id: str
    batch_id: str
    task_id: str
    revision: int
    family_id: str
    root_seed: int

    def validate(self) -> None:
        _identifier("task.run_id", self.run_id)
        _identifier("task.batch_id", self.batch_id)
        _identifier("task.task_id", self.task_id)
        _identifier("task.family_id", self.family_id)
        _integer("task.revision", self.revision, 0)
        _integer("task.root_seed", self.root_seed, 0)


@dataclass(frozen=True, slots=True, kw_only=True)
class Grid:
    dbu_pm: int
    step: int
    origin_x: int
    origin_y: int
    rounding: str

    def validate(self) -> None:
        _integer("grid.dbu_pm", self.dbu_pm, 1)
        _integer("grid.step", self.step, 1)
        _integer("grid.origin_x", self.origin_x)
        _integer("grid.origin_y", self.origin_y)
        _registered("grid.rounding", self.rounding, "exact")

    def _check(self, name: str, coordinate: int, origin: int) -> None:
        if (coordinate - origin) % self.step:
            raise ValueError(f"{name} is off grid")

    def check_rect(self, name: str, rect: Rect) -> None:
        _require_type(name, rect, Rect)
        self._check(f"{name}.x0", rect.x0, self.origin_x)
        self._check(f"{name}.x1", rect.x1, self.origin_x)
        self._check(f"{name}.y0", rect.y0, self.origin_y)
        self._check(f"{name}.y1", rect.y1, self.origin_y)

    def check_interval(self, interval: Interval) -> None:
        _require_type("interval", interval, Interval)
        self._check("interval.lo", interval.lo, self.origin_y)
        self._check("interval.hi", interval.hi, self.origin_y)


@dataclass(frozen=True, slots=True, kw_only=True)
class Grant:
    owner: str
    definition: str
    layer: int
    datatype: int
    action: str
    placements: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Budget:
    max_actions: int
    max_drc: int
    timeout_s: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Incidental:
    rule: str
    region: Rect
    min_count: int
    max_count: int
    must_clear: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class PairProfile:
    """Trusted registration supplied by Runtime, never by the geometry proposal.

    Partitions name the required nets in left/right order. Bounds apply to
    both rectangles. max_dx caps the absolute horizontal displacement in DBU.
    """

    cell_id: str
    template_version: str
    sampler_version: str
    source: str
    source_license: str
    material_digest: str
    grid: Grid
    rule_bundle: str
    top: str
    layer: int
    datatype: int
    rule: str
    tolerance_dbu: int
    grant: Grant
    partitions: tuple[str, str]
    bounds: Rect
    max_dx: int
    budget: Budget
    allowed_incidental: tuple[Incidental, ...]


class PairSpec(TypedDict):
    """Runtime binds task and profile to a single proposed baseline and x delta."""

    task: Task
    profile: PairProfile
    left: Rect
    right: Rect
    move_role: str
    dx: int
    target_id: str
    window: Rect
    interval: Interval
    min_count: int
    max_count: int


@dataclass(frozen=True, slots=True)
class Pair:
    left: Rect
    right: Rect


@dataclass(frozen=True, slots=True, kw_only=True)
class Target:
    target_id: str
    rule: str
    layer: int
    datatype: int
    window: Rect
    interval: Interval
    min_count: int
    max_count: int
    tolerance_dbu: int
    allowed_incidental: tuple[Incidental, ...]
    object_roles: tuple[str, str] = (_LEFT, _RIGHT)
    relation: str = "spacing"
    axis: str = "y"
    expect: str = "violation"
    match_policy: str = "unique_pair_and_window_v1"
    completion: str = "remove_bound_markers"


@dataclass(frozen=True, slots=True, kw_only=True)
class PairCase:
    task: Task
    profile: PairProfile
    sample_seed: int
    baseline: Pair
    initial: Pair
    dx: int
    target: Target
    fixed_roles: tuple[str, ...] = (_LEFT,)
    check_scope: str = "full"
    solvability: str = "open"
    acceptance: str = "target_strict"
    snapshot: str = "empty"
    read_policy: str = "read_only"
    retest_revisions: tuple[str, ...] = ()


def _sample_seed(task: Task, sampler_version: str) -> int:
    parts = (
        task.root_seed,
        sampler_version,
        task.batch_id,
        task.task_id,
        task.revision,
        "open_spacing",
    )
    encoded = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(sha256(encoded).digest()[:8], "big")


def _validate_grant(profile: PairProfile) -> None:
    grant = profile.grant
    _require_type("grant", grant, Grant)
    _registered("grant.owner", grant.owner, profile.top)
    _registered("grant.definition", grant.definition, "rect")
    _registered("grant.layer", grant.layer, profile.layer)
    _registered("grant.datatype", grant.datatype, profile.datatype)
    _registered("grant.action", grant.action, "translate_x")
    _registered("grant.placements", grant.placements, (_RIGHT,))


def _validate_profile(profile: PairProfile) -> None:
    _require_type("profile", profile, PairProfile)
    _registered("template_version", profile.template_version, "pair-v1")
    _registered("sampler_version", profile.sampler_version, "declared-v1")
    _identifier("cell_id", profile.cell_id)
    _identifier("source", profile.source)
    _identifier("source_license", profile.source_license)
    _require_type("material_digest", profile.material_digest, str)
    if not re.fullmatch("[a-fA-F0-9]{64}", profile.material_digest):
        raise ValueError("material_digest must be a SHA-256 hex digest")
    _identifier("rule_bundle", profile.rule_bundle)
    _identifier("top", profile.top)
    _rule_name("rule", profile.rule)
    _integer("layer", profile.layer, 0)
    _integer("datatype", profile.datatype, 0)
    _integer("max_dx", profile.max_dx, 1)
    _integer("tolerance_dbu", profile.tolerance_dbu, 0)
    _validate_grant(profile)
    _require_type("partitions", profile.partitions, tuple)
    if len(profile.partitions) != 2 or profile.partitions[0] == profile.partitions[1]:
        raise ValueError("partitions must identify two separate nets")
    for net in profile.partitions:
        _identifier("partitions", net)
    _require_type("budget", profile.budget, Budget)
    _integer("budget.max_actions", profile.budget.max_actions, 1)
    _integer("budget.max_drc", profile.budget.max_drc, 1)
    _integer("budget.timeout_s", profile.budget.timeout_s, 1)
    _require_type("grid", profile.grid, Grid)
    profile.grid.validate()
    _validate_incidentals(profile.grid, profile.allowed_incidental)


def _validate_incidentals(grid: Grid, entries: tuple[Incidental, ...]) -> None:
    _require_type("allowed_incidental", entries, tuple)
    for index, item in enumerate(entries):
        prefix = f"allowed_incidental[{index}]"
        _require_type(prefix, item, Incidental)
        _rule_name(f"{prefix}.rule", item.rule)
        grid.check_rect(f"{prefix}.region", item.region)
        _integer(f"{prefix}.min_count", item.min_count, 0)
        _integer(f"{prefix}.max_count", item.max_count, item.min_count)
        _require_type(f"{prefix}.must_clear", item.must_clear, bool)


def _validate_spec(spec: PairSpec) -> None:
    fields = PairSpec.__annotations__.keys()
    missing = fields - spec.keys()
    extra = spec.keys() - fields
    if missing:
        raise ValueError(f"missing fields: {sorted(missing)}")
    if extra:
        raise ValueError(f"unregistered fields: {sorted(extra)}")
    _registered("move_role", spec["move_role"], _RIGHT)
    _require_type("task", spec["task"], Task)
    spec["task"].validate()
    _identifier("target_id", spec["target_id"])
    _integer("min_count", spec["min_count"], 1)
    _integer("max_count", spec["max_count"], spec["min_count"])
    _validate_profile(spec["profile"])


def _validate_geometry(spec: PairSpec) -> None:
    profile = spec["profile"]
    left, right, dx = spec["left"], spec["right"], spec["dx"]
    grid = profile.grid
    _integer("dx", dx)
    if dx == 0 or abs(dx) > profile.max_dx or dx % grid.step:
        raise ValueError("dx must be a nonzero, permitted grid displacement")
    bounds = profile.bounds
    grid.check_rect("bounds", bounds)
    grid.check_rect("window", spec["window"])
    for name, rect in (("left", left), ("right", right)):
        grid.check_rect(name, rect)
        if not (
            bounds.x0 <= rect.x0
            and rect.x1 <= bounds.x1
            and bounds.y0 <= rect.y0
            and rect.y1 <= bounds.y1
        ):
            raise ValueError(f"{name} outside bounds")
    grid.check_interval(spec["interval"])
    spacing = gap(left, right, spec["interval"])
    if spacing <= 0:
        raise ValueError("right must be separated from left")
    if spacing + dx <= 0 or right.x1 + dx > bounds.x1:
        raise ValueError("dx would touch left or leave bounds")


def resolve(spec: PairSpec) -> PairCase:
    """Construct both states without asserting DRC cleanliness or admission."""
    _validate_spec(spec)
    _validate_geometry(spec)
    task, profile = spec["task"], spec["profile"]
    left, right, dx = spec["left"], spec["right"], spec["dx"]
    shifted = Rect(right.x0 + dx, right.y0, right.x1 + dx, right.y1)
    return PairCase(
        task=task,
        profile=profile,
        sample_seed=_sample_seed(task, profile.sampler_version),
        baseline=Pair(left, right),
        initial=Pair(left, shifted),
        dx=dx,
        target=Target(
            target_id=spec["target_id"],
            rule=profile.rule,
            layer=profile.layer,
            datatype=profile.datatype,
            window=spec["window"],
            interval=spec["interval"],
            min_count=spec["min_count"],
            max_count=spec["max_count"],
            tolerance_dbu=profile.tolerance_dbu,
            allowed_incidental=profile.allowed_incidental,
        ),
    )
