"""Canonical fingerprints of resolved geometry before GDS materialization."""
import json
from dataclasses import asdict, dataclass
from hashlib import sha256

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.synthetic.pair import Incidental
from rsi_eda.synthetic.signature import GridPolicy

Point = tuple[int, int]


@dataclass(frozen=True)
class Instance:
    placement: str
    definition: str
    rotation: int = 0
    mirror: bool = False


@dataclass(frozen=True)
class Feature:
    """One semantic placement role with its top-coordinate contour."""
    role: str
    source: str
    net: str
    layer: int
    datatype: int
    points: tuple[Point, ...]
    path: tuple[Instance, ...] = ()
    actions: tuple[str, ...] = ()
    protected: bool = False


@dataclass(frozen=True)
class Goal:
    rule: str
    roles: tuple[str, ...]
    window: Rect
    interval: Interval | None = None
    axis: str = "y"
    min_count: int = 1
    max_count: int = 1
    allowed_incidental: tuple[Incidental, ...] = ()
    relation: str = "spacing"
    tolerance_dbu: int = 0
    expect: str = "violation"
    match_policy: str = "unique_pair_and_window_v1"
    completion: str = "remove_bound_markers"
    layer: int | None = None
    datatype: int | None = None


@dataclass(frozen=True)
class Scene:
    rule_bundle: str
    dbu_pm: int
    features: tuple[Feature, ...]
    goals: tuple[Goal, ...]
    bounds: Rect | None = None
    edit_step: int = 1
    max_delta: int | None = None
    max_actions: int | None = None


@dataclass(frozen=True)
class SceneKey:
    grid: GridPolicy
    version: str
    phase: Point
    digest: str


def _ring(points: tuple[Point, ...], x: int, y: int) -> tuple[Point, ...]:
    # Retain cyclic adjacency, independent of the first vertex and winding.
    ring = tuple((u - x, v - y) for u, v in points)
    if ring and ring[-1] == ring[0]:
        ring = ring[:-1]
    if len(ring) < 4 or len(set(ring)) != len(ring):
        raise ValueError("invalid contour")
    i = ring.index(min(ring))
    ordered = ring[i:] + ring[:i]
    return min(ordered, ordered[:1] + ordered[:0:-1])


def scene_signature(scene: Scene, rule_grid: GridPolicy, version: str) -> SceneKey:
    if rule_grid.rule_bundle != scene.rule_bundle or not version:
        raise ValueError("unbound rule grid or version")
    roles = {f.role for f in scene.features}
    if not roles or "" in roles or len(roles) != len(scene.features):
        raise ValueError("unique semantic placement roles required")
    if any(not set(g.roles) <= roles for g in scene.goals):
        raise ValueError("unbound target")
    if type(scene.dbu_pm) is not int or scene.dbu_pm <= 0 or any(
        type(coord) is not int for f in scene.features for pt in f.points for coord in pt
    ):
        raise ValueError("integer DBU required")
    features = sorted(scene.features, key=lambda f: f.role)
    x = min(u for f in features for u, _ in f.points)
    y = min(v for f in features for _, v in f.points)
    # First encounter in stable role order numbers each equivalence class once.
    names: dict[tuple[str, str], int] = {}

    def number(namespace: str, name: str) -> int:
        if not name:
            raise ValueError("empty topology identifier")
        return names.setdefault((namespace, name), len(names))

    rows = []
    for f in features:
        path = tuple(
            (number("placement", level.placement), number("definition", level.definition),
             level.rotation, level.mirror)
            for level in f.path
        )
        rows.append((
            f.role, f.layer, f.datatype, _ring(f.points, x, y), path,
            number("source", f.source), number("net", f.net), sorted(f.actions), f.protected,
        ))

    def relative(box: Rect) -> tuple[int, ...]:
        return box.x0 - x, box.y0 - y, box.x1 - x, box.y1 - y

    def goal_key(goal: Goal) -> str:
        target = asdict(goal)
        target["window"] = relative(goal.window)
        if goal.axis not in ("x", "y"):
            raise ValueError("unknown measurement axis")
        if goal.interval is not None:
            anchor = x if goal.axis == "x" else y
            target["interval"] = (goal.interval.lo - anchor, goal.interval.hi - anchor)
        target["allowed_incidental"] = sorted(
            (a.rule, relative(a.region), a.min_count, a.max_count, a.must_clear)
            for a in goal.allowed_incidental
        )
        return json.dumps(target, sort_keys=True, separators=(",", ":"))

    limits = (scene.edit_step, scene.max_delta, scene.max_actions,
              relative(scene.bounds) if scene.bounds else None)
    targets = sorted(map(goal_key, scene.goals))
    phase = (x % rule_grid.x_period, y % rule_grid.y_period)
    data = (asdict(rule_grid), version, phase, scene.dbu_pm, limits, rows, targets)
    encoded = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
    return SceneKey(rule_grid, version, phase, sha256(encoded).hexdigest())
