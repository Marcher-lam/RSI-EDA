"""Derive both controlled arms from the same resolved W16 geometry."""
from collections.abc import Callable
from dataclasses import dataclass, replace

from rsi_eda.core.geometry import Interval, gap
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.measure import measure
from rsi_eda.drs.protocol import Design, PairPlan
from rsi_eda.memory.request import canonical_digest
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.mechanism_backend import box
from rsi_eda.wide.signature import Scene, scene_signature


@dataclass(frozen=True)
class Baseline:
    family: str
    scene: Scene

    @property
    def digest(self) -> str:
        return canonical_digest(self)


@dataclass(frozen=True)
class Arm:
    side: str
    family: str
    baseline: str
    scene: Scene
    signature: str
    gap: int
    margin: int


@dataclass(frozen=True)
class ArmScenes:
    identity: str
    arms: tuple[Arm, Arm]
    changes: tuple[str, ...]
    baseline: Baseline
    missing: tuple[str, ...] = ()
    confounded: tuple[str, ...] = ()

    def verify(self, plan: PairPlan) -> None:
        """Rebuild both comparisons from the one baseline, without calling the backend."""
        c, t = self.arms
        expected = derive_arms(plan, self.baseline, lambda side, _: c.scene if side == "C" else t.scene)
        if self != expected:
            raise ValueError("inconsistent pair derivation")


def joint_spacing(scene: Scene, interval: Interval) -> int:
    """Measure both metal unions over exactly the registered y projection."""
    metal = {f.role: f for f in scene.features if (f.layer, f.datatype) == (1, 0)}
    objects = {role: ObjectView(role, f.layer, f.datatype, box(f), f.source,
                                editable=bool(f.actions), protected=f.protected)
               for role, f in metal.items()}
    groups = tuple(tuple(r for r, f in metal.items() if f.net == metal[side].net)
                   for side in ("left", "right"))
    result = measure("spacing", objects, interval, groups)
    if not result.decidable or result.value is None:
        raise ValueError("undecidable joint spacing")
    return result.value


def _check_partitions(scene: Scene) -> None:
    """Flat W16: metal needs edge contact, a VIA needs positive overlap."""
    groups = {f.role: {f.role} for f in scene.features}
    for i, a in enumerate(scene.features):
        if a.role != "via" and (a.layer, a.datatype) != (1, 0):
            raise ValueError("unregistered metal or VIA layer")
        r = box(a)
        points = a.points[:-1] if a.points[-1] == a.points[0] else a.points
        if len(points) != 4 or any(x != u and y != v for (x, y), (u, v)
                                   in zip(points, (*points[1:], points[0]))):
            raise ValueError("controlled geometry requires rectangles")
        for b in scene.features[:i]:
            s = box(b)
            dx = min(r.x1, s.x1) - max(r.x0, s.x0)
            dy = min(r.y1, s.y1) - max(r.y0, s.y0)
            via = "via" in (a.role, b.role)
            if min(dx, dy) > 0 or (not via and min(dx, dy) == 0 and max(dx, dy) > 0):
                connected = groups[a.role] | groups[b.role]
                for role in connected:
                    groups[role] = connected
    for shape in scene.features:
        if groups[shape.role] != {f.role for f in scene.features if f.net == shape.net}:
            raise ValueError("physical partition differs from registered nets")


def start_measurements(scene: Scene, design: Design) -> tuple[int, int]:
    """Check actual fixed edges and return spacing and the directed VIA margin."""
    _check_partitions(scene)
    objects = {f.role: box(f) for f in scene.features}
    left, right, via = (objects[k] for k in ("left", "right", "via"))
    span = design.interval
    goal, = scene.goals
    window = goal.window
    if (goal.interval != span or not window.x0 <= left.x1 < right.x0 <= window.x1
            or not window.y0 <= span.lo < span.hi <= window.y1):
        raise ValueError("goal window inconsistent with measurements")
    if not span.lo <= via.y0 < via.y1 <= span.hi:
        raise ValueError("VIA projection outside registered interval")
    spacing = joint_spacing(scene, span)
    if spacing != gap(left, right, span) or spacing != design.gap:
        raise ValueError("registered spacing differs from effective edges")
    if not (right.x0 <= via.x0 and via.x1 <= right.x1
            and right.y0 <= via.y0 and via.y1 <= right.y1):
        raise ValueError("via outside metal")
    nets = {f.role: f.net for f in scene.features}
    for name, rect in objects.items():
        if name in ("left", "right", "via"):
            continue
        if max(rect.y0, span.lo) < min(rect.y1, span.hi):
            if ((nets[name] == nets["left"] and rect.x1 == left.x1)
                    or (nets[name] == nets["right"] and rect.x0 == right.x0)):
                raise ValueError("ambiguous initial edge contributor")
        if (max(rect.y0, via.y0) < min(rect.y1, via.y1)
                and max(rect.x0, via.x0) < min(rect.x1, via.x1)):
            raise ValueError("ambiguous VIA support")
    return spacing, via.x0 - right.x0


def derive_arms(plan: PairPlan, baseline: Baseline,
                backend: Callable[[str, Scene], Scene] | None = None) -> ArmScenes:
    plan.verify()
    d = plan.design
    scene = baseline.scene
    features = {f.role: f for f in scene.features}
    scene_signature(scene, GridPolicy(rule_bundle=d.bundle, x_period=1, y_period=1), "v1")
    if not {"via", "left", "right"} <= features.keys():
        raise ValueError("missing required baseline role")
    via, right = features["via"], features["right"]
    goal, = scene.goals
    left = features["left"]
    if (goal.axis != "y" or goal.rule != "SPACE" or goal.relation != "spacing"
            or (goal.layer, goal.datatype) != (1, 0)
            or (left.layer, left.datatype, right.layer, right.datatype) != (1, 0, 1, 0)
            or scene.edit_step <= 0 or d.delta % scene.edit_step
            or scene.max_delta is None or scene.max_delta < d.delta
            or scene.max_actions is None or scene.max_actions < 1
            or scene.bounds is None or box(right).x1 + d.delta > scene.bounds.x1
            or any(f.path or f.source == right.source and f is not right for f in scene.features)):
        raise ValueError("unsupported goal or unauthorized translation")
    if (not baseline.family or goal.interval != d.interval or goal.roles != ("left", "right")
            or via.net != right.net or via.layer == right.layer or right.protected
            or "translate_x" not in right.actions or scene.rule_bundle != d.bundle):
        raise ValueError("unbound VIA baseline")
    start_measurements(scene, d)
    grid = GridPolicy(rule_bundle=d.bundle, x_period=1, y_period=1)

    changed: list[str] = []
    missing: list[str] = []

    def arm(side: str, margin: int) -> Arm:
        dx = box(right).x0 + margin - box(via).x0
        moved = replace(via, points=tuple((x + dx, y) for x, y in via.points))
        expected = replace(scene, features=tuple(moved if f is via else f for f in scene.features))
        expected_via, metal = box(moved), box(right)
        if (expected_via.x1 > metal.x1 or expected_via.y0 < metal.y0 or expected_via.y1 > metal.y1):
            raise ValueError("via outside metal")
        actual = expected if backend is None else backend(side, expected)
        wanted = {f.role: f for f in expected.features}
        observed = {f.role: f for f in actual.features}
        for name in sorted(wanted.keys() | observed.keys()):
            if name not in observed:
                missing.append(f"{side}:{name}")
            elif wanted.get(name) != observed[name]:
                changed.append(f"{side}:{name}")
        if replace(actual, features=expected.features) != expected:
            changed.append(f"{side}:scene")
        if not {"via", "left", "right"} <= observed.keys():
            raise ValueError("unmeasurable arm")
        key = scene_signature(actual, grid, "v1")
        spacing, coverage = start_measurements(actual, d)
        if coverage != margin:
            raise ValueError("registered gap or margin mismatch")
        return Arm(side, baseline.family, baseline.digest, actual, key.digest, spacing, coverage)

    return ArmScenes(plan.identity, (arm("C", d.margins[0]), arm("T", d.margins[1])),
                     ("margin", "via_x"), baseline, tuple(missing), tuple(changed))
