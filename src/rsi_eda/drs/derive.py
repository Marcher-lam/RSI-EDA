"""Derive both controlled arms from the same resolved W16 geometry."""
from collections.abc import Callable
from dataclasses import dataclass, replace

from rsi_eda.core.geometry import gap
from rsi_eda.drs.protocol import PairPlan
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
    missing: tuple[str, ...] = ()
    confounded: tuple[str, ...] = ()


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
        objects = {f.role: box(f) for f in actual.features}
        spacing = gap(objects["left"], objects["right"], d.interval)
        coverage = objects["via"].x0 - objects["right"].x0
        if spacing != d.gap or coverage != margin:
            raise ValueError("registered gap or margin mismatch")
        return Arm(side, baseline.family, baseline.digest, actual, key.digest, spacing, coverage)

    return ArmScenes(plan.identity, (arm("C", d.margins[0]), arm("T", d.margins[1])),
                     ("margin", "via_x"), tuple(missing), tuple(changed))
