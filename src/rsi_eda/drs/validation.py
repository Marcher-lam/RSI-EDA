"""Read-only acceptance queries over a fixed case and two committed views."""
from dataclasses import dataclass, replace
from types import MappingProxyType

from rsi_eda.drs.derive import Baseline
from rsi_eda.drs.settlement import Experiment
from rsi_eda.memory.binding import Binding
from rsi_eda.memory.match import LocalFacts, Target
from rsi_eda.memory.retrieval import Retrieval, retrieve
from rsi_eda.memory.eligibility import SealedSource
from rsi_eda.memory.request import canonical_digest
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.catalog import Provenance
from rsi_eda.wide.mechanism_backend import box
from rsi_eda.wide.partition import Material, Registry, place_family


@dataclass(frozen=True)
class Independent:
    name: str
    material: Material
    target: Target
    facts: LocalFacts
    retain: bool


@dataclass(frozen=True)
class Row:
    case: Independent
    old: Retrieval
    new: Retrieval
    reason: str
    source: SealedSource


@dataclass(frozen=True)
class RevisionCheck:
    rows: tuple[Row, ...]
    passed: bool


def _registry(experiment: Experiment, cases: tuple[Independent, ...], baseline: Baseline) -> Registry:
    d = experiment.plan.design
    arms = experiment.admission.scenes.arms
    if any(arm.baseline != baseline.digest or arm.family != baseline.family for arm in arms):
        raise ValueError("wrong discovery material")
    scenes = [baseline.scene]
    for arm in arms:
        scenes.append(arm.scene)
        shapes = tuple(replace(f, points=tuple((x + d.delta, y) for x, y in f.points))
                       if f.role == d.role else f for f in arm.scene.features)
        scenes.append(replace(arm.scene, features=shapes))
    source = Provenance("discovery", baseline.family, baseline.digest, "development", "offline")
    discovery = tuple(Material(source, s, canonical_digest(s), 0) for s in scenes)
    sources = tuple(m.source for m in discovery) + tuple(c.material.source for c in cases)
    registry = Registry(GridPolicy(rule_bundle=d.bundle, x_period=1, y_period=1), "v1", 1, sources)
    for sample in discovery:
        placement = place_family(sample, "development", "new", registry)
        if not placement.allowed and placement.reason != "duplicate":
            raise ValueError("invalid discovery family")
    return registry


def _observed(case: Independent) -> bool:
    scene = case.material.scene
    parent = canonical_digest(scene)
    target = case.target
    shapes = {f.role: f for f in scene.features}
    if not {"via", "right"} <= shapes.keys() or len(scene.goals) != 1:
        return False
    via, metal = shapes["via"], shapes["right"]
    goal = scene.goals[0]
    margin = case.facts.values.get("margin")
    return (case.material.input_digest == parent == target.parent_digest
            and target.report_digest == canonical_digest(("accepted", parent))
            and goal.interval is not None and target.interval == (goal.interval.lo, goal.interval.hi)
            and target.rule_id == goal.rule == "SPACE" and via.net == metal.net
            and case.facts.target_net == metal.net and goal.roles == ("left", "right")
            and via.layer != metal.layer and goal.axis == "y"
            and case.facts.dbu == scene.dbu_pm and case.facts.rule_bundle == scene.rule_bundle
            and type(margin) is int and margin == box(via).x0 - box(metal).x0)


def check_scope(old_binding: Binding, new_binding: Binding, independent: tuple[Independent, ...],
                experiment: Experiment, baseline: Baseline) -> RevisionCheck:
    plan = experiment.plan
    claim = plan.selection.claim
    if (not claim or old_binding.commit_id != plan.selection.commit
            or old_binding.snapshot_sha256 != plan.selection.snapshot
            or not new_binding.commit_id or old_binding.commit_id == new_binding.commit_id
            or old_binding.retrieval_strategy != new_binding.retrieval_strategy):
        raise ValueError("wrong read bindings")
    rows = []
    registry = _registry(experiment, independent, baseline)
    seen: set[str] = set()
    for case in independent:
        placement = place_family(case.material, "acceptance", "new", registry)
        isolated = placement.independent and bool(case.name) and case.name not in seen
        seen.add(case.name)
        facts = replace(case.facts, values=MappingProxyType(dict(case.facts.values)),
                        registered_dbu=MappingProxyType(dict(case.facts.registered_dbu)))
        case = replace(case, facts=facts)
        old = retrieve(old_binding, case.target, case.facts, 1)
        new = retrieve(new_binding, case.target, case.facts, 1)
        before = any(s.experience_id == claim.experience and s.revision == claim.revision
                     and s.claim == claim.proposition for s in old.suggestions)
        after = any(s.experience_id == claim.experience and s.revision == claim.revision + 1
                    for s in new.suggestions)
        excluded = any(r.experience_id == claim.experience and r.revision == claim.revision + 1
                       and r.reasons == ("condition not met: margin",) for r in new.rejections)
        correct = before and (after if case.retain else excluded and not after)
        reason = "" if correct and _observed(case) else "scope not reproduced"
        seal = SealedSource(case.material.input_digest, "acceptance", "acceptance", True, reserved=True)
        rows.append(Row(case, old, new, reason if isolated else "not independent", seal))
    passed = {row.case.retain for row in rows} == {True, False} and not any(row.reason for row in rows)
    return RevisionCheck(tuple(rows), passed)
