"""Read-only acceptance queries over a fixed case and two committed views."""
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from types import MappingProxyType

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.drs.derive import Baseline, start_measurements
from rsi_eda.drs.protocol import PairPlan
from rsi_eda.drs.selection import Selection
from rsi_eda.drs.settlement import Experiment
from rsi_eda.memory.binding import Binding
from rsi_eda.memory.match import LocalFacts, Target, match_target
from rsi_eda.memory.retrieval import Retrieval, retrieve
from rsi_eda.memory.eligibility import SealedSource
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.revision import Match, Observation
from rsi_eda.synthetic.pair import Grid, Incidental
from rsi_eda.synthetic.signature import GridPolicy
from rsi_eda.wide.catalog import Provenance
from rsi_eda.wide.coverage import read_proof
from rsi_eda.wide.mechanism_backend import box
from rsi_eda.wide.signature import Feature, Goal, Instance, Scene, scene_signature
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


@dataclass(frozen=True)
class RetrievalScope:
    """Shared old/new retrieval outcome for one independent case."""

    old: Retrieval
    new: Retrieval
    old_hit: bool
    new_hit: bool
    new_excluded: bool
    correct: bool


def observations_complete(required: tuple[str, ...],
                          observations: tuple[str, ...]) -> bool:
    """True when every registered required observation was observed."""
    return not required or set(required).issubset(set(observations))


def retrieval_scope(old_binding: Binding, new_binding: Binding, target: Target,
                    facts: LocalFacts, *, experience_id: str,
                    old_revision: int, new_revision: int, claim: str,
                    retain: bool, budget: int = 1,
                    expected_reasons: tuple[str, ...] | None = None
                    ) -> RetrievalScope:
    """Query old/new bindings with main-line retrieval and match logic."""
    old = retrieve(old_binding, target, facts, budget)
    new = retrieve(new_binding, target, facts, budget)
    old_hit = any(
        suggestion.experience_id == experience_id
        and suggestion.revision == old_revision
        and suggestion.claim == claim
        for suggestion in old.suggestions)
    new_hit = any(
        suggestion.experience_id == experience_id
        and suggestion.revision == new_revision
        for suggestion in new.suggestions)
    revision = next(
        (entry for entry in new_binding.entries
         if entry.experience_id == experience_id
         and entry.revision == new_revision), None)
    expected: tuple[str, ...] = ()
    if expected_reasons is not None:
        expected = expected_reasons
    elif revision is not None:
        decision = match_target(new_binding, target, facts, revision)
        if decision.outcome == "filtered":
            expected = decision.reasons
    new_excluded = bool(expected) and any(
        rejection.experience_id == experience_id
        and rejection.revision == new_revision
        and rejection.reasons == expected
        for rejection in new.rejections)
    correct = bool(old_hit and (new_hit if retain
                                else new_excluded and not new_hit))
    return RetrievalScope(old, new, old_hit, new_hit, new_excluded, correct)


def independence_problem(name: str, family: str, aliases: tuple[str, ...],
                         identities: tuple[str, ...], *, seen_names: set[str],
                         seen_families: set[str], seen_identities: set[str],
                         touched_families: tuple[str, ...],
                         touched_identities: tuple[str, ...]) -> str:
    """Shared family/alias/near-duplicate identity isolation check."""
    if not isinstance(name, str) or not name.strip() or name in seen_names:
        return "duplicate or empty case name"
    if not isinstance(family, str) or not family.strip():
        return "missing family"
    if (not isinstance(aliases, tuple)
            or any(not isinstance(item, str) or not item.strip()
                   for item in aliases)):
        return "invalid aliases"
    labels = {family, *aliases}
    if labels & set(touched_families) or labels & seen_families:
        return "not independent"
    if (not isinstance(identities, tuple)
            or any(not isinstance(item, str) or not item.strip()
                   for item in identities)):
        return "invalid identities"
    values = set(identities)
    if values & set(touched_identities) or values & seen_identities:
        return "not independent"
    return ""


def _recorded_scene(row: dict[str, Any]) -> Scene:
    def feature(f: dict[str, Any]) -> Feature:
        return Feature(**{**f, "path": tuple(Instance(**i) for i in f["path"]),
                          "points": tuple((x, y) for x, y in f["points"]), "actions": tuple(f["actions"])})

    def goal(g: dict[str, Any]) -> Goal:
        incidental = tuple(Incidental(**{**i, "region": Rect(**i["region"])}) for i in g["allowed_incidental"])
        return Goal(**{**g, "roles": tuple(g["roles"]), "window": Rect(**g["window"]),
                       "interval": Interval(**g["interval"]) if g["interval"] else None,
                       "allowed_incidental": incidental})

    return Scene(**{**row, "features": tuple(map(feature, row["features"])),
                    "goals": tuple(map(goal, row["goals"])),
                    "bounds": Rect(**row["bounds"]) if row["bounds"] else None})


def development_history(selection: Selection) -> tuple[tuple[Material, ...], set[str]]:
    """Include all attempts, even when only the final accepted scene was placed."""
    state = selection.restore().state
    touched: set[str] = set()
    materials = []
    for batch in state["batches"]:
        actual = []
        for pick, task in zip(batch["plan"]["selected"], batch["tasks"], strict=True):
            seed, archive = pick["seed"], task["archive"]
            path = Path(archive["path"])
            row = json.loads(read_proof(path, state["evidence"][str(path)]))
            if (archive["digest"] != state["evidence"][str(path)] or seed["task_id"] != task["task_id"]
                    or task["task_id"] != row["task_id"]):
                raise ValueError("unbound development task")
            touched.update((seed["purpose"], task["task_id"], archive["digest"], *row["artifacts"].values()))
            final = task["steps"][-1]
            name = f'admission-v{final["revision"]}-t{final["attempt_id"]}.json'
            ref = path.parent.parent / name
            proof = json.loads(read_proof(ref, row["artifacts"][str(ref)]))
            admitted = final["status"] == "ADMITTED"
            if (proof["plan"] != batch["plan"] or proof["slot"]["pick"] != pick
                    or proof["steps"] != row["steps"] or admitted != ("ready" in proof)
                    or task["family"] != (seed["purpose"] if admitted else "")):
                raise ValueError("unbound development history")
            for raw, step in zip(proof["steps"], task["steps"], strict=True):
                if (raw["signature"] != step["signature"] or raw["result"]["status"] != step["status"]
                        or raw["charges"] != step["charges"]):
                    raise ValueError("unbound development attempt")
                touched.update((raw["signature"], raw["input_digest"]))
                touched.update(c["input_digest"] for c in raw["charges"])
            if not admitted:
                continue
            placed = proof["ready"]["sample"]["placement"]
            if (placed["split"] != "development" or placed["family_id"] != task["family"]
                    or placed["key"]["digest"] != final["signature"]):
                raise ValueError("unbound development material")
            actual.append(dict(placed, task_id=task["task_id"]))
            sample = placed["sample"]
            scene = _recorded_scene(sample["scene"])
            key = scene_signature(scene, GridPolicy(**placed["key"]["grid"]), placed["key"]["version"])
            if canonical_digest(key) != canonical_digest(placed["key"]):
                raise ValueError("changed development geometry")
            digest = canonical_digest(scene)
            provenance = (Provenance(**sample["source"]) if "source" in sample
                          else Provenance(task["task_id"], task["family"], digest, "development", "offline"))
            touched.update((digest, provenance.source, provenance.family_id, provenance.material_digest))
            materials.append(Material(provenance, scene, sample.get("input_digest", digest), 0))
        if actual != batch["samples"]:
            raise ValueError("changed development samples")
    return tuple(materials), touched


def _registry(experiment: Experiment, cases: tuple[Independent, ...], baseline: Baseline) -> tuple[Registry, set[str]]:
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
    previous, touched = development_history(experiment.plan.selection)
    discovery = previous + tuple(Material(source, s, canonical_digest(s), 0) for s in scenes)
    sources = tuple(m.source for m in discovery) + tuple(c.material.source for c in cases)
    registry = Registry(GridPolicy(rule_bundle=d.bundle, x_period=1, y_period=1), "v1", 1, sources)
    for pair in experiment.admission.signatures:
        touched.update(pair)
    starts = (*experiment.admission.history, *experiment.admission.starts)
    reports = [start.report for start in starts] + [end.report for end in experiment.evidence.ends]
    for report in reports:
        touched.add(report.gds.sha256)
        if report.report_sha256 is not None:
            touched.add(report.report_sha256)
    for sample in discovery:
        placement = place_family(sample, "development", "new", registry)
        touched.update((sample.input_digest, placement.key.digest))
        if not placement.allowed and placement.reason != "duplicate":
            raise ValueError("invalid discovery family")
    return registry, touched


def _observed(case: Independent, plan: PairPlan, baseline: Baseline) -> bool:
    scene = case.material.scene
    try:
        _, measured = start_measurements(scene, plan.design)
    except (ValueError, LookupError):
        return False
    parent = canonical_digest(scene)
    target = case.target
    shapes = {f.role: f for f in scene.features}
    if not {"via", "right"} <= shapes.keys() or len(scene.goals) != 1:
        return False
    via, metal = shapes["via"], shapes["right"]
    goal = scene.goals[0]
    margin = case.facts.values.get("margin")
    delta = plan.design.delta
    area = scene.bounds
    bounds = box(metal)
    translated = Rect(bounds.x0 + delta, bounds.y0, bounds.x1 + delta, bounds.y1)
    grid = Grid(dbu_pm=scene.dbu_pm, step=scene.edit_step, origin_x=0, origin_y=0, rounding="exact")
    try:
        grid.validate()
        grid.check_rect(metal.role, translated)
    except ValueError:
        return False
    return (not metal.protected and "translate_x" in metal.actions
            and scene.edit_step > 0 and delta % scene.edit_step == 0
            and scene.max_delta is not None and scene.max_delta >= delta
            and scene.max_actions is not None and scene.max_actions >= 1
            and area is not None and area.x0 <= translated.x0 < translated.x1 <= area.x1
            and area.y0 <= translated.y0 < translated.y1 <= area.y1
            and not any(f.path or f is not metal and f.source == metal.source for f in scene.features)
            and goal.relation == "spacing" and (goal.layer, goal.datatype) == (1, 0)
            and case.material.input_digest == parent == target.parent_digest
            and target.report_digest == canonical_digest(("accepted", parent))
            and goal.interval is not None and target.interval == (goal.interval.lo, goal.interval.hi)
            and target.rule_id == goal.rule == "SPACE" and via.net == metal.net
            and case.facts.target_net == metal.net and goal.roles == ("left", "right")
            and (via.layer, via.datatype) == (2, 0) and goal.axis == "y"
            and goal.expect == "violation" and goal.min_count <= 1 <= goal.max_count
            and case.facts.protected is False and case.facts.placements_modifiable is True
            and case.facts.source_permitted is True and type(case.retain) is bool
            and case.facts.dbu == scene.dbu_pm == baseline.scene.dbu_pm
            and case.facts.rule_bundle == scene.rule_bundle == plan.design.bundle
            and type(margin) is int and margin == measured)


def freeze_cases(cases: tuple[Independent, ...]) -> tuple[Independent, ...]:
    """Copy the two mutable fact mappings before registering or replaying a trial."""
    frozen = []
    for case in cases:
        facts = replace(case.facts, values=MappingProxyType(dict(case.facts.values)),
                        registered_dbu=MappingProxyType(dict(case.facts.registered_dbu)))
        frozen.append(replace(case, facts=facts))
    return tuple(frozen)


def check_scope(old_binding: Binding, new_binding: Binding, independent: tuple[Independent, ...],
                experiment: Experiment, baseline: Baseline) -> RevisionCheck:
    plan = experiment.plan
    claim = plan.selection.claim
    if (not claim or old_binding.commit_id != plan.selection.commit
            or old_binding.snapshot_sha256 != plan.selection.snapshot
            or not new_binding.commit_id or old_binding.commit_id == new_binding.commit_id
            or old_binding.retrieval_strategy != new_binding.retrieval_strategy):
        raise ValueError("wrong read bindings")
    previous = next((r for r in old_binding.entries if r.experience_id == claim.experience), None)
    revision = next((r for r in new_binding.entries if r.experience_id == claim.experience), None)
    d = plan.design
    original = Match(d.bundle, "spacing", "via", (
        Observation("margin", "gte", d.scope.lo, "dbu"), Observation("margin", "lte", d.scope.hi, "dbu")))
    narrowed = replace(original, required_observations=(
        Observation("margin", "gte", d.margins[0], "dbu"), original.required_observations[1]))
    same_advice = (previous is not None and revision is not None and previous.match == original
                   and revision.match == narrowed and revision.guidance == previous.guidance
                   and revision.status == "recommended"
                   and revision.previous_revision == claim.revision
                   and revision.evidence_refs == tuple(sorted(set(experiment.refs))))
    rows = []
    independent = freeze_cases(independent)
    registry, touched = _registry(experiment, independent, baseline)
    seen: set[str] = set()
    for case in independent:
        placement = place_family(case.material, "acceptance", "new", registry)
        origin = case.material.source
        identity = {origin.source, origin.family_id, origin.material_digest,
                    placement.key.digest, case.material.input_digest}
        isolated = (placement.independent and bool(case.name) and case.name not in seen
                    and touched.isdisjoint(identity))
        seen.add(case.name)
        outcome = retrieval_scope(
            old_binding, new_binding, case.target, case.facts,
            experience_id=claim.experience, old_revision=claim.revision,
            new_revision=claim.revision + 1, claim=claim.proposition,
            retain=case.retain, budget=1,
            expected_reasons=("condition not met: margin",))
        old, new = outcome.old, outcome.new
        correct = same_advice and outcome.correct
        reason = "" if correct and _observed(case, plan, baseline) else "scope not reproduced"
        seal = SealedSource(case.material.input_digest, "acceptance", "acceptance", True, reserved=True)
        rows.append(Row(case, old, new, reason if isolated else "not independent", seal))
    passed = {row.case.retain for row in rows} == {True, False} and not any(row.reason for row in rows)
    return RevisionCheck(tuple(rows), passed)
