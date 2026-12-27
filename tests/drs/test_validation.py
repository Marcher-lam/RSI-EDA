from dataclasses import replace
from pathlib import Path

from rsi_eda.drs.derive import Baseline
from rsi_eda.drs.settlement import next_binding, settle_experiment
from rsi_eda.drs.validation import Independent, check_scope
from rsi_eda.memory.match import LocalFacts, Target
from rsi_eda.memory.request import canonical_digest
from rsi_eda.wide.catalog import Provenance
from rsi_eda.wide.partition import Material
from .test_derive import scene
from .test_settlement import world


BASE = Baseline("via-family", scene())


def independent(name: str, dx: int, margin: int, retain: bool) -> Independent:
    base = scene()
    shapes = []
    for feature in base.features:
        offset = {"blocker": dx, "via": margin - 4}.get(feature.role, 0)
        shapes.append(replace(feature, points=tuple((x + offset, y) for x, y in feature.points)))
    actual = replace(base, features=tuple(shapes))
    parent = canonical_digest(actual)
    source = Provenance(name, name, parent, "acceptance", "controlled")
    material = Material(source, actual, parent, 1)
    target = Target(parent, canonical_digest(("accepted", parent)), 1, "target", (0, 10), "SPACE")
    facts = LocalFacts(1, parent, target.report_digest, "controlled", "SPACE", 1000,
                       {"controlled": 1000}, frozenset(), True, "spacing", "via", "b", (),
                       False, False, True, {"margin": margin})
    return Independent(name, material, target, facts, retain)


def cases() -> tuple[Independent, ...]:
    return independent("hold", 5, 7, True), independent("excluded", -6, 3, False)


def test_drs_revision_scope(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    receipt = settle_experiment(old, exp, store, policy, rev)
    new = next_binding(receipt, store, policy, exp)
    assert new
    hold, excluded = cases()
    result = check_scope(old, new, (hold, excluded), exp, BASE)
    assert result.passed and len(result.rows) == 2
    assert [r.old.suggestions[0].revision for r in result.rows] == [1, 1]
    assert result.rows[0].new.suggestions[0].revision == 2
    assert not result.rows[1].new.suggestions
    assert result.rows[1].new.rejections[0].reasons == ("condition not met: margin",)
    missing = replace(excluded, facts=replace(excluded.facts, values={}))
    assert not check_scope(old, new, (hold, missing), exp, BASE).passed


def test_drs_validation_isolation(tmp_path: Path) -> None:
    from rsi_eda.memory.eligibility import LearningPermit, admit_learning
    from rsi_eda.memory.history import read_pointer

    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    pointer = read_pointer(store)
    hold, excluded = cases()
    renamed = independent("renamed", 0, 6, True)
    same = replace(hold.material.source, family_id="via-family")
    translated = replace(hold, material=replace(hold.material, source=same))
    for invalid in (renamed, translated):
        check = check_scope(old, new, (invalid, excluded), exp, BASE)
        assert not check.passed and check.rows[0].reason == "not independent"
    check = check_scope(old, new, cases(), exp, BASE)
    for row in check.rows:
        permit = LearningPermit(row.source.seal_id, ("learn",), True)
        assert not admit_learning(row.source, "learn", (permit,)).admitted
    assert read_pointer(store) == pointer


def test_discovery_baseline_and_foreign_net(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    hold, excluded = cases()
    renamed = independent("renamed-base", 0, 4, False)
    wrong = replace(excluded, facts=replace(excluded.facts, target_net="other"))
    for invalid in (renamed, wrong):
        assert not check_scope(old, new, (hold, invalid), exp, BASE).passed


def test_observations_require_actual_support_and_edit_permission(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    hold, excluded = cases()
    original = hold.material.scene
    right = next(f for f in original.features if f.role == "right")
    via = next(f for f in original.features if f.role == "via")
    for changed in (
        replace(right, points=((14, 0), (19, 0), (19, 10), (14, 10))),
        replace(right, protected=True, actions=()),
        replace(right, actions=()),
        replace(via, layer=3),
        replace(via, points=((21, 9), (23, 9), (23, 11), (21, 11))),
    ):
        actual = replace(original, features=tuple(
            changed if f.role == changed.role else f for f in original.features))
        parent = canonical_digest(actual)
        source = replace(hold.material.source, material_digest=parent)
        report = canonical_digest(("accepted", parent))
        invalid = replace(hold, material=replace(hold.material, source=source, scene=actual, input_digest=parent),
                          facts=replace(hold.facts, parent_digest=parent, report_digest=report),
                          target=replace(hold.target, parent_digest=parent, report_digest=report))
        result = check_scope(old, new, (invalid, excluded), exp, BASE)
        assert not result.passed and result.rows[0].reason == "scope not reproduced"


def test_validation_freezes_values_and_units_at_registration(tmp_path: Path) -> None:
    from rsi_eda.drs.validation import freeze_cases

    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    hold, excluded = cases()
    values: dict[str, int | bool] = {}
    units = {"controlled": 1000}
    incomplete = replace(excluded, facts=replace(excluded.facts, values=values, registered_dbu=units))
    frozen = freeze_cases((hold, incomplete))
    values["margin"] = 3
    units.clear()
    result = check_scope(old, new, frozen, exp, BASE)
    assert not result.passed and result.rows[1].case.facts.values == {}
    assert result.rows[1].case.facts.registered_dbu == {"controlled": 1000}


def test_discovery_excludes_prefix_families_and_previous_attempts(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    hold, excluded = cases()
    prefix = exp.plan.selection.restore()
    task = prefix.state["batches"][0]["tasks"][1]
    assert len(task["steps"]) == 2
    first = task["steps"][0]["charges"][0]["input_digest"]
    for seen in (
        replace(hold.material.source, family_id="mechanism"),
        replace(hold.material.source, family_id="transfer"),
        replace(hold.material.source, material_digest=first),
    ):
        duplicate = replace(hold, material=replace(hold.material, source=seen))
        result = check_scope(old, new, (duplicate, excluded), exp, BASE)
        assert not result.passed and result.rows[0].reason == "not independent"


def test_scope_cannot_substitute_advice_for_the_same_revision(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    different = replace(rev, guidance=replace(rev.guidance, claim="unrelated"))
    altered = replace(new, entries=(different,))
    assert not check_scope(old, altered, cases(), exp, BASE).passed


def test_validation_retired_new_revision_does_not_count_as_exclusion(
        tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    claim = exp.plan.selection.claim
    assert claim is not None
    retired = replace(new, entries=tuple(
        replace(entry, status="retired")
        if entry.experience_id == claim.experience else entry
        for entry in new.entries))
    result = check_scope(old, retired, cases(), exp, BASE)
    assert not result.passed
    assert result.rows[1].reason == "scope not reproduced"


def test_validation_cannot_self_register_new_units(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    for hold in (cases()[0], independent("renamed", 0, 6, True)):
        actual = replace(hold.material.scene, dbu_pm=2000)
        parent = canonical_digest(actual)
        report = canonical_digest(("accepted", parent))
        source = replace(hold.material.source, material_digest=parent)
        changed = replace(hold, material=replace(hold.material, source=source, scene=actual, input_digest=parent),
                          facts=replace(hold.facts, dbu=2000, registered_dbu={"controlled": 2000},
                                        parent_digest=parent, report_digest=report),
                          target=replace(hold.target, parent_digest=parent, report_digest=report))
        result = check_scope(old, new, (changed, cases()[1]), exp, BASE)
        assert not result.passed and result.rows[0].reason


def test_validation_excludes_all_pair_sources(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    hold, excluded = cases()
    for digest in (exp.admission.starts[0].report.gds.sha256, exp.evidence.ends[1].report.gds.sha256,
                   exp.admission.scenes.arms[0].signature, canonical_digest(BASE.scene),
                   canonical_digest(exp.admission.scenes.arms[1].scene)):
        source = replace(hold.material.source, material_digest=digest)
        changed = replace(hold, material=replace(hold.material, source=source))
        result = check_scope(old, new, (changed, excluded), exp, BASE)
        assert not result.passed and result.rows[0].reason == "not independent"


def test_exclusion_measures_only_the_actual_scene(tmp_path: Path) -> None:
    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    hold, excluded = cases()
    scene = excluded.material.scene
    short = replace(scene, features=tuple(
        replace(f, points=((14, 0), (21, 0), (21, 10), (14, 10))) if f.role == "right" else f
        for f in scene.features))
    parent = canonical_digest(short)
    report = canonical_digest(("accepted", parent))
    source = replace(excluded.material.source, material_digest=parent)
    case = replace(excluded, material=replace(excluded.material, source=source, scene=short, input_digest=parent),
                   facts=replace(excluded.facts, parent_digest=parent, report_digest=report),
                   target=replace(excluded.target, parent_digest=parent, report_digest=report))
    assert check_scope(old, new, (hold, case), exp, BASE).passed


def test_rejected_development_attempts_still_count_as_contacts(tmp_path: Path) -> None:
    from rsi_eda.drs.selection import Branch, Budget, select_claim
    from rsi_eda.drs.validation import development_history
    from rsi_eda.wide.allocation import Funds
    from rsi_eda.wide.coverage import summarize_batch
    from rsi_eda.wide.feedback import Policy, route_feedback
    from rsi_eda.wide.prefix import seal_prefix
    from rsi_eda.wide.settlement import BatchLedger, settle_batch
    from rsi_eda.wide.stopping import Progress, StopPolicy, next_batch
    from wide.test_coverage import archived, stage
    from wide.test_settlement import world as batch_world
    from wide.test_stopping import REQUIRED

    plan, _, pub = batch_world(tmp_path, [])
    snap = pub.request.snapshot_ref
    assert snap
    attempts = tuple(stage(p.seed.task_id, 0, "REJECTED", reason="wrong_site") for p in plan.selected)
    tasks = tuple(archived(tmp_path / "denied", plan, i, (step,), status="NOT_ADMITTED",
                           snapshot_id=snap.snapshot_id) for i, step in enumerate(attempts))
    settlement = settle_batch(plan, tasks, pub, BatchLedger())
    report = summarize_batch(plan, tasks)
    feedback = route_feedback(report, (), Policy(2, 2))
    start = plan.remaining
    balance = Funds(start.generation - len(tasks), start.baseline, start.initial - len(tasks),
                    start.candidate, start.settlement - sum(settlement.calls), start.api)
    decision = next_batch(settlement, report, feedback, StopPolicy(1, 3, 2, REQUIRED), balance, Progress())
    prefix = seal_prefix(tmp_path / "controlled-prefix.json", (decision,), pub.store, pub.policy.registry)
    selection = select_claim(prefix, Branch(prefix.digest, (), ()), Budget(4))
    materials, touched = development_history(selection)
    assert not materials
    assert {s.input_digest for s in attempts} <= touched
    assert {p.seed.purpose for p in plan.selected} <= touched


def test_validation_obeys_full_edit_window_and_grid(tmp_path: Path) -> None:
    from rsi_eda.core.geometry import Rect

    old, exp, store, policy, rev = world(tmp_path)
    new = next_binding(settle_experiment(old, exp, store, policy, rev), store, policy, exp)
    assert new
    hold, excluded = cases()
    original = hold.material.scene
    # The translated right rectangle is (17, 0)-(37, 10). Touching a bound is legal.
    for scene, allowed in (
        (replace(original, bounds=Rect(0, 1, 64, 10)), False),
        (replace(original, bounds=Rect(18, 0, 64, 10)), False),
        (replace(original, bounds=Rect(0, 0, 64, 9)), False),
        (replace(original, edit_step=3), False),
        (replace(original, bounds=Rect(17, 0, 37, 10)), True),
    ):
        parent = canonical_digest(scene)
        report = canonical_digest(("accepted", parent))
        source = replace(hold.material.source, material_digest=parent)
        case = replace(hold, material=replace(hold.material, source=source, scene=scene, input_digest=parent),
                       facts=replace(hold.facts, parent_digest=parent, report_digest=report),
                       target=replace(hold.target, parent_digest=parent, report_digest=report))
        result = check_scope(old, new, (case, excluded), exp, BASE)
        assert result.passed is allowed
        assert bool(result.rows[0].reason) is not allowed
