"""E13 controlled fixture for tests/evaluation/test_e2.py. No external runners."""
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from rsi_eda.block.scoring import ScoreProcess
from rsi_eda.evaluation.branches import BranchViews, fork_e2
from rsi_eda.evaluation.budgets import Policy, Resources, allocate_budget
from rsi_eda.evaluation.e2 import Drivers, Observation, read_e2, run_e2
from rsi_eda.evaluation.isolation import RunScope
from rsi_eda.evaluation.manifest import FrozenPlan
from rsi_eda.evaluation.native_rsi_eda import ReportExport, RsiEdaDriver, VerifiedStart
from rsi_eda.evaluation.pair_plan import plan_pairs
from rsi_eda.evaluation.rows import Evidence
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.repair.run import RepairResult

from .test_branches import INCREMENT, scenario
from .test_isolation import frozen
from .test_manifest import digest
from .test_native_rsi_eda import Recorded, Unchanged, setup_rsi_eda
from .test_pair_plan import D, ORDER, SPLIT, W
from .test_rows import PARSER, evidence

if TYPE_CHECKING:
    from test_run import _stop
else:
    from tests.repair.test_run import _stop


def setup_groups(tmp_path: Path) -> tuple[
    tuple[FrozenPlan, FrozenPlan], BranchViews,
    Callable[[RunScope], RsiEdaDriver], Callable[[RunScope], Evidence],
]:
    """One block and two repeats per group. Synthetic D-W scores are +3 and -1."""
    learning = tmp_path / "learning"
    learning.mkdir(parents=True)
    prefix, policy = scenario(learning)
    views = fork_e2(prefix.ref, prefix.digest, INCREMENT, policy)
    views.verify()
    wide, drs = views.wide, views.drs
    assert wide.memory.kind == drs.memory.kind == "text"
    assert wide.memory.revisions == (("exp-000001", 1),)
    assert drs.memory.revisions == (("exp-000001", 2),)
    bills = wide.bill, drs.bill

    # Only borrow the E07 local configuration and physical assets. Neither
    # source session nor its test Memory is used to execute a registered arm.
    source, base, _, _ = setup_rsi_eda(tmp_path / "inputs", text=True)
    positions = (("S.1", "B@117", 1),)
    raw = b"S.1@B@117"
    official = json.dumps({"rules": {"S.1": {
        "violation_count": 1, "violations": [{"position": "B@117"}]
    }}}, sort_keys=True).encode()
    entries = dict(base.assets.entries)
    original = base.assets.root / "original.json"
    original.write_bytes(official)
    parser = entries["process_klayout_reports"].path
    parser.write_bytes(PARSER)
    assert original.is_absolute() and parser == original.with_name("process_klayout_reports")
    pin, parser_pin = digest(official), digest(PARSER)
    entries["drc_report"] = replace(entries["drc_report"], path=original, sha256=pin)
    entries["process_klayout_reports"] = replace(entries["process_klayout_reports"], sha256=parser_pin)
    assets = replace(base.assets, entries=entries)
    data = replace(source.data, report=pin, calibration_id="cal-" + pin)
    calibration = replace(base.calibration, calibration_id=data.calibration_id,
                          positions=positions, rule_counts={"S.1": 1},
                          dependencies={**base.calibration.dependencies, "drc_report": pin,
                                        "process_klayout_reports": parser_pin})
    profile = replace(source.frozen.profile, inputs=(data,), memory=(wide.memory, drs.memory),
                      physical=replace(source.frozen.profile.physical, parser=parser_pin))

    def register(mode: str) -> FrozenPlan:
        limit = Resources(api=24, seconds=90, drc=24, attempts=20, preview=20, measure=20, sanity=20)
        ledger = allocate_budget(mode, bills, ("case",), Policy(limit, repeats=2))
        plan = plan_pairs("E2", SPLIT, (W, D), ledger, 2, ORDER)
        return frozen(tmp_path / mode, profile, plan)

    plans = register("equal_repair"), register("equal_total")
    scores = {"equal_repair": (2.0, 5.0), "equal_total": (7.0, 6.0)}

    def driver(scope: RunScope) -> RsiEdaDriver:
        side = (wide, drs)[scope.index]
        guide = replace(base.guidance, request=side.request, store=ObjectStore(side.store))
        backend = Unchanged()
        points = scores[scope.frozen.plan.allocation.mode][scope.index]

        def check(gds: str) -> VerifiedStart:
            assert gds == data.gds
            report = backend.opening().report
            assert report.report_sha256 == digest(raw)
            return VerifiedStart("VERIFIED", report.verification_id, digest(raw), positions,
                                 official_digest=pin)

        def export(result: RepairResult) -> ReportExport:
            assert result.outcome == "UNREPAIRED" and not result.trace.accepted
            assert result.parent_digest == data.gds and result.report_sha256 == digest(raw)
            return ReportExport(result.trace.report.verification_id, data.gds, raw, pin, official)

        def scorer(command: tuple[str, ...]) -> ScoreProcess:
            def path(flag: str) -> Path:
                return Path(command[command.index(flag) + 1])

            assert path("--original-drc") == original
            assert path("--original-drc").read_bytes() == path("--new-drc").read_bytes() == official
            path("--output").write_text(json.dumps(dict(
                score=points, original_violations=1, final_violations=1,
                removed_violations=0, new_violations=0, valid_repair=False)))
            return ScoreProcess(0, "controlled E2 score")

        return replace(base, calibration=calibration, assets=assets, guidance=guide,
                       check=check, official_report=export, score_runner=scorer,
                       actor=lambda _: Recorded(_stop("done")), backend=lambda _: backend,
                       service=ORDER.service)

    def proof(scope: RunScope) -> Evidence:
        assert scope.data.report == pin and scope.frozen.profile.physical.parser == parser_pin
        return evidence(original)

    return plans, views, driver, proof


def observe(scope: RunScope) -> Observation:
    return Observation(scope.arm, scope.frozen.profile,
                       scope.frozen.plan.allocation.shares[scope.index].source)


def test_eval_e2_real(tmp_path: Path) -> None:
    """Controlled interface check only. Real intake and independent rescore remain separate."""
    plans, views, driver, proof = setup_groups(tmp_path)
    report = run_e2(plans, views, Drivers(observe, driver, proof))
    assert report.controlled and not report.formal
    assert [g.mode for g in report.groups] == ["equal_repair", "equal_total"]
    assert report.prefix == views.wide.bill.prefix == views.drs.bill.prefix
    assert views.drs.stalled and views.drs.bill.spent and views.drs.bill.spent.api == 1
    sessions = set()
    for group, difference in zip(report.groups, (3, -1), strict=True):
        assert not group.error, group.error
        assert group.paired and group.paired.effective == 2, [r.stop_reason for r in group.rows]
        assert group.paired.mean_difference == difference and len(group.rows) == 4
        assert all(p.difference == difference for p in group.paired.pairs)
        assert group.archive.is_file() and group.pin.is_file()
        for row in group.rows:
            scope = row.attempt.scope
            assert scope.frozen == group.plan and scope.session not in sessions
            sessions.add(scope.session)
            side = (views.wide, views.drs)[scope.index]
            assert row.validity == "valid" and row.score_ref
            assert scope.memory == side.memory and row.attempt.run and row.attempt.run.memory
            assert row.attempt.run.memory[:2] == (side.memory.source_digest, side.memory.visible_digest)
            assert row.cost and row.cost.api == row.cost.drc_completed == 1
        assert group.paid == Resources(api=4, seconds=sum(r.cost.seconds for r in group.rows if r.cost),
                                       drc=4, drc_started=4, drc_completed=4)
        for i, account in enumerate(group.accounts):
            assert account.repair_spent == group.paired.arms[i].known_cost
            assert account.repair_unused == account.repair_reserved - account.repair_spent
            assert account.learning == (views.wide, views.drs)[i].bill
            assert account.stalled == (views.wide, views.drs)[i].stalled
        group.verify(views)
    report.verify(views)


def test_eval_e2_skill_drift(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)
    calls: list[str] = []

    def drift(scope: RunScope) -> Observation:
        current = observe(scope)
        if not scope.index:
            return current
        if scope.frozen == plans[0]:
            arm = (replace(current.arm, skills=True) if scope.pair.repeat == 1 else
                   replace(current.arm, retrieval="all"))
            return replace(current, arm=arm)
        if scope.pair.repeat == 1:
            return replace(current, learning=replace(current.learning, prefix="0" * 64))
        return current

    def changed(scope: RunScope) -> RsiEdaDriver:
        profile = driver(scope)
        guide = profile.guidance
        if scope.index and scope.frozen == plans[1] and scope.pair.repeat == 2:
            guide = replace(guide, store=ObjectStore(views.wide.store), request=views.wide.request)

        def actor(s: RunScope) -> Recorded:
            calls.append(s.session)
            return Recorded(_stop("done"))

        return replace(profile, guidance=guide, actor=actor)

    report = run_e2(plans, views, Drivers(drift, changed, proof))
    assert len(calls) == 4
    for group in report.groups:
        assert group.paired and group.paired.effective == 0 and not group.error
        assert group.paired.arms[1].invalid == 2 and group.paired.arms[0].invalid == 0
        for row in group.rows:
            if row.arm == "paired_drs":
                assert row.validity == "invalid" and row.stop_reason
                assert row.cost == Resources() and row.score is None
                assert row.attempt.scope.session not in calls and not row.attempt.scope.output.exists()
            else:
                assert row.validity == "valid" and row.attempt.scope.session in calls
    report.verify(views)


def test_independent_groups_capture_incomplete_material_and_charges(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)
    calls: dict[str, int] = {}

    def actual(scope: RunScope) -> Observation:
        current = observe(scope)
        calls[scope.session] = calls.get(scope.session, 0) + 1
        if scope.frozen == plans[0] and calls[scope.session] == 2 and scope.index == 0:
            return replace(current, arm=replace(current.arm, backend="drift"))
        return current

    def partial(scope: RunScope) -> Evidence:
        if scope.frozen == plans[0] and scope.index:
            raise RuntimeError("missing parser binding")
        return proof(scope)

    report = run_e2(plans, views, Drivers(actual, driver, partial))
    broken, healthy = report.groups
    assert broken.paired and not broken.paired.effective and len(broken.rows) == 4
    assert broken.paid.drc_completed == broken.paid.api == 4
    assert all(r.validity == "invalid" and r.cost and r.cost.drc == 1 for r in broken.rows)
    assert healthy.paired and healthy.paired.mean_difference == -1
    assert healthy.paid.drc == 4 and broken.pin != healthy.pin
    report.verify(views)
    with pytest.raises(ValueError):
        replace(broken, rows=broken.rows[:-1]).verify(views)
    broken.archive.write_bytes(b"changed")
    with pytest.raises(ValueError):
        report.verify(views)
    healthy.verify(views)


def test_registry_mismatch_never_writes_bad_group_or_blocks_other(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)
    plan = plans[0]
    root = plan.registry.archive / plan.ref.key
    (root / "manifest.json").write_bytes(b"changed")
    before = tuple(root.rglob("*"))
    report = run_e2(plans, views, Drivers(observe, driver, proof))
    bad, good = report.groups
    assert bad.error and not bad.rows and not bad.paired
    assert not bad.archive.exists() and not bad.pin.exists() and tuple(root.rglob("*")) == before
    assert good.paired and good.paired.effective == 2
    good.verify(views)
    with pytest.raises(ValueError):
        report.verify(views)


def test_both_modes_required_before_launch(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)
    drivers = Drivers(observe, driver, proof)
    for bad in ((plans[1], plans[0]), (plans[0], plans[0])):
        with pytest.raises(ValueError, match="mode"):
            run_e2(bad, views, drivers)
    for f in plans:
        assert not (f.registry.archive / f.ref.key / "sessions").exists()


def test_restore_e2_from_attempts_without_running_drivers(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)

    def missing(scope: RunScope) -> Evidence:
        if scope.index and scope.pair.repeat == 2:
            raise ValueError("parser was offline")
        return proof(scope)

    result = run_e2(plans, views, Drivers(observe, driver, missing))
    assert all(g.paired and g.paired.effective == 1 for g in result.groups)
    expected = [g.payload() for g in result.groups]
    reopened = read_e2(plans, views, proof)
    assert [g.payload() for g in reopened.groups] == expected
    ref = next(r.score_ref for r in result.groups[0].rows if r.score_ref)
    ref.path.write_text("{}")
    with pytest.raises(ValueError):
        read_e2(plans, views, proof)
    result.groups[1].verify(views)


def test_reject_missing_observations_or_unreported_sessions(tmp_path: Path) -> None:
    from hashlib import sha256

    plans, views, driver, proof = setup_groups(tmp_path)
    report = run_e2(plans, views, Drivers(observe, driver, proof))
    group = report.groups[0]
    altered = replace(group, observations=group.observations[1:])
    altered.archive.write_bytes(altered.payload())
    altered.pin.write_bytes(sha256(altered.payload()).hexdigest().encode())
    with pytest.raises(ValueError, match="observation"):
        altered.verify(views)
    good = report.groups[1]
    (good.rows[0].attempt.pin.parent / "omitted").write_bytes(b"unknown")
    with pytest.raises(ValueError, match="inventory"):
        good.verify(views)


def test_release_drift_stops_further_repair_and_preserves_spend(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)
    calls: list[str] = []

    def observe_and_change(scope: RunScope) -> Observation:
        calls.append(scope.session)
        if len(calls) == 2:
            views.release.write_bytes(b"corrupt")
        return observe(scope)

    bad, other = run_e2(plans, views, Drivers(observe_and_change, driver, proof)).groups
    assert bad.error and bad.paid.api == 1 and not bad.pin.exists()
    assert other.error and not other.rows and not other.pin.exists()


@pytest.mark.parametrize("joint", ("prefix", "wide", ""))
def test_late_evidence_checks_before_seal_and_at_return(tmp_path: Path, joint: str) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)
    sessions: list[RunScope] = []

    def late(scope: RunScope) -> Evidence:
        sessions.append(scope)
        if len(sessions) == 4 and joint:
            prefix = Path(json.loads(views.wide.registration.read_bytes())["path"])
            store = Path(json.loads(prefix.read_bytes())["memory"]) if joint == "prefix" else views.wide.store
            terminal = next((store / "audit/wide").glob("*.terminal"))
            terminal.with_suffix(".pending").write_bytes(b"unresolved")
        if len(sessions) == 8 and not joint:
            (sessions[0].output / "agent_meta.json").write_bytes(b"{}")
        return proof(scope)

    first, second = run_e2(plans, views, Drivers(observe, driver, late)).groups
    assert first.error and first.paired is None and first.paid.api == 4
    assert len(first.rows) == 4
    if joint:
        assert not first.pin.exists() and not first.archive.exists()
        assert second.error and not second.rows and not second.pin.exists()
        assert len(sessions) == 4
    else:
        assert first.pin.is_file() and first.archive.is_file()
        assert not second.error and second.paired and second.paired.effective == 2
        second.verify(views)


def test_reopen_checks_first_group_after_last_proof(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)
    result = run_e2(plans, views, Drivers(observe, driver, proof))
    victim = result.groups[0].rows[0].attempt.scope.output / "agent_meta.json"

    def tamper(scope: RunScope) -> Evidence:
        if scope.frozen == plans[1]:
            victim.write_bytes(b"changed")
        return proof(scope)

    with pytest.raises(ValueError):
        read_e2(plans, views, tamper)


def test_unsupported_primary_never_starts_either_group(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)

    def bad(plan: FrozenPlan) -> FrozenPlan:
        return frozen(tmp_path / "different" / plan.ref.key,
                      replace(plan.profile, primary="other"), plan.plan)

    altered = bad(plans[0]), bad(plans[1])
    with pytest.raises(ValueError, match="primary"):
        run_e2(altered, views, Drivers(observe, driver, proof))
    assert all(not (f.registry.archive / f.ref.key / "sessions").exists() for f in altered)


@pytest.mark.parametrize("fault", ("build", "primary"))
def test_recovered_manifest_cannot_join_an_active_comparison(tmp_path: Path, fault: str) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)
    first, second = plans
    if fault == "primary":
        changed = frozen(tmp_path / "new-profile", replace(second.profile, primary="other"), second.plan)
    else:
        arms = replace(W, build="2" * 64), replace(D, build="2" * 64)
        changed = frozen(tmp_path / "new-build", second.profile, replace(second.plan, arms=arms))
    root = changed.registry.archive / changed.ref.key
    manifest = root / "manifest.json"
    original = manifest.read_bytes()
    manifest.write_bytes(b"temporarily invalid")

    def restore(scope: RunScope) -> Evidence:
        if scope.frozen == first:
            manifest.write_bytes(original)
        return proof(scope)

    report = run_e2((first, changed), views, Drivers(observe, driver, restore))
    good, rejected = report.groups
    assert good.paired and good.paired.effective == 2
    good.verify(views)
    changed.audit()
    assert rejected.error and not rejected.rows and not (root / "sessions").exists()
    assert not rejected.pin.exists() and not rejected.archive.exists()


def test_read_e2_checks_both_registrations_before_parser_access(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)
    result = run_e2(plans, views, Drivers(observe, driver, proof))
    assert all(not g.error for g in result.groups)
    second = plans[1]
    manifest = second.registry.archive / second.ref.key / "manifest.json"
    original = manifest.read_bytes()
    manifest.write_bytes(b"temporarily invalid")
    touched: list[str] = []

    def restore(scope: RunScope) -> Evidence:
        touched.append(scope.session)
        manifest.write_bytes(original)
        return proof(scope)

    with pytest.raises(ValueError):
        read_e2(plans, views, restore)
    assert not touched


def test_dynamic_manifest_list_fails_before_callbacks(tmp_path: Path) -> None:
    from typing import Any

    plans, views, driver, proof = setup_groups(tmp_path)
    mutable: Any = list(plans)
    calls: list[str] = []

    def exchange(scope: RunScope) -> Evidence:
        calls.append(scope.session)
        mutable[1] = plans[0]
        return proof(scope)

    with pytest.raises(ValueError, match="mode"):
        run_e2(mutable, views, Drivers(observe, driver, exchange))
    assert not calls
    assert not any((p.registry.archive / p.ref.key / "sessions").exists() for p in plans)


def test_unregistered_target_cannot_narrow_a_block(tmp_path: Path) -> None:
    from rsi_eda.repair.initial import TaskTarget

    plans, views, driver, proof = setup_groups(tmp_path)

    def shrink(scope: RunScope) -> RsiEdaDriver:
        configured = driver(scope)
        if not scope.index:
            return configured
        guide = configured.guidance
        assignment = replace(guide.repair.assignment, targets=(TaskTarget("other", "absent"),))
        return replace(configured, guidance=replace(guide, repair=replace(guide.repair, assignment=assignment)))

    report = run_e2(plans, views, Drivers(observe, shrink, proof))
    report.verify(views)
    for group in report.groups:
        assert group.paired and group.paired.arms[1].invalid == 2
        assert group.paired.arms[1].known_cost == Resources()
        assert group.paired.arms[0].needed == 2 and not group.paired.effective
        assert all(not r.attempt.scope.output.exists() for r in group.rows if r.attempt.scope.index)


def test_matching_wrong_bills_cannot_displace_actual_stalled_spend(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)
    spent = views.drs.bill.spent
    assert views.drs.stalled and spent and spent.api == 1 and spent.drc == 4
    bills = views.wide.bill, replace(views.drs.bill, spent=Resources())

    def hide(plan: FrozenPlan) -> FrozenPlan:
        ledger = plan.plan.allocation
        wrong = allocate_budget(ledger.mode, bills, ledger.blocks, ledger.policy)
        return frozen(tmp_path / "understated" / plan.ref.key, plan.profile,
                      replace(plan.plan, allocation=wrong))

    changed = hide(plans[0]), hide(plans[1])
    with pytest.raises(ValueError, match="learning bill"):
        run_e2(changed, views, Drivers(observe, driver, proof))
    with pytest.raises(ValueError, match="learning bill"):
        read_e2(changed, views, proof)
    for plan in changed:
        root = plan.registry.archive / plan.ref.key
        assert not (root / "sessions").exists() and not (root / "results/e2").exists()
    views.verify()
    assert views.drs.bill.spent == spent


@pytest.mark.parametrize("contact", (
    "mechanism", "transfer", "via-family", "hold", "excluded", "alias",
    "wide_input", "paired_gds", "wide_rejected", "prefix_rejected", "C", "T", "independent",
))
def test_actual_learning_contacts_rejected_before_callbacks(tmp_path: Path, contact: str) -> None:
    from rsi_eda.drs.validation import _recorded_scene
    from rsi_eda.evaluation.splits import audit_splits
    from rsi_eda.synthetic.signature import GridPolicy
    from .test_splits import registry

    plans, views, driver, proof = setup_groups(tmp_path)
    prefix = Path(json.loads(views.wide.registration.read_bytes())["path"])
    index = json.loads(views.drs.index.read_bytes())
    item, = SPLIT.materials
    material = item.material
    profile = plans[0].profile
    registered = registry(item)
    if contact in ("C", "T", "independent", "wide_rejected", "prefix_rejected"):
        if contact in ("C", "T"):
            raw = index["arms"]["arms"][int(contact == "T")]["scene"]
        elif contact == "independent":
            cases = json.loads((views.drs.index.parent / "registration.json").read_bytes())[3]
            raw = cases[0]["material"]["scene"]
        else:
            source = prefix if contact == "prefix_rejected" else views.wide.index
            batch = json.loads(source.read_bytes())["batches"][0]
            archive = Path(batch["tasks"][1]["archive"]["path"])
            raw = json.loads((archive.parent.parent / "initial-0.json").read_bytes())["scene"]
        scene = _recorded_scene(raw)
        shifted = tuple(replace(f, points=tuple((x + 17, y) for x, y in f.points))
                        for f in scene.features)
        material = replace(material, scene=replace(scene, features=shifted))
        registered.grid = GridPolicy(rule_bundle=scene.rule_bundle, x_period=1, y_period=1)
    elif contact in ("wide_input", "paired_gds"):
        task = json.loads(views.wide.index.read_bytes())["batches"][0]["tasks"][1]
        archive = json.loads(Path(task["archive"]["path"]).read_bytes())
        touched = (archive["steps"][0]["input_digest"] if contact == "wide_input"
                   else index["events"][0]["gds_digest"])
        profile = replace(profile, inputs=(replace(profile.inputs[0], rendered_gds=touched),))
    elif contact == "alias":
        registered.sources += (replace(material.source, source="w-000001", material_digest="9" * 64),)
    else:
        material = replace(material, source=replace(material.source, family_id=contact))
        registered.sources = (material.source,)
    split = audit_splits((replace(item, material=material),), registered, ())
    assert split.allowed and split.unseen == ("case",)

    def register(plan: FrozenPlan) -> FrozenPlan:
        return frozen(tmp_path / "contact" / plan.ref.key, profile, replace(plan.plan, split=split))

    changed = register(plans[0]), register(plans[1])
    calls: list[str] = []

    def guarded(scope: RunScope) -> RsiEdaDriver:
        calls.append(scope.session)
        return driver(scope)

    with pytest.raises(ValueError, match="learning contact"):
        run_e2(changed, views, Drivers(observe, guarded, proof))
    with pytest.raises(ValueError, match="learning contact"):
        read_e2(changed, views, proof)
    assert not calls
    assert all(not (p.registry.archive / p.ref.key / "sessions").exists() for p in changed)


def test_paid_startup_outage_retries_only_the_same_registered_slot(tmp_path: Path) -> None:
    from rsi_eda.evaluation.e2 import StartupFailure

    plans, views, driver, proof = setup_groups(tmp_path)
    cost = Resources(api=1, seconds=2)

    def start(scope: RunScope) -> RsiEdaDriver | StartupFailure:
        if not scope.index and scope.pair.repeat == 1 and scope.technical_attempt == 1:
            return StartupFailure(scope.session, ORDER.service, cost, "service unavailable")
        return driver(scope)

    def delivered(scope: RunScope) -> Evidence:
        if not scope.output.exists():
            raise ValueError("no physical outputs on a startup outage")
        return proof(scope)

    result = run_e2(plans, views, Drivers(observe, start, delivered))
    for group, difference in zip(result.groups, (3, -1), strict=True):
        assert not group.error, group.error
        assert group.paired and group.paired.effective == 2 and group.paired.mean_difference == difference
        assert len(group.rows) == 5 and group.paid.api == 5 and group.paid.drc == 4
        first, second = (r for r in group.rows if r.arm == W.arm and r.repeat == 1)
        assert first.attempt.retry and first.attempt.status == "infrastructure"
        assert first.cost == cost and first.score is None and first.validity == "invalid"
        assert first.attempt.archive.is_file() and first.attempt.pin.is_file()
        assert first.attempt.scope.session != second.attempt.scope.session
        assert first.attempt.scope.pair == second.attempt.scope.pair
        assert second.technical_attempt == 2 and second.attempt.scope.spent == cost
        assert second.attempt.scope.budget == first.attempt.scope.limit - cost
        assert second.validity == "valid" and group.accounts[0].repair_spent.api == 3

    restored = read_e2(plans, views, delivered)
    assert [g.payload() for g in restored.groups] == [g.payload() for g in result.groups]
    first.attempt.archive.write_bytes(b"changed")
    with pytest.raises(ValueError):
        read_e2(plans, views, proof)
    with pytest.raises(ValueError):
        result.verify(views)


def test_unverified_outages_cannot_authorize_a_retry(tmp_path: Path) -> None:
    from rsi_eda.evaluation.e2 import StartupFailure

    plans, views, driver, proof = setup_groups(tmp_path)
    fee = Resources(api=1)
    faults = iter(("wrong_session", "wrong_service", "drift", "output",
                   "ordinary", "exhausted", "blank", "repeated"))
    cases: dict[str, str] = {}

    def start(scope: RunScope) -> StartupFailure:
        fault = "repeated" if scope.technical_attempt == 2 else next(faults)
        cases[scope.session] = fault
        if fault == "ordinary":
            raise RuntimeError("service unavailable")
        if fault == "output":
            (scope.root / "drafts" / "answer.txt").write_text("already attempted")
        return StartupFailure("other" if fault == "wrong_session" else scope.session,
                              "other" if fault == "wrong_service" else ORDER.service,
                              Resources(api=scope.budget.api) if fault == "exhausted" else fee,
                              "" if fault == "blank" else "service unavailable")

    def observed(scope: RunScope) -> Observation:
        result = observe(scope)
        if cases[scope.session] == "drift":
            return replace(result, arm=replace(result.arm, skills=True))
        return result

    result = run_e2(plans, views, Drivers(observed, start, proof))
    result.verify(views)
    rows = [r for g in result.groups for r in g.rows]
    assert len(rows) == 9 and all(r.validity == "invalid" and not r.score_ref for r in rows)
    assert all(g.paired and not g.paired.effective for g in result.groups)
    for row in rows:
        scope = row.attempt.scope
        fault = cases[scope.session]
        assert row.attempt.retry == (fault == "repeated" and scope.technical_attempt == 1)
        assert (row.attempt.status == "infrastructure") == (fault in ("repeated", "exhausted"))
        if fault == "wrong_session":
            assert row.cost is None
        elif fault == "exhausted":
            assert row.cost == Resources(api=scope.limit.api)
        else:
            assert row.cost == (Resources() if fault == "ordinary" else fee)
    # Reopening loads a fresh parser function. Compare the complete serialized
    # groups and each attempt, independent of Python callback identity.
    reopened = read_e2(plans, views, proof)
    assert [g.payload() for g in reopened.groups] == [g.payload() for g in result.groups]
    assert [r.attempt for g in reopened.groups for r in g.rows] == [r.attempt for r in rows]


@pytest.mark.parametrize("origin, family", (("acceptance", "mechanism"), ("development", "hold")))
def test_additional_split_material_must_respect_held_out_families(
    tmp_path: Path, origin: str, family: str,
) -> None:
    from rsi_eda.evaluation.splits import audit_splits
    from .test_splits import block, registry

    plans, views, driver, proof = setup_groups(tmp_path)
    item = block("registered", origin, width=31, key="3")
    item = replace(item, material=replace(item.material,
                   source=replace(item.material.source, family_id=family)))
    materials = (*SPLIT.materials, item)
    split = audit_splits(materials, registry(*materials), ())
    assert split.allowed

    def update(plan: FrozenPlan) -> FrozenPlan:
        return frozen(tmp_path / "new" / plan.ref.key, plan.profile, replace(plan.plan, split=split))

    changed = update(plans[0]), update(plans[1])
    with pytest.raises(ValueError, match="learning contact.*registered"):
        run_e2(changed, views, Drivers(observe, driver, proof))
    with pytest.raises(ValueError, match="learning contact.*registered"):
        read_e2(changed, views, proof)


@pytest.mark.parametrize("route, task", (("prefix", 0), ("wide", 1)))
def test_learning_contact_includes_edited_wide_geometry(tmp_path: Path, route: str, task: int) -> None:
    from rsi_eda.drs.validation import _recorded_scene
    from rsi_eda.evaluation.splits import audit_splits
    from rsi_eda.synthetic.signature import GridPolicy
    from .test_splits import registry

    plans, views, driver, proof = setup_groups(tmp_path)
    path = (Path(json.loads(views.wide.registration.read_bytes())["path"])
            if route == "prefix" else views.wide.index)
    batch = json.loads(path.read_bytes())["batches"][0]
    scene = _recorded_scene(batch["samples"][task]["sample"]["scene"])
    action = batch["decisions"][task]["action"]
    assert action["role"] == "right" and action["delta"] == 4
    source, = (f.source for f in scene.features if f.role == "right")
    # A different origin, with the known four-DBU edit on every instance.
    features = tuple(replace(f, points=tuple((x + (21 if f.source == source else 17), y)
                                              for x, y in f.points)) for f in scene.features)
    item, = SPLIT.materials
    item = replace(item, material=replace(item.material, scene=replace(scene, features=features)))
    families = registry(item)
    families.grid = GridPolicy(rule_bundle=scene.rule_bundle, x_period=1, y_period=1)
    split = audit_splits((item,), families, ())
    assert split.allowed and split.unseen == ("case",)

    def update(plan: FrozenPlan) -> FrozenPlan:
        return frozen(tmp_path / "candidate" / plan.ref.key, plan.profile, replace(plan.plan, split=split))

    changed = update(plans[0]), update(plans[1])
    with pytest.raises(ValueError, match="learning contact.*case"):
        run_e2(changed, views, Drivers(observe, driver, proof))
    with pytest.raises(ValueError, match="learning contact.*case"):
        read_e2(changed, views, proof)


@pytest.mark.parametrize("disclose", (False, True))
def test_prior_refusal_propagates_actual_learning_contact(tmp_path: Path, disclose: bool) -> None:
    from rsi_eda.evaluation.splits import audit_splits
    from rsi_eda.wide.partition import place_family
    from .test_splits import block, registry

    plans, views, driver, proof = setup_groups(tmp_path)
    case = block()
    other = block("archive", "development", width=9, key="3")
    other = replace(other, material=replace(other.material,
                    source=replace(other.material.source, family_id="mechanism")))
    families = registry(case, other)
    refused = place_family(other.material, "development", "replay", families)
    assert not refused.allowed and refused.reason == "unregistered_use"
    if disclose:
        families.contacts = (other.name,)
    split = audit_splits((case,), families, ())
    assert split.allowed and split.unseen == (() if disclose else ("case",))

    def update(plan: FrozenPlan) -> FrozenPlan:
        return frozen(tmp_path / "contacts" / plan.ref.key, plan.profile, replace(plan.plan, split=split))

    changed = update(plans[0]), update(plans[1])
    if disclose:
        report = run_e2(changed, views, Drivers(observe, driver, proof))
        report.verify(views)
        assert all(g.paired and g.paired.effective == 2 for g in report.groups)
        assert not read_e2(changed, views, proof).groups[0].plan.plan.split.unseen
    else:
        with pytest.raises(ValueError, match="learning contact.*case"):
            run_e2(changed, views, Drivers(observe, driver, proof))
        with pytest.raises(ValueError, match="learning contact.*case"):
            read_e2(changed, views, proof)


def test_formal_group_payload_flags_and_report_registration(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)
    report = run_e2(plans, views, Drivers(observe, driver, proof))
    controlled = json.loads(report.groups[0].payload())
    assert controlled["controlled"] is True and controlled["formal"] is False
    formal_group = replace(report.groups[0], formal=True)
    formal = json.loads(formal_group.payload())
    assert formal["controlled"] is False and formal["formal"] is True
    with pytest.raises(ValueError, match="wrong experiment registration"):
        replace(report, groups=(formal_group, report.groups[1]),
                controlled=False, formal=True).verify(views)
    with pytest.raises(ValueError, match="wrong experiment registration"):
        replace(report, controlled=False, formal=True).verify(views)


def test_formal_run_e2_accepts_live_decisions(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)

    def live(scope: RunScope) -> RsiEdaDriver:
        profile = driver(scope)
        guide = profile.guidance
        return replace(profile, guidance=replace(
            guide, repair=replace(guide.repair, decisions="live")))

    report = run_e2(plans, views, Drivers(observe, live, proof), formal=True)
    assert not report.controlled and report.formal
    assert [g.formal for g in report.groups] == [True, True]
    assert all(not g.error for g in report.groups), [g.error for g in report.groups]
    assert all(g.paired and g.paired.effective == 2 for g in report.groups)
    report.verify(views)
    reread = read_e2(plans, views, proof, formal=True)
    assert reread.formal and not reread.controlled
    assert [g.formal for g in reread.groups] == [True, True]
    reread.verify(views)


def test_formal_run_e2_rejects_recorded_decisions(tmp_path: Path) -> None:
    plans, views, driver, proof = setup_groups(tmp_path)
    report = run_e2(plans, views, Drivers(observe, driver, proof), formal=True)
    for group in report.groups:
        assert group.rows and all(row.validity == "invalid" for row in group.rows)
        assert all("repair guidance" in (row.stop_reason or "") for row in group.rows)


def test_formal_contacts_run_the_same_disclosure_check(tmp_path: Path) -> None:
    from dataclasses import replace as dc_replace

    from rsi_eda.evaluation.e2 import (
        _Contacts, _paired_contacts, _wide_contacts, check_formal_contacts,
    )
    from rsi_eda.synthetic.signature import GridPolicy
    from rsi_eda.wide.prefix import restore_prefix

    plans, views, _, _ = setup_groups(tmp_path)
    registration = json.loads(views.wide.registration.read_bytes())
    prefix = restore_prefix(Path(registration["path"]), views.wide.bill.prefix)
    key = next(s["key"] for b in prefix.state["batches"] for s in b["samples"])
    grid = GridPolicy(**key["grid"])
    contacts = [_wide_contacts("prefix", prefix, grid, key["version"]), *_paired_contacts(views)]
    if not views.wide.stalled:
        contacts.append(_wide_contacts(
            "continue_wide", restore_prefix(views.wide.index, views.wide.digest),
            grid, key["version"]))
    check_formal_contacts(plans[0], tuple(contacts))
    material = plans[0].plan.split.materials[0].material
    sneaky = dc_replace(material, source=dc_replace(material.source, origin="development"))
    leak = (*contacts, _Contacts("leak", (sneaky,), frozenset(), "development"))
    with pytest.raises(ValueError, match="learning contact"):
        check_formal_contacts(plans[0], leak)
