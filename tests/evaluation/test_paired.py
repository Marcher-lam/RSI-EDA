"""Controlled E2 comparisons with two registered blocks."""
import json
from dataclasses import replace
from pathlib import Path

import pytest

from rsi_eda.block.scoring import ScoreProcess
from rsi_eda.evaluation.budgets import Resources, allocate_budget
from rsi_eda.evaluation.dispatch import dispatch_pair
from rsi_eda.evaluation.isolation import RunScope
from rsi_eda.evaluation.manifest import FrozenPlan, Profile
from rsi_eda.evaluation.native_rsi_eda import (
    ArmRun, ReportExport, RsiEdaDriver, VerifiedStart, file_digest, run_rsi_eda,
)
from rsi_eda.evaluation.pair_plan import plan_pairs
from rsi_eda.evaluation.paired import summarize_pairs
from rsi_eda.evaluation.rows import ResultRow, build_row
from rsi_eda.evaluation.splits import audit_splits
from rsi_eda.repair.diagnose import Opening
from rsi_eda.repair.initial import InitialReport
from rsi_eda.repair.run import Delivered, RepairResult
from rsi_eda.tools.preview import Parent

from .test_isolation import frozen
from .test_manifest import digest
from .test_native_rsi_eda import Recorded, Unchanged
from .test_pair_plan import BILLS, D, LEDGER, ORDER, W
from .test_rows import evidence, trajectory
from .test_splits import block, registry


def matrix(tmp_path: Path, *, shifted: bool = False) -> tuple[FrozenPlan, tuple[ResultRow, ...]]:
    """One frozen plan, two blocks, two repeats and four distinct outcomes per arm."""
    clean: RsiEdaDriver
    official = json.dumps({"rules": {"S.1": {"violation_count": 0, "violations": []}}},
                          sort_keys=True).encode()
    image = b"controlled clean layout, left=121"
    script = b"left = 121\n"

    def register(profile: Profile, base: RsiEdaDriver) -> FrozenPlan:
        nonlocal clean
        items = block(), block("clean", width=20, key="c")
        split = audit_splits(items, registry(*items), ())
        bills = allocate_budget("equal_repair", BILLS, ("case", "clean"), LEDGER.policy)
        pairs = plan_pairs("E2", split, (W, D), bills, 2, ORDER)
        data = replace(profile.inputs[0], block="clean", bundle=items[1].material.input_digest,
                       gds=digest(image), rendered_gds=digest(image), script=digest(script),
                       report=digest(official), calibration_id="cal-" + digest(official))
        entries = dict(base.assets.entries)
        for name, raw in (("gds", image), ("layout_script", script), ("drc_report", official)):
            path = base.assets.root / ("clean-" + name)
            path.write_bytes(raw)
            entries[name] = replace(entries[name], path=path, sha256=digest(raw))
        # trajectory installs the v2 parser before calling register, after creating base.
        parser = entries["process_klayout_reports"]
        assert file_digest(parser.path) == profile.physical.parser
        entries[parser.name] = replace(parser, sha256=profile.physical.parser)
        assets = replace(base.assets, entries=entries, case=data.block)
        deps = dict(base.calibration.dependencies)
        deps.update(case=data.block, gds=data.gds, layout_script=data.script,
                    drc_report=data.report, process_klayout_reports=profile.physical.parser)
        calibration = replace(base.calibration, case=data.block, calibration_id=data.calibration_id,
                              original_gds_sha256=data.gds, rendered_gds_sha256=data.rendered_gds,
                              original_script_sha256=data.script, rendered_script_sha256=data.script,
                              dependencies=deps, positions=(), rule_counts={"S.1": 0})
        clean = replace(base, assets=assets, calibration=calibration)
        return frozen(tmp_path / "matrix", replace(profile, inputs=(*profile.inputs, data)), pairs)

    def choose(scope: RunScope) -> tuple[int, ...]:
        return (1, 0) if scope.index == scope.pair.repeat - 1 else (1,)

    def points(scope: RunScope) -> float | None:
        if scope.pair.block == "clean":
            return (5.0 if shifted and scope.index else 1.0) if scope.pair.repeat == 1 else None
        return 4.0 if choose(scope) == (1, 0) else 1.0

    plan, repair, source = trajectory(tmp_path, (1, 0), other=(1,), register=register,
                                     choose=choose, points=points)
    originals = {"case": source, "clean": clean.assets.entries["drc_report"].path}

    class Clean(Unchanged):
        def opening(self) -> Opening:
            return replace(super().opening(), parent=Parent(digest(image), self.objects))

        def deliver(self, parent: Parent, report: InitialReport, out: Path) -> Delivered:
            out.mkdir(parents=True, exist_ok=True)
            (out / "final.gds").write_bytes(image)
            return Delivered(status="ORIGINAL", digest=digest(image), report_sha256=report.report_sha256)

    def execute(scope: RunScope) -> ArmRun:
        if scope.pair.block == "case":
            return repair(scope)
        assert scope.pair.block == "clean" and scope.data.gds == digest(image)
        backend = Clean(b_left=121)
        actor = Recorded()
        initial = backend.opening().report
        assert initial.markers == () and initial.report_sha256 == digest(b"")

        def check(gds: str) -> VerifiedStart:
            assert gds == scope.data.gds
            return VerifiedStart("VERIFIED", initial.verification_id, digest(b""), (),
                                 official_digest=scope.data.report)

        def export(result: RepairResult) -> ReportExport:
            assert result.outcome == "NO_REPAIR" and result.trace.accepted == 0
            return ReportExport(result.trace.report.verification_id, scope.data.gds, b"",
                                scope.data.report, official)

        def scorer(args: tuple[str, ...]) -> ScoreProcess:
            for flag in ("--original-drc", "--new-drc"):
                assert Path(args[args.index(flag) + 1]).read_bytes() == official
            path = Path(args[args.index("--output") + 1])
            path.write_text(json.dumps(dict(score=points(scope), valid_repair=False,
                                            original_violations=0, final_violations=0,
                                            removed_violations=0, new_violations=0)))
            return ScoreProcess(0, "controlled clean case")

        driver = replace(clean, check=check, actor=lambda _: actor, backend=lambda _: backend,
                         official_report=export, score_runner=scorer)
        run = run_rsi_eda(scope, driver, scope.memory.view_id, scope.memory.view_digest)
        assert run.status == "no_repair" and run.delivery and not actor.shown, run.reason
        assert run.cost.drc_completed == 1 and run.cost.api == run.cost.attempts == 0
        return run

    rows: list[ResultRow] = []
    for pair in plan.plan.pairs:
        result = dispatch_pair(plan, pair.pair_id, execute)
        assert not result.missing and len(result.attempts) == 2, result.missing
        for attempt in result.attempts:
            row = build_row(plan, attempt, evidence(originals[pair.block]))
            row.verify(plan)
            expected = points(attempt.scope)
            assert row.score == expected and row.input_digest == pair.input_digest, row.stop_reason
            assert row.validity == ("invalid" if expected is None else "valid"), row.stop_reason
            if expected is None:
                assert row.task_result == "no_repair" and row.scoring == "unverified" and row.cost
            rows.append(row)
    assert len(rows) == 8
    return plan, tuple(rows)


def test_eval_denominators(tmp_path: Path) -> None:
    plan, rows = matrix(tmp_path)
    report = summarize_pairs(plan, tuple(reversed(rows)))
    assert len(report.pairs) == 4 and report.effective == 3
    assert [p.difference for p in report.pairs] == [-3, 3, 0, None]
    assert report.mean_difference == 0
    for arm in report.arms:
        assert (arm.planned, arm.needed, arm.no_repair, arm.failed, arm.invalid) == (4, 2, 1, 1, 1)
        assert arm.success == 1 and arm.per_plan == 0.25 and arm.per_needed == 0.5
        assert arm.invalid_rate == 0.25
    case, clean = report.blocks
    assert case.differences == (-3, 3) and case.spread == 6 and case.mean == 0
    assert clean.differences == (0,) and clean.spread is None
    for index in (0, 1):
        same_arm = [p.slots[index].last for p in report.pairs[:2]]
        first, second = same_arm
        assert first and second and first.arm == second.arm and first.block == second.block
        assert first.repeat == 1 and second.repeat == 2 and first.seed != second.seed
        assert first.pair_id != second.pair_id and first.score_ref != second.score_ref
        assert first.score == (4 if index == 0 else 1)
        assert second.score == (1 if index == 0 else 4)


def test_eval_missing_pair(tmp_path: Path) -> None:
    plan, rows = matrix(tmp_path)
    subset = tuple(r for r in rows if r.block == "clean" and
                   (r.repeat == 2 or r.arm == "continue_wide"))
    report = summarize_pairs(plan, subset)
    assert report.effective == 0 and report.mean_difference is None
    assert all(b.mean is None and b.spread is None for b in report.blocks)
    for arm in report.arms:
        assert arm.planned == 4 and arm.per_plan == 0 and arm.per_needed is None
        assert arm.needed == 0 and arm.no_repair + arm.invalid == 4
    for pair in report.pairs:
        assert pair.difference is None and pair.missing
    a, b, c, d = report.pairs
    assert a.values == b.values == d.values == (None, None) and c.values == (1, None)
    assert c.missing == ("paired_drs: missing planned position",)
    assert d.slots[1].last and d.slots[1].cost and d.slots[1].cost.drc == 1
    assert c.slots[1].last is None and c.slots[1].cost is None


def test_retry_spend_once_and_no_best_of(tmp_path: Path) -> None:
    plan, execute, original = trajectory(tmp_path, (2, 1), other=(2,))
    fee = Resources(seconds=3, drc=1, drc_started=1)

    def retry(scope: RunScope) -> ArmRun:
        if scope.index == 0 and scope.technical_attempt == 1:
            return ArmRun(scope, "infrastructure", ORDER.service, fee, "unavailable")
        return execute(scope)

    runs = dispatch_pair(plan, plan.plan.pairs[0].pair_id, retry)
    rows = tuple(build_row(plan, a, evidence(original)) for a in runs.attempts)
    first, second, other = rows
    report = summarize_pairs(plan, rows)
    arm = report.arms[0]
    assert report.effective == 1 and arm.planned == 2 and arm.needed == 1
    assert report.pairs[0].slots[0].cost == runs.total(0)
    assert second.cost and arm.known_cost == fee + second.cost and arm.unknown == 1
    assert arm.partial == 1 and arm.failed == 1 and arm.success == 0
    assert arm.failure_rate == arm.needed_rate == 0.5 and arm.no_repair_rate == 0
    with pytest.raises(ValueError, match="duplicate"):
        summarize_pairs(plan, (*rows, second))
    for missing in ((second, other), (first, other)):
        gap = summarize_pairs(plan, missing)
        assert gap.effective == 0 and gap.arms[0].invalid == 2 and gap.pairs[0].missing
        assert gap.pairs[0].slots[0].cost is None
    with pytest.raises(ValueError):
        summarize_pairs(plan, (first, replace(second, score=10), other))
    first.attempt.archive.write_bytes(b"changed")
    with pytest.raises(ValueError):
        summarize_pairs(plan, rows)


def test_block_mean_uses_each_block_once(tmp_path: Path) -> None:
    plan, rows = matrix(tmp_path, shifted=True)
    subset = tuple(r for r in rows if r.block != "clean" or r.repeat == 2)
    assert summarize_pairs(plan, subset).mean_difference == 0
    full = summarize_pairs(plan, rows)
    assert full.mean_difference == 2.0 and full.blocks[1].mean == 4.0
    assert full.arms[0].unknown == 0 and full.arms[0].known_cost.drc == 5
    assert full.arms[0].no_repair_rate == 0.25 and full.paired_rate == 0.75
    assert full.pairs[0].values == (4.0, 1.0)
    for drift in (replace(rows[0], seed=88), replace(rows[0], arm="unknown"),
                  replace(rows[0], repeat=True), replace(rows[0], pair_id="no-slot")):
        with pytest.raises(ValueError):
            summarize_pairs(plan, (drift, *rows[1:]))


@pytest.mark.parametrize("change", ["archive", "late", "pin"])
def test_invalidated_retry_basis_is_confined_to_its_slot(tmp_path: Path, change: str) -> None:
    plan, execute, original = trajectory(tmp_path, (1, 0))
    fee = Resources(api=1, seconds=1)

    def retry(scope: RunScope) -> ArmRun:
        if (scope.pair.repeat, scope.index, scope.technical_attempt) == (1, 0, 1):
            return ArmRun(scope, "infrastructure", ORDER.service, fee, "restart")
        return execute(scope)

    attempts = tuple(a for pair in plan.plan.pairs
                     for a in dispatch_pair(plan, pair.pair_id, retry).attempts)
    first = attempts[0]
    broken = {"archive": first.archive, "late": first.scope.root / "drafts" / "answer",
              "pin": first.pin}[change]
    broken.write_bytes(b"changed")
    rows = tuple(build_row(plan, a, evidence(original)) for a in attempts)
    assert rows[0].validity == "invalid"
    report = summarize_pairs(plan, rows)
    gap, kept = report.pairs
    assert report.effective == 1 and kept.difference == 0 and not kept.missing
    assert gap.missing and gap.difference is None and gap.values == (None, 3)
    assert rows[0].stop_reason in gap.slots[0].reason
    assert report.arms[0].planned == 2 and report.arms[0].invalid == 1
    assert report.arms[1].success == 2 and report.arms[1].invalid == 0
    assert rows[1].cost and rows[-1].cost
    known = rows[1].cost + rows[-1].cost
    assert report.arms[0].known_cost == (known if change == "pin" else fee + known)
    assert report.arms[0].unknown == int(change == "pin")
