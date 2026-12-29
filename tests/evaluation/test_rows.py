"""Controlled repairs using the same charges, submissions, and scoring path as E07."""
import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from types import CodeType, FunctionType
from typing import TYPE_CHECKING

import pytest

from rsi_eda.evaluation.dispatch import dispatch_pair
from rsi_eda.evaluation.rows import Evidence, build_row

from rsi_eda.block.handoff import BindingBundle
from rsi_eda.block.sanity import ProcessResult, SanityCandidate, SanityCheck, run_sanity
from rsi_eda.block.scoring import ScoreProcess
from rsi_eda.core.geometry import Rect
from rsi_eda.evaluation.isolation import RunScope
from rsi_eda.evaluation.manifest import FrozenPlan, Profile
from rsi_eda.evaluation.native_rsi_eda import (
    ArmRun, ReportExport, RsiEdaDriver, VerifiedStart, file_digest, run_rsi_eda,
)
from rsi_eda.repair.diagnose import Opening, RepairBudget
from rsi_eda.repair.initial import InitialReport, TaskTarget
from rsi_eda.repair.run import Delivered, RepairResult
from rsi_eda.runtime.binding import Verification
from rsi_eda.runtime.budget import Permit, reserve
from rsi_eda.tools.expand import Candidate
from rsi_eda.tools.inspect import ObjectView
from rsi_eda.tools.preview import Parent

from .test_isolation import frozen
from .test_manifest import digest
from .test_native_rsi_eda import Recorded, Unchanged, setup_rsi_eda

if TYPE_CHECKING:
    from test_run import _Position, _move, _stop
else:
    from tests.repair.test_run import _Position, _move, _stop


PARSER = b"def _violation_dedupe_key(violation):\n    return violation['position']\n"


def trajectory(tmp_path: Path, counts: tuple[int, ...] = (10, 8, 6, 5), *,
               other: tuple[int, ...] | None = None, score: float | None = 3.0,
               targets: bool = True, fault: str = "",
               register: Callable[[Profile, RsiEdaDriver], FrozenPlan] | None = None,
               choose: Callable[[RunScope], tuple[int, ...]] | None = None,
               points: Callable[[RunScope], float | None] | None = None,
               ) -> tuple[FrozenPlan, Callable[[RunScope], ArmRun], Path]:
    routes = counts, counts if other is None else other
    for route in routes:
        assert 1 <= len(route) <= 4 and route[0] == counts[0]
        assert all(type(n) is int and 0 <= n <= 10 for n in route)
        assert all(a > b for a, b in zip(route, route[1:]))
    n = counts[0]

    def positions(size: int) -> tuple[tuple[str, str, int], ...]:
        if fault == "multiplicity" and size:
            return (("S.1", "P0", size),)
        return tuple(("S.1", f"P{i}", 1) for i in range(size))

    def official(size: int) -> bytes:
        violations = [{"position": key} for _, key, m in positions(size) for _ in range(m)]
        declared: int = size
        if fault == "official_count" and size == 1:
            declared = True
        if fault == "official_key" and size == 1:
            violations = [{"position": "unknown"}]
        if fault == "false_clear" and size == 1:
            violations, declared = [], 0
        rules = {"S.1": {"violation_count": declared, "violations": violations}}
        if fault == "coverage" and size == 0:
            rules.clear()
        if fault == "other_rule" and size == 0:
            rules["S.2"] = rules.pop("S.1")
        if fault == "two_rules":
            rules["S.2"] = {"violation_count": 0, "violations": []}
        if fault == "clean_report" and size == 0:
            return json.dumps({"rules": {}, "total_violations": 0,
                               "total_rules_violated": 0}, sort_keys=True).encode()
        return json.dumps({"rules": rules}, sort_keys=True).encode()

    def raw(size: int) -> bytes:
        return ";".join(f"{r}@{k}" for r, k, _ in positions(size)).encode()

    def box(i: int) -> Rect:
        return Rect(92 + 2*i, 1, 93 + 2*i, 2)

    source, base, _, _ = setup_rsi_eda(tmp_path / "source")
    original = (base.assets.root / "original.json").absolute()
    original.write_bytes(official(n))
    pin = file_digest(original)
    entries = dict(base.assets.entries)
    entries["drc_report"] = replace(entries["drc_report"], path=original, sha256=pin)
    parser = entries["process_klayout_reports"].path
    parser.write_bytes(PARSER)
    entries["process_klayout_reports"] = replace(entries["process_klayout_reports"], sha256=digest(PARSER))
    assets = replace(base.assets, entries=entries)
    data = replace(source.data, report=pin, calibration_id="cal-" + pin)
    calibration = replace(base.calibration, calibration_id=data.calibration_id,
                          positions=positions(n), rule_counts={"S.1": n},
                          dependencies={**base.calibration.dependencies, "drc_report": pin,
                                        "process_klayout_reports": digest(PARSER)})
    profile = replace(source.frozen.profile, inputs=(data,),
                  physical=replace(source.frozen.profile.physical, parser=digest(PARSER)),
                  memory=(source.memory, source.memory))
    plan = frozen(tmp_path / "dispatch", profile) if register is None else register(profile, base)
    ids = sorted({0, n-1}) if targets and n else []
    task = base.guidance.repair
    assignment = replace(task.assignment, targets=tuple(
        TaskTarget(f"target-{i}", "S.1", box(i)) for i in ids))
    guide = replace(base.guidance, repair=replace(task, assignment=assignment))

    def execute(scope: RunScope) -> ArmRun:
        assert scope.frozen == plan and scope.arm.policy == "block_progress"
        route = choose(scope) if choose else routes[scope.index]
        assert route[0] == n
        steps = len(route) - 1
        actor = Recorded(*(_move("B", 1, "S.1@P0") for _ in range(steps)), _stop("done"))
        checks: list[tuple[Path, SanityCheck]] = []

        def check(gds: str) -> VerifiedStart:
            assert gds == data.gds
            sha = digest(raw(n))
            return VerifiedStart("VERIFIED", f"v-{sha[:12]}", sha, positions(n),
                                 official_digest=pin)

        class SequenceBench(Unchanged):
            def __init__(self, budget: RepairBudget) -> None:
                super().__init__()
                self.ledger, self.charge = budget.ledger, budget.charge

            def _positions(self, objects: Mapping[str, ObjectView]) -> tuple[_Position, ...]:
                size = route[objects["B"].bounds.x0 - 117]
                return tuple(_Position(rule, key, box(i), multiplicity=m)
                             for i, (rule, key, m) in enumerate(positions(size)))

            def check_with_permit(self, candidate: Candidate, permit: Permit) -> Verification:
                step = len(checks) + 1
                assert candidate.draft.objects["B"].bounds.x0 == 117 + step
                root = scope.root / f"candidate-{step}"
                root.mkdir()
                script, gds = root / "layout.py", root / "layout.gds"
                script.write_text(f"left = {117+step}\n")
                gds.write_bytes(f"layout-{117+step}".encode())
                sha = file_digest(gds)
                paid = reserve(self.ledger, replace(self.charge, resource="sanity",
                               purpose="sanity", event_id=f"sanity-{step}", input_digest=sha))

                def controlled(command: tuple[str, ...]) -> ProcessResult:
                    path = Path(command[-1].split("=", 1)[1])
                    path.write_text(json.dumps(dict(passed=True, connectivity_preserved=True,
                                                    seeds_checked=3)))
                    return ProcessResult(0, "controlled sanity")

                sanity = run_sanity(assets, SanityCandidate(script, gds), root / "sanity",
                                    run=lambda command: paid.start(lambda _: controlled(command)))
                assert sanity.status == "PASSED"
                paid.complete()
                checks.append((root, sanity))
                report = self._report(candidate.draft.objects)
                path = root / "raw"
                permit.start(lambda _: path.write_bytes(raw(route[step])))
                permit.complete()
                assert file_digest(path) == report.report_sha256
                return replace(super().check(candidate), verification_id=report.verification_id,
                               candidate_digest=sha, candidate_path=str(gds), report_path=str(path),
                               report_sha256=report.report_sha256, deck_sha256=plan.profile.physical.deck)

            def read_back(self, candidate: Candidate, verification: Verification) -> Opening:
                opened = super().read_back(candidate, verification)
                sha = file_digest(checks[-1][0] / "layout.gds")
                assert verification.candidate_digest == sha
                return replace(opened, parent=Parent(sha, self.objects))

            def deliver(self, parent: Parent, report: InitialReport, out: Path) -> Delivered:
                if not self.read:
                    return super().deliver(parent, report, out)
                out.mkdir(exist_ok=True, parents=True)
                image = out / "final.gds"
                image.write_bytes((checks[-1][0] / "layout.gds").read_bytes())
                return Delivered(status="DELIVERED", digest=file_digest(image),
                                 report_sha256=report.report_sha256)

        def export(result: RepairResult) -> ReportExport:
            trace = result.trace
            assert trace.accepted == trace.formal_checks == len(checks) == steps
            turns = [turn for turn in trace.rounds if turn.accepted]
            for i, turn in enumerate(turns):
                assert turn.verdict and turn.verdict.advance and turn.verdict.added == 0
                assert turn.verdict.removed == route[i] - route[i+1]
            vid = trace.report.verification_id
            if not steps:
                return ReportExport(vid, data.gds, raw(n), pin, original.read_bytes())
            root, sanity = checks[-1]
            report, script, source_raw = root / "verified.json", root / "layout.py", root / "raw"
            report.write_bytes(official(route[-1]))
            physical = scope.frozen.profile.physical
            binding = BindingBundle(
                vid, root / "layout.gds", result.parent_digest, report, file_digest(report),
                file_digest(script), physical.deck, physical.parser, file_digest(source_raw),
                sanity.json_sha256, sanity.log_sha256, parent_digest=turns[-1].parent,
                script_path=script, raw_report_path=source_raw,
                sanity_json_path=root / "sanity/sanity.json")
            return ReportExport(vid, result.parent_digest, source_raw.read_bytes(),
                                file_digest(report), report.read_bytes(), binding, sanity)

        def scorer(command: tuple[str, ...]) -> ScoreProcess:
            def arg(flag: str) -> Path:
                return Path(command[command.index(flag)+1])
            assert arg("--original-drc").read_bytes() == official(n)
            assert arg("--new-drc").read_bytes() == official(route[-1])
            fields: dict[str, object] = dict(
                score=points(scope) if points else score, original_violations=n, final_violations=route[-1],
                removed_violations=n-route[-1], new_violations=0, valid_repair=steps > 0)
            if fault == "score_count":
                fields["final_violations"] = route[-1] + 1
            if fault == "score_bool":
                fields["removed_violations"] = True
            if fault == "targets":
                fields["successful_targets"] = 2
            if fault == "candidate":
                fields["final_gds_digest"] = digest(b"alien")
            if fault == "verification":
                fields["verification_id"] = "missing"
            if fault == "score_ref":
                fields["score_ref"] = "elsewhere"
            arg("--output").write_text(json.dumps(fields))
            return ScoreProcess(0, "controlled score")

        driver = replace(base, assets=assets, calibration=calibration, guidance=guide,
                         check=check, actor=lambda _: actor, backend=SequenceBench,
                         official_report=export, score_runner=scorer)
        run = run_rsi_eda(scope, driver, scope.memory.view_id, scope.memory.view_digest)
        expected = "no_repair" if not n else "improved" if steps else "unchanged"
        assert run.status == expected and run.delivery is not None, run.reason
        assert run.cost.api == steps + int(route[-1] > 0) == len(actor.shown)
        assert run.cost.attempts == run.cost.sanity == len(run.accepted) == steps
        assert run.cost.drc == run.cost.drc_started == run.cost.drc_completed == steps + 1
        assert run.delivery.report == digest(official(route[-1]))
        return run

    return plan, execute, original


def evidence(original: Path) -> Evidence:
    parser = original.with_name("process_klayout_reports")
    module = compile(PARSER, str(parser), "exec", dont_inherit=True)
    code = next(c for c in module.co_consts if isinstance(c, CodeType))
    env: dict[str, object] = {"__file__": str(parser)}
    key = FunctionType(code, env)
    env[code.co_name] = key
    return Evidence(original, parser, key)


def test_eval_first_last(tmp_path: Path) -> None:
    plan, execute, original = trajectory(tmp_path)
    pair = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    assert not pair.missing, [(a.reason, a.run) for a in pair.attempts]
    for attempt in pair.attempts:
        row = build_row(plan, attempt, evidence(original))
        assert row.validity == "valid", row.stop_reason
        assert row.initial_count == 10 and row.final_count == row.retained == 5
        assert row.removed_locations == row.net == 5 and row.added_locations == 0
        assert row.accepted_steps and row.by_rule
        assert row.last_step == 1 and [s.count for s in row.accepted_steps] == [8, 6, 5]
        assert len({s.event for s in row.accepted_steps}) == 3
        assert row.accepted_steps[-1].gds == row.final_gds_digest
        assert row.successful_targets == 1 and row.partial and not row.cleared
        assert row.by_rule[0].rule == "S.1" and row.by_rule[0].removed == 5
        assert row.score == 3 and row.score_ref and row.score_ref.path.is_file()
        assert row.cost == attempt.cost and row.drc_completed == 4
        assert row.sanity_calls == row.attempts == 3 and row.api_calls == 4
        row.verify(plan)


@pytest.mark.parametrize("fault", ["report", "score", "original"])
def test_eval_invalid_row(tmp_path: Path, fault: str) -> None:
    plan, execute, original = trajectory(tmp_path, (1, 0), score=None if fault == "score" else 4)
    pair = plan.plan.pairs[1]
    result = dispatch_pair(plan, pair.pair_id, execute)
    assert not result.missing
    a = result.attempts[0]
    if fault == "report":
        (a.scope.output / "final.drc.json").write_text("{}")
    if fault == "original":
        original.write_bytes(b"{}")
    row = build_row(plan, a, evidence(original))
    assert row.validity == "invalid" and row.stop_reason
    assert row.block == pair.block and row.repeat == pair.repeat
    assert row.cost == a.cost and row.drc_charged == 2
    assert row.score is None and row.score_ref is None and row.scoring == "unverified"
    if fault != "score":
        assert row.initial_count is row.final_count is row.cleared is None
    else:
        assert row.cleared and row.final_count == 0
    row.verify(plan)


@pytest.mark.parametrize("fault", ["official_count", "official_key", "false_clear", "score_count",
                                   "score_bool", "targets", "candidate", "verification", "score_ref"])
def test_newly_sealed_but_inconsistent_evidence(tmp_path: Path, fault: str) -> None:
    route = (1,) if fault == "false_clear" else (2, 1)
    plan, execute, original = trajectory(tmp_path, route, fault=fault)
    pair = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    assert not pair.missing
    row = build_row(plan, pair.attempts[0], evidence(original))
    assert row.validity == "invalid" and row.stop_reason
    assert row.score is None and not row.cleared
    assert row.cost and row.cost.drc == len(route)
    row.verify(plan)


def test_reference_and_row_substitution_never_validate(tmp_path: Path) -> None:
    from rsi_eda.evaluation.budgets import Resources

    plan, execute, original = trajectory(tmp_path, (1, 0))
    pair = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    first, other = pair.attempts
    material = evidence(original)
    row = build_row(plan, first, material)
    assert row.validity == "valid" and row.cleared and row.successful_targets == 1
    assert row.accepted_steps and row.score_ref
    for changed in (replace(row, score=bool(row.score)),
                    replace(row, successful_targets=2),
                    replace(row, final_gds_digest=row.input_digest),
                    replace(row, accepted_steps=()), replace(row, attempt=other),
                    replace(row, score_ref=replace(row.score_ref, path=original))):
        with pytest.raises(ValueError):
            changed.verify(plan)
    mismatch = build_row(plan, first, replace(material, key=lambda _: "unknown"))
    assert mismatch.validity == "invalid"
    forged = build_row(plan, replace(first, cost=Resources()), material)
    assert forged.validity == "invalid" and forged.cost is None
    assert first.run and first.run.delivery
    wrong = replace(first.run, delivery=replace(first.run.delivery, score_ref=original))
    assert build_row(plan, replace(first, run=wrong), material).validity == "invalid"


@pytest.mark.parametrize("route", [(0,), (2,), (2, 0)])
def test_row_preserves_measured_zero_and_separates_recorded_usage(
        tmp_path: Path, route: tuple[int, ...]) -> None:
    plan, execute, original = trajectory(tmp_path, route, targets=False)
    pair = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    assert not pair.missing
    a = pair.attempts[0]
    row = build_row(plan, a, evidence(original))
    assert row.validity == "valid" and row.score == 3
    assert row.initial_count == route[0] and row.final_count == route[-1]
    assert row.cleared == (len(route) == 2) and not row.partial
    assert (row.task_result == "no_repair") == (route == (0,))
    assert row.successful_targets == 0 and row.last_step == (2 if len(route) == 2 else None)
    assert row.cost and row.drc_charged == len(route)
    record = json.loads(row.payload())
    assert record["model_calls"] == 0 and record["replays"] == row.api_calls
    assert record["drc_started"] == len(route) and record["measurements"] == row.cost.measure
    row.verify(plan)


def test_invalid_charge_known_and_unknown(tmp_path: Path) -> None:
    from rsi_eda.evaluation.budgets import Resources

    plan, _, original = trajectory(tmp_path, (1,))

    def failed(scope: RunScope) -> ArmRun:
        if scope.index:
            raise RuntimeError("missing receipt")
        return ArmRun(scope, "invalid", "service-v1", Resources(seconds=1, drc=1), "unreadable")

    pair = dispatch_pair(plan, plan.plan.pairs[0].pair_id, failed)
    left, right = (build_row(plan, a, evidence(original)) for a in pair.attempts)
    assert left.cost and left.drc_charged == 1 and left.final_count is None
    assert right.cost is None and right.drc_charged is None and right.score is None
    assert left.validity == right.validity == "invalid"
    assert left.stop_reason == "unreadable" and right.stop_reason == "missing receipt"


def test_repeated_positions_preserve_multiplicity_and_parser_binding(tmp_path: Path) -> None:
    plan, execute, original = trajectory(tmp_path, (2,), targets=False, fault="multiplicity")
    result = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    assert not result.missing
    attempt = result.attempts[0]
    material = evidence(original)
    row = build_row(plan, attempt, material)
    assert row.validity == "valid", row.stop_reason
    assert row.retained == row.initial_count == row.final_count == 2
    assert row.by_rule and row.by_rule[0].remaining == 2
    shadow = tmp_path / "unregistered-parser"
    shadow.write_bytes(material.parser.read_bytes())
    assert build_row(plan, attempt, replace(material, parser=shadow)).validity == "invalid"


def test_substitution_cannot_hide_a_new_official_key(tmp_path: Path) -> None:
    plan, execute, original = trajectory(tmp_path, (2, 1), fault="official_key")
    pair = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    bad = replace(evidence(original),
                  key=lambda v: "P0" if v["position"] == "unknown" else str(v["position"]))
    row = build_row(plan, pair.attempts[0], bad)
    assert row.validity == "invalid" and not row.cleared


def test_explicit_clean_rule_is_reported(tmp_path: Path) -> None:
    plan, execute, original = trajectory(tmp_path, (0,))
    pair = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    row = build_row(plan, pair.attempts[0], evidence(original))
    assert row.by_rule and [(r.rule, r.remaining) for r in row.by_rule] == [("S.1", 0)]


def test_missing_rule_coverage_without_a_clean_total_is_invalid(tmp_path: Path) -> None:
    plan, execute, original = trajectory(tmp_path, (1, 0), fault="coverage")
    pair = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    row = build_row(plan, pair.attempts[0], evidence(original))
    assert row.validity == "invalid" and not row.cleared


def test_cleared_rule_disappears_and_a_clean_report_is_empty(tmp_path: Path) -> None:
    plan, execute, original = trajectory(tmp_path, (1, 0), fault="clean_report")
    pair = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    row = build_row(plan, pair.attempts[0], evidence(original))
    assert row.validity == "valid" and row.cleared and row.final_count == 0
    rules = row.by_rule or ()
    assert [(r.rule, r.removed, r.remaining) for r in rules] == [("S.1", 1, 0)]


@pytest.mark.parametrize("fault", ["other_rule", "two_rules"])
def test_rule_catalog_may_gain_or_keep_rules_across_clearance(
        tmp_path: Path, fault: str) -> None:
    plan, execute, original = trajectory(tmp_path, (1, 0), fault=fault)
    pair = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    row = build_row(plan, pair.attempts[0], evidence(original))
    rules = row.by_rule or ()
    if fault == "two_rules":
        assert row.validity == "valid" and row.cleared
        assert [(r.rule, r.removed, r.remaining) for r in rules] == [
            ("S.1", 1, 0), ("S.2", 0, 0)]
    else:
        # The official report only lists violated rules: a repaired rule may
        # vanish and a newly violated rule may appear.
        assert row.validity == "valid" and row.cleared
        assert [(r.rule, r.removed, r.added, r.remaining) for r in rules] == [
            ("S.1", 1, 0, 0), ("S.2", 0, 0, 0)]


def test_repeated_same_input_keeps_distinct_attempts(tmp_path: Path) -> None:
    def register(profile: Profile, driver: RsiEdaDriver) -> FrozenPlan:
        assert driver.service
        return frozen(tmp_path / "repeat", profile)

    plan, execute, original = trajectory(
        tmp_path, (1, 0), register=register, choose=lambda s: (1, 0) if s.pair.repeat == 1 else (1,),
        points=lambda s: 1.5 if s.pair.repeat == 1 else -2.0)
    rows = [build_row(plan, dispatch_pair(plan, p.pair_id, execute).attempts[0], evidence(original))
            for p in plan.plan.pairs]
    assert [r.score for r in rows] == [1.5, -2.0]
    assert [r.cleared for r in rows] == [True, False]
    assert rows[0].input_digest == rows[1].input_digest and rows[0].score_ref != rows[1].score_ref
