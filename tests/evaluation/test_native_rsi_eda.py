import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from .test_isolation import frozen
from .test_manifest import DATA as BASE, VIEW, PLAN, PROFILE as DEFAULT, digest

if TYPE_CHECKING:
    from memory.test_binding import _evaluation_setup, _evaluation_request, _write_view
    from test_run import Bench, Recorded as BaseRecorded, _Position, _binding, _budget, _move, _stop
else:
    from tests.memory.test_binding import _evaluation_setup, _evaluation_request, _write_view
    from tests.repair.test_run import Bench, Recorded as BaseRecorded, _Position, _binding, _budget, _move, _stop

from rsi_eda import SYSTEM_NAME
from rsi_eda.actor.session import Session
from rsi_eda.block.assets import Asset, AssetSet
from rsi_eda.block.scoring import ScoreProcess
from rsi_eda.block.roundtrip import Calibration
from rsi_eda.evaluation.budgets import Resources
from rsi_eda.evaluation.isolation import RunScope, isolate_arm
from rsi_eda.evaluation.manifest import Memory
from rsi_eda.evaluation.native_rsi_eda import (
    RsiEdaDriver, ReportExport, VerifiedStart, file_digest, run_rsi_eda,
)
from rsi_eda.memory.view import ViewPolicy, export_view
from rsi_eda.repair.diagnose import Opening, RepairBudget
from rsi_eda.repair.guidance import GuidanceBinding
from rsi_eda.repair.initial import InitialReport
from rsi_eda.repair.run import Delivered, RepairResult
from rsi_eda.tools.preview import Parent


DATA = replace(BASE, script=digest(b"layout"))
PROFILE = replace(DEFAULT, inputs=(DATA,), physical=replace(
    DEFAULT.physical, deck=digest(b"deck"), parser=digest(b"parser"), sanity=digest(b"sanity")))
MATERIAL = {"layout_script": b"layout", "gds": b"base", "drc_report": b"orig",
            "deck": b"deck", "process_klayout_reports": b"parser", "sanity_check": b"sanity",
            "score_repair": b"fixture-scorer"}


class Recorded(BaseRecorded):
    def __init__(self, *answers: str) -> None:
        super().__init__(*answers)
        self.session = Session(self.session.service, "local")


class Unchanged(Bench):
    def opening(self) -> Opening:
        return replace(super().opening(), parent=Parent(DATA.gds, self.objects))

    def deliver(self, parent: Parent, report: InitialReport, out: Path) -> Delivered:
        out.mkdir(exist_ok=True, parents=True)
        (out / "final.gds").write_bytes(b"base")
        return Delivered(status="ORIGINAL", digest=DATA.gds, report_sha256=report.report_sha256)


def score(command: tuple[str, ...]) -> ScoreProcess:
    ref = Path(command[command.index("--output") + 1])
    ref.write_bytes(b'{"score": 3}')
    return ScoreProcess(0, "controlled fixture")


def assets(root: Path) -> AssetSet:
    entries = {}
    root = root / "bench"
    root.mkdir()
    for name, raw in MATERIAL.items():
        path = root / name
        path.write_bytes(raw)
        entries[name] = Asset(name, path, file_digest(path))
    return AssetSet(root, "case", entries, ())


def setup_rsi_eda(tmp_path: Path, text: bool = False) -> tuple[RunScope, RsiEdaDriver, Recorded, Path]:
    root, store, snap, view, _, commit, evidence = _evaluation_setup(tmp_path)
    if not text:
        view = export_view(snap, ViewPolicy(kind="empty"), evidence)
    sha = _write_view(root, view)
    request = _evaluation_request(view, sha, snapshot=snap, commit_id=commit)
    mem = Memory(snap.snapshot_id, commit, snap.sha256, view.view_id, sha,
                 view.visible_sha256, view.kind, view.permitted_revisions)
    plan = frozen(tmp_path, replace(PROFILE, memory=(VIEW, mem)))
    scope = isolate_arm(plan, PLAN.pairs[0].pair_id, SYSTEM_NAME, "paired_drs", 1)
    guide = GuidanceBinding(_binding(strategy="block_progress"), request, store,
                            lambda opening, targets: None, 3)
    actor = Recorded(_stop("done"))
    backend = Unchanged()
    positions = (("S.1", "B@117", 1),)
    dependencies = {name: digest(raw) for name, raw in MATERIAL.items()}
    dependencies.update(case="case", top_cell="top", dbu_nm="1", deck_sha256=PROFILE.physical.deck,
                        parser_contract="process_klayout_reports")
    cal = Calibration("QUALIFIED", "", "c1", "case", DATA.gds, DATA.gds, DATA.script,
                      DATA.script, dependencies, {"S.1": 1}, positions, (), None)

    def check(gds: str) -> VerifiedStart:
        assert gds == DATA.gds
        report = backend.opening().report
        assert report.report_sha256
        return VerifiedStart("VERIFIED", report.verification_id, report.report_sha256,
                             positions, official_digest=DATA.report)

    def export(result: RepairResult) -> ReportExport:
        assert result.outcome == "UNREPAIRED" and result.cost.model_calls == 0
        return ReportExport(result.trace.report.verification_id, DATA.gds,
                            b"S.1@B@117", DATA.report, b"orig")

    driver = RsiEdaDriver(cal, check, guide, lambda s: actor, lambda budget: backend, _budget(),
                     export,
                     assets(tmp_path), score, "service-v1")
    return scope, driver, actor, root / "views" / f"{view.view_id}.json"


def test_eval_rsi_eda_native(tmp_path: Path) -> None:
    scope, driver, actor, _ = setup_rsi_eda(tmp_path)
    result = run_rsi_eda(scope, driver, scope.memory.view_id, scope.memory.view_digest)
    assert result.status == "unchanged", result.reason
    assert len(actor.shown) == 1 and result.delivery and result.delivery.gds == DATA.gds
    assert result.cost.api == result.cost.drc == result.cost.drc_completed == 1
    assert result.memory and result.memory[:2] == (scope.memory.source_digest,
                                                   scope.memory.visible_digest)
    assert result.delivery.score_ref.read_bytes() == b'{"score": 3}'
    assert (scope.output / "case/final.gds").read_bytes() == b"base"


def test_eval_rsi_eda_invalid_view(tmp_path: Path) -> None:
    for mode in ("replaced", "missing", "empty_digest", "revision"):
        scope, driver, actor, file = setup_rsi_eda(tmp_path / mode, text=mode != "empty_digest")
        expected = scope.memory.view_digest
        if mode == "replaced":
            file.write_bytes(file.read_bytes() + b" ")
        elif mode == "missing":
            file.unlink()
        elif mode == "empty_digest":
            expected = "0" * 64
        else:
            mem = replace(scope.memory, revisions=(("exp-000001", 9),))
            f = frozen(tmp_path / mode, replace(PROFILE, memory=(VIEW, mem)))
            scope = isolate_arm(f, PLAN.pairs[0].pair_id, SYSTEM_NAME, "paired_drs", 1)
        result = run_rsi_eda(scope, driver, scope.memory.view_id, expected)
        assert result.status == "invalid" and result.reason
        assert not actor.shown and result.cost.api == result.cost.drc == 0
        assert not (scope.output / "score/official_score.json").exists()


def test_rsi_eda_compares_baseline_locations_and_scoring_input(tmp_path: Path) -> None:
    scope, driver, actor, _ = setup_rsi_eda(tmp_path / "positions")
    wrong = replace(driver, check=lambda gds: replace(driver.check(gds), positions=()))
    rejected = run_rsi_eda(scope, wrong, scope.memory.view_id, scope.memory.view_digest)
    assert rejected.status == "invalid" and not actor.shown and rejected.cost.drc == 1
    other, second, _, _ = setup_rsi_eda(tmp_path / "score")

    def change(command: tuple[str, ...]) -> ScoreProcess:
        Path(command[command.index("--new-drc") + 1]).write_bytes(b"unrelated")
        return score(command)

    bad = run_rsi_eda(other, replace(second, score_runner=change),
                other.memory.view_id, other.memory.view_digest)
    assert bad.status == "invalid" and bad.cost.api == 1


def test_rsi_eda_metered_backend_shares_initial_ledger(tmp_path: Path) -> None:
    from rsi_eda.repair.diagnose import RepairBudget
    from rsi_eda.runtime.binding import Verification
    from rsi_eda.runtime.budget import Permit
    from rsi_eda.tools.expand import Candidate

    scope, driver, actor, _ = setup_rsi_eda(tmp_path)

    class Metered(Unchanged):
        def __init__(self, budget: RepairBudget) -> None:
            super().__init__()
            self.ledger = budget.ledger
            self.charge = budget.charge
            assert self.ledger.balance("drc").charged == 1

        def check_with_permit(self, candidate: Candidate, permit: Permit) -> Verification:
            raise AssertionError("no candidate expected")

    result = run_rsi_eda(scope, replace(driver, backend=Metered), scope.memory.view_id,
                   scope.memory.view_digest)
    assert result.status == "unchanged" and len(actor.shown) == 1


def test_rsi_eda_official_report_must_come_from_final_verification(tmp_path: Path) -> None:
    scope, driver, _, _ = setup_rsi_eda(tmp_path)
    bad = replace(driver, official_report=lambda result: replace(
        driver.official_report(result), official=b"unrelated"))
    result = run_rsi_eda(scope, bad, scope.memory.view_id, scope.memory.view_digest)
    assert result.status == "invalid" and not (scope.output / "score/official_score.json").exists()


def test_rsi_eda_rejects_unregistered_edit_rights(tmp_path: Path) -> None:
    scope, driver, actor, _ = setup_rsi_eda(tmp_path)
    changed = replace(driver, limits=replace(driver.limits, edits=False))
    result = run_rsi_eda(scope, changed, scope.memory.view_id, scope.memory.view_digest)
    assert result.status == "invalid" and not actor.shown and result.cost.drc == 0


def test_rsi_eda_separate_repair_handoff_and_audit(tmp_path: Path) -> None:
    scope, driver, _, _ = setup_rsi_eda(tmp_path)
    result = run_rsi_eda(scope, driver, scope.memory.view_id, scope.memory.view_digest)
    assert result.delivery and result.delivery.score_ref == scope.output / "score/official_score.json"
    assert (scope.output / "score/score_audit.json").is_file()
    case = scope.output / "case"
    assert (case / "handoff.json").is_file()
    assert (case / "repair/final.gds").read_bytes() == (case / "final.gds").read_bytes()


def test_rsi_eda_controlled_failures_are_distinct(tmp_path: Path) -> None:
    from .test_pair_plan import BILLS, LIMIT, LEDGER
    from rsi_eda.evaluation.budgets import allocate_budget

    for expected in ("program_failed", "model_failed", "budget_exhausted"):
        scope, driver, _, _ = setup_rsi_eda(tmp_path / expected)
        if expected == "budget_exhausted":
            single = replace(LIMIT, drc=1, drc_started=1, drc_completed=1)
            policy = replace(LEDGER.policy, limit=single)
            assert policy.limit.drc_completed == policy.limit.drc_started == policy.limit.drc == 1
            ledger = allocate_budget(LEDGER.mode, BILLS, LEDGER.blocks, policy)
            f = frozen(tmp_path, scope.frozen.profile, replace(PLAN, allocation=ledger))
            scope = isolate_arm(f, PLAN.pairs[0].pair_id, SYSTEM_NAME, "paired_drs", 1)
        actor = Recorded('{"program":"x = 1"}') if expected == "program_failed" else Recorded()
        result = run_rsi_eda(scope, replace(driver, actor=lambda s: actor),
                       scope.memory.view_id, scope.memory.view_digest)
        assert result.status == expected, result.reason
        assert result.delivery and result.cost.drc_completed == 1


@pytest.mark.parametrize("fault", (
    "wrong_parent_facts", "wrong_candidate_facts", "none", "parent", "missing_parent", "wrong_candidate", "wrong_report", "wrong_verification",
    "unsettled_drc", "no_sanity_charge", "missing_sanity", "failed_sanity", "missing_script", "missing_raw",
    "submit_input", "submit_history", "submit_clean",
))
def test_rsi_eda_commit_is_bound_to_actual_parent(tmp_path: Path, fault: str) -> None:
    from rsi_eda.block.handoff import BindingBundle
    from rsi_eda.block.sanity import ProcessResult, SanityCandidate, SanityCheck, run_sanity
    from rsi_eda.runtime.binding import Verification
    from rsi_eda.runtime.budget import Permit, reserve
    from rsi_eda.tools.expand import Candidate

    scope, driver, _, _ = setup_rsi_eda(tmp_path)
    if fault == "wrong_candidate_facts":
        # Parent, D12 and G2 all start at two. Only the accepted read-back
        # disagrees: G2 reports one remaining while the actual report is empty.
        double = (("S.1", "B@117", 2),)
        initial = driver.check(DATA.gds)
        driver = replace(driver, check=lambda _: replace(initial, positions=double),
                         calibration=replace(driver.calibration, positions=double,
                                             rule_counts={"S.1": 2}))
    material = scope.root / "candidate"
    material.mkdir()
    gds, script, raw = material / "layout.gds", material / "script.py", material / "raw"
    gds.write_bytes(b"updated")
    script.write_bytes(b"script")
    raw.write_bytes(b"")
    checks: list[SanityCheck] = []

    class Cleared(Unchanged):
        def __init__(self, budget: RepairBudget) -> None:
            super().__init__()
            self.ledger, self.charge = budget.ledger, budget.charge

        def opening(self) -> Opening:
            opened = super().opening()
            if fault != "wrong_candidate_facts":
                return opened
            report = self._report(self.objects)
            marker = report.markers[0]
            assert isinstance(marker, _Position)
            return replace(opened, report=replace(report, markers=(replace(marker, multiplicity=2),)))

        def check_with_permit(self, candidate: Candidate, permit: Permit) -> Verification:
            if fault != "unsettled_drc":
                permit.start(lambda _: None)
                permit.complete()
            if fault != "no_sanity_charge":
                sanity = reserve(self.ledger, replace(self.charge, resource="sanity", purpose="sanity",
                                 event_id="sanity", input_digest=digest(b"updated")))
                sanity.start(lambda _: None)

            def controlled(command: tuple[str, ...]) -> ProcessResult:
                ok = fault != "failed_sanity"
                Path(command[-1].split("=", 1)[1]).write_text(json.dumps({
                    "passed": ok, "connectivity_preserved": ok, "seeds_checked": 3,
                }))
                return ProcessResult(0 if ok else 1, "controlled sanity")

            check = run_sanity(driver.assets, SanityCandidate(script, gds), material / "sanity",
                               run=controlled)
            checks.append(check)
            if fault != "no_sanity_charge":
                sanity.complete()
            report = self._report(candidate.draft.objects)
            from rsi_eda.runtime.binding import MarkerFact
            checked = super().check(candidate)
            if fault == "wrong_parent_facts":
                checked = replace(checked, parent_facts=(MarkerFact("S.1", "other", 1),))
            if fault == "wrong_candidate_facts":
                checked = replace(checked, parent_facts=(MarkerFact("S.1", "B@117", 2),),
                                  candidate_facts=(MarkerFact("S.1", "B@117", 1),))
            return replace(checked,
                           verification_id="other" if fault == "wrong_verification" else report.verification_id,
                           candidate_digest=digest(b"other" if fault == "wrong_candidate" else b"updated"),
                           report_sha256=digest(b"other" if fault == "wrong_report" else b""),
                           deck_sha256=PROFILE.physical.deck)

        def read_back(self, candidate: Candidate, verification: Verification) -> Opening:
            now = super().read_back(candidate, verification)
            return replace(now, parent=Parent(digest(b"updated"), self.objects))

        def deliver(self, parent: Parent, report: InitialReport, out: Path) -> Delivered:
            out.mkdir(exist_ok=True, parents=True)
            (out / "final.gds").write_bytes(b"updated")
            return Delivered(status="DELIVERED", digest=parent.digest,
                             report_sha256=report.report_sha256)

    def exported(result: RepairResult) -> ReportExport:
        work = result.archive.parent
        report = work / "verified.json"
        report.write_bytes(b"0")
        physical, sanity = scope.frozen.profile.physical, checks[0]
        parent = {"parent": digest(b"different"), "missing_parent": ""}.get(fault, DATA.gds)
        binding = BindingBundle(
            result.trace.report.verification_id, work / "final.gds", result.parent_digest,
            report, digest(b"0"), digest(b"script"), physical.deck, physical.parser,
            digest(b""), sanity.json_sha256, sanity.log_sha256, parent_digest=parent,
            script_path=None if fault == "missing_script" else script,
            raw_report_path=None if fault == "missing_raw" else raw,
            sanity_json_path=None if fault == "missing_sanity" else material / "sanity/sanity.json")
        return ReportExport(binding.verification_id, binding.gds_sha256, b"",
                            binding.official_report_sha256, b"0", binding, sanity)

    from rsi_eda.actor.request import Phase
    from rsi_eda.actor.session import ApiBudget, RecordedDecision

    class Submitter(Recorded):
        def __call__(self, visible_input: str, budget: ApiBudget, *,
                     phase: Phase = "act") -> RecordedDecision:
            if phase == "submit":
                if fault == "submit_input":
                    visible_input = "{}"
                if fault == "submit_history":
                    self.session._turns.clear()
            return super().__call__(visible_input, budget, phase=phase)

    separate = fault.startswith("submit_")
    actor = Submitter(_move("B", 4, "S.1@B@117", apply=not separate), '{"submit":true}')
    config = replace(driver, actor=lambda s: actor, backend=Cleared, official_report=exported)
    result = run_rsi_eda(scope, config, scope.memory.view_id, scope.memory.view_digest)
    assert result.cost.drc_completed == (1 if fault == "unsettled_drc" else 2)
    assert result.cost.attempts == 1
    if fault == "wrong_candidate_facts":
        assert result.reason == "G2 facts do not match the actual reports"
    if separate:
        assert result.cost.api == 2
    if fault in ("none", "submit_clean"):
        assert result.status == "improved" and len(result.accepted) == 1, result.reason
        assert result.cost.sanity == 1
        assert result.delivery and result.delivery.gds == digest(b"updated")
    else:
        assert result.status == "invalid" and result.delivery is None
        assert not (scope.output / "score").exists()


def test_positive_session_matches_the_registered_route(tmp_path: Path) -> None:
    scope, _, actor, _ = setup_rsi_eda(tmp_path)
    assert actor.session.frozen.route == scope.frozen.profile.route
    assert actor.session.frozen.digest == scope.frozen.profile.actor_frozen


@pytest.mark.parametrize("fault", ("route", "prompt", "parameters", "service"))
def test_actual_actor_drift_makes_no_calls(tmp_path: Path, fault: str) -> None:
    scope, driver, actor, _ = setup_rsi_eda(tmp_path)
    if fault == "service":
        driver = replace(driver, service="other")
    elif fault == "prompt":
        actor.session = Session(actor.session.service, "local", prompt="different")
    elif fault == "parameters":
        actor.session = Session(actor.session.service, "local", parameters={"effort": "other"})
    else:
        actor.session = Session(actor.session.service, "different")
    result = run_rsi_eda(scope, driver, scope.memory.view_id, scope.memory.view_digest)
    assert result.status == "invalid" and result.reason
    assert not actor.shown and not actor.session.history
    assert result.cost.api == 0 and not (scope.output / "score").exists()


@pytest.mark.parametrize("call", (1, 2, 3))
@pytest.mark.parametrize("change", ("bundle", "version", "text", "unit"))
def test_every_rsi_eda_opening_checks_the_actual_rule_content(tmp_path: Path, call: int, change: str) -> None:
    from rsi_eda.tools.rules import RuleEntry

    scope, driver, actor, _ = setup_rsi_eda(tmp_path)
    seen: list[Opening] = []

    class Drift(Unchanged):
        def opening(self) -> Opening:
            now = super().opening()
            seen.append(now)
            if len(seen) != call:
                return now
            rules = now.rules
            if change == "bundle":
                rules = replace(rules, bundle_sha256="e" * 64)
            elif change == "version":
                rules = replace(rules, version="v2")
            else:
                old = rules.entries["S.1"]
                entry = RuleEntry("new" if change == "text" else old.text,
                                  "nm" if change == "unit" else old.unit)
                rules = replace(rules, entries={"S.1": entry})
            return replace(now, rules=rules)

    result = run_rsi_eda(scope, replace(driver, backend=lambda budget: Drift()),
                   scope.memory.view_id, scope.memory.view_digest)
    assert len(seen) >= call
    assert result.status == "invalid" and not actor.shown
    assert result.cost.api == 0 and result.cost.drc == 1 and result.cost.drc_completed == 1


@pytest.mark.parametrize("error", (IndexError, OverflowError, LookupError, ArithmeticError))
def test_rsi_eda_export_failure_preserves_actual_usage(tmp_path: Path, error: type[Exception]) -> None:
    scope, driver, actor, _ = setup_rsi_eda(tmp_path)

    def fail(result: RepairResult) -> ReportExport:
        raise error("no export")

    run = run_rsi_eda(scope, replace(driver, official_report=fail), scope.memory.view_id,
                scope.memory.view_digest)
    assert run.status == "invalid" and run.reason == "no export"
    assert run.cost.api == len(actor.shown) == 1 and run.cost.seconds >= 1
    assert run.cost.drc == run.cost.drc_started == run.cost.drc_completed == 1
    assert run.service == driver.service and not run.delivery


@pytest.mark.parametrize("target", ("handoff.json", "repair/repair-record.json", "repair/guidance.json", "accepted.json"))
def test_score_callback_cannot_replace_sealed_handoff(tmp_path: Path, target: str) -> None:
    scope, driver, actor, _ = setup_rsi_eda(tmp_path)
    path = scope.output / "case" / target
    original: list[str] = []

    def swap(command: tuple[str, ...]) -> ScoreProcess:
        outcome = score(command)
        original.append(file_digest(path))
        path.write_bytes(path.read_bytes() + b" ")
        return outcome

    run = run_rsi_eda(scope, replace(driver, score_runner=swap), scope.memory.view_id,
                scope.memory.view_digest)
    assert original and original[0] != file_digest(path)
    assert run.status == "invalid" and run.cost.api == len(actor.shown) == 1
    assert run.service == driver.service and run.cost.drc_completed == 1
    assert (scope.output / "score/official_score.json").is_file()
    sealed = json.loads((scope.root / "rsi-eda-handoff.json").read_bytes())
    assert sealed["files"][str(path)] == original[0]


def test_actor_factory_cannot_redirect_launch_into_input_store(tmp_path: Path) -> None:
    scope, driver, actor, _ = setup_rsi_eda(tmp_path)
    source = driver.guidance.store.root
    before = set(source.rglob("*"))

    def redirect(s: RunScope) -> Recorded:
        s.root.rename(tmp_path / "old-session")
        s.root.symlink_to(source, target_is_directory=True)
        return actor

    result = run_rsi_eda(scope, replace(driver, actor=redirect), scope.memory.view_id,
                   scope.memory.view_digest)
    assert result.status == "invalid" and not actor.shown
    assert set(source.rglob("*")) == before
    assert result.cost == Resources()


def test_scoring_cannot_redirect_followup_writes_to_memory(tmp_path: Path) -> None:
    scope, driver, _, _ = setup_rsi_eda(tmp_path)
    source = driver.guidance.store.root
    before = set(source.rglob("*"))

    def redirect(command: tuple[str, ...]) -> ScoreProcess:
        result = score(command)
        folder = scope.output / "score"
        folder.rename(tmp_path / "score-output")
        folder.symlink_to(source, target_is_directory=True)
        return result

    run = run_rsi_eda(scope, replace(driver, score_runner=redirect), scope.memory.view_id,
                scope.memory.view_digest)
    assert run.status == "invalid" and run.cost.api == 1
    assert set(source.rglob("*")) == before


def test_backend_cannot_switch_sessions_before_first_request(tmp_path: Path) -> None:
    scope, driver, actor, _ = setup_rsi_eda(tmp_path)

    def switch(budget: RepairBudget) -> Unchanged:
        actor.session = Session(actor.session.service, "local", parameters={"service": "changed"})
        return Unchanged()

    run = run_rsi_eda(scope, replace(driver, backend=switch), scope.memory.view_id,
                scope.memory.view_digest)
    assert run.status == "invalid" and run.cost.drc == 1
    assert run.cost.api == 0 and not actor.shown


@pytest.mark.parametrize("target", ("result.json", "score/score_audit.json", "score/result.json",
                                   "score/score.log", "frozen.json"))
def test_delivery_rejects_post_score_metadata_changes(tmp_path: Path, target: str) -> None:
    scope, driver, _, _ = setup_rsi_eda(tmp_path)
    run = run_rsi_eda(scope, driver, scope.memory.view_id, scope.memory.view_digest)
    assert run.delivery
    path = scope.output / target
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        run.delivery.verify(scope)


def test_registered_prompt_must_match_the_live_actor_before_charging(tmp_path: Path) -> None:
    scope, driver, actor, _ = setup_rsi_eda(tmp_path)
    plan = frozen(tmp_path, replace(scope.frozen.profile, prompt="0" * 64))
    scope = isolate_arm(plan, scope.pair.pair_id, SYSTEM_NAME, scope.arm.arm, 1)
    run = run_rsi_eda(scope, driver, scope.memory.view_id, scope.memory.view_digest)
    assert run.status == "invalid" and run.cost == Resources()
    assert not actor.shown and not scope.output.exists()


def test_scoring_cannot_replace_the_bound_view(tmp_path: Path) -> None:
    scope, driver, actor, path = setup_rsi_eda(tmp_path)

    def replace_during_score(command: tuple[str, ...]) -> ScoreProcess:
        path.write_bytes(b"{}")
        return score(command)

    run = run_rsi_eda(scope, replace(driver, score_runner=replace_during_score),
                      scope.memory.view_id, scope.memory.view_digest)
    assert run.status == "invalid" and run.delivery is None
    assert run.cost.api == len(actor.shown) == run.cost.drc == 1


@pytest.mark.parametrize("asset", sorted(MATERIAL))
@pytest.mark.parametrize("where", ("disk", "calibration"))
def test_all_physical_materials_match_the_calibration_before_launch(
    tmp_path: Path, asset: str, where: str
) -> None:
    scope, driver, actor, _ = setup_rsi_eda(tmp_path)
    if where == "disk":
        driver.assets.entries[asset].path.write_bytes(b"drift")
    else:
        cal = replace(driver.calibration, dependencies={**driver.calibration.dependencies, asset: "0" * 64})
        driver = replace(driver, calibration=cal)
    run = run_rsi_eda(scope, driver, scope.memory.view_id, scope.memory.view_digest)
    assert run.status == "invalid" and run.cost == Resources()
    assert not actor.shown and not scope.output.exists()


@pytest.mark.parametrize("fault", ("initial", "freeze", "deadline"))
def test_export_cannot_rebind_start_or_overrun_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from rsi_eda.evaluation import native_rsi_eda

    scope, driver, actor, _ = setup_rsi_eda(tmp_path)
    now = [0.0]
    monkeypatch.setattr(native_rsi_eda, "monotonic", lambda: now[0])

    def export(result: RepairResult) -> ReportExport:
        actual = driver.official_report(result)
        if fault == "initial":
            return replace(actual, official=b"changed", official_digest=digest(b"changed"))
        if fault == "freeze":
            (scope.output / "frozen.json").write_bytes(b"{}")
        if fault == "deadline":
            now[0] += scope.budget.seconds + 1
        return actual

    run = run_rsi_eda(scope, replace(driver, official_report=export),
                      scope.memory.view_id, scope.memory.view_digest)
    assert run.status == "invalid" and run.cost.api == len(actor.shown) == run.cost.drc == 1
    assert not (scope.output / "score").exists()
    if fault == "deadline":
        assert run.cost.seconds == scope.budget.seconds + 1


def test_a_decision_charged_to_a_foreign_ledger_is_invalid(tmp_path: Path) -> None:
    from rsi_eda.actor.request import Phase
    from rsi_eda.actor.session import ApiBudget, RecordedDecision
    from rsi_eda.runtime.budget import Ledger

    scope, driver, _, _ = setup_rsi_eda(tmp_path)
    other = Ledger("other", {"api": 1})

    class Foreign(Recorded):
        def __call__(self, visible_input: str, budget: ApiBudget, *,
                     phase: Phase = "act") -> RecordedDecision:
            return super().__call__(visible_input, replace(budget, ledger=other), phase=phase)

    actor = Foreign(_stop("foreign"))
    run = run_rsi_eda(scope, replace(driver, actor=lambda _: actor),
                      scope.memory.view_id, scope.memory.view_digest)
    assert other.balance("api").completed == 1 and run.cost.api == 0
    assert run.status == "invalid" and not (scope.output / "score").exists()


@pytest.mark.parametrize("fault", ("act_input", "response", "hidden_session", "hidden_failure", "decision"))
def test_actor_request_and_reply_must_match_the_bound_session(tmp_path: Path, fault: str) -> None:
    from rsi_eda.actor.request import Phase
    from rsi_eda.actor.session import ApiBudget, RecordedDecision

    scope, driver, _, _ = setup_rsi_eda(tmp_path)

    class Swapped(Recorded):
        def __call__(self, visible_input: str, budget: ApiBudget, *,
                     phase: Phase = "act") -> RecordedDecision:
            if fault == "hidden_failure":
                return Recorded()(visible_input, budget, phase=phase)
            if fault == "hidden_session":
                return Recorded(_stop("done"))(visible_input, budget, phase=phase)
            shown = "{}" if fault == "act_input" else visible_input
            result = super().__call__(shown, budget, phase=phase)
            if fault == "decision":
                from rsi_eda.actor.request import decode
                return replace(result, decision=decode(None, phase))
            return replace(result, response=_stop("other")) if fault == "response" else result

    actor = Swapped(_stop("done"))
    run = run_rsi_eda(scope, replace(driver, actor=lambda s: actor),
                      scope.memory.view_id, scope.memory.view_digest)
    assert run.cost.api == run.cost.drc_completed == 1
    assert run.status == "invalid" and run.delivery is None
    assert not (scope.output / "score").exists()


@pytest.mark.parametrize("fault", ("denied", "expired", "timeout", "raw", "usage", "ordinary", "actual_timeout"))
def test_unanswered_decision_matches_actual_failure(tmp_path: Path, fault: str) -> None:
    from collections.abc import Callable
    from rsi_eda.actor.request import Phase
    from rsi_eda.actor.session import Answer, ApiBudget, RecordedDecision, Request

    class Broken:
        def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
            if fault in ("denied", "raw", "usage"):
                raise RuntimeError("failed to start")

            def waiting() -> Answer:
                if fault == "actual_timeout":
                    raise TimeoutError("no reply")
                raise RuntimeError("service failed")

            return waiting

    class Adapter(Recorded):
        def __call__(self, visible_input: str, budget: ApiBudget, *,
                     phase: Phase = "act") -> RecordedDecision:
            answer = super().__call__(visible_input, budget, phase=phase)
            if fault == "raw":
                return replace(answer, response=_stop("other"))
            if fault == "usage":
                return replace(answer, usage={"input": 37})
            if fault == "denied":
                return replace(answer, outcome="NOT_BOOKED")
            if fault == "expired":
                return replace(answer, outcome="EXPIRED")
            if fault == "timeout":
                return replace(answer, outcome="TIMED_OUT")
            return answer

    scope, driver, _, _ = setup_rsi_eda(tmp_path)
    actor = Adapter()
    actor.session = Session(Broken(), "local")
    run = run_rsi_eda(scope, replace(driver, actor=lambda s: actor),
                      scope.memory.view_id, scope.memory.view_digest)
    assert run.cost.api == run.cost.drc_completed == 1
    if fault in ("ordinary", "actual_timeout"):
        assert run.status == "model_failed" and run.delivery
    else:
        assert run.status == "invalid" and run.delivery is None
        assert not (scope.output / "score").exists()


@pytest.mark.parametrize("advance, expected", ((2, "TIMED_OUT"), (6, "EXPIRED")))
def test_rsi_eda_request_and_task_timeouts(
    tmp_path: Path, advance: int, expected: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Callable
    from collections.abc import Mapping
    from rsi_eda.actor.session import Answer, Request
    from rsi_eda.runtime.budget import Ledger, Resource

    now = 0

    class Slow:
        def start(self, request: Request, timeout: float | None) -> Callable[[], Answer]:
            def waiting() -> Answer:
                nonlocal now
                now += advance
                return Answer(raw=_stop("late"))

            return waiting

    def timed(name: str, limits: Mapping[Resource, int], *, seconds: float,
              api_timeout: float | None) -> Ledger:
        return Ledger(name, limits, seconds=5, api_timeout=1, clock=lambda: now)

    scope, driver, actor, _ = setup_rsi_eda(tmp_path)
    actor.session = Session(Slow(), "local")
    monkeypatch.setattr("rsi_eda.evaluation.native_rsi_eda.Ledger", timed)
    run = run_rsi_eda(scope, driver, scope.memory.view_id, scope.memory.view_digest)
    assert run.status == ("budget_exhausted" if expected == "EXPIRED" else "model_failed")
    assert run.cost.api == run.cost.drc_completed == 1
    assert run.delivery and not actor.session.history
    record = json.loads((scope.output / "case/repair/repair-record.json").read_bytes())
    reply, = (e for e in record["events"] if e["kind"] == "ask")
    assert reply["outcome"] == expected


def test_failed_session_cannot_be_reused_as_fresh(tmp_path: Path) -> None:
    from rsi_eda.actor.session import ApiBudget

    scope, driver, _, _ = setup_rsi_eda(tmp_path)
    actor = Recorded()
    previous = _budget()
    failure = actor("{}", ApiBudget(previous.ledger, previous.charge))
    assert failure.outcome == "FAILED" and actor.session.last_decision is failure
    assert not actor.session.history and not actor.session.recording
    run = run_rsi_eda(scope, replace(driver, actor=lambda s: actor),
                      scope.memory.view_id, scope.memory.view_digest)
    assert run.status == "invalid" and run.cost == Resources()
    assert not scope.output.exists() and actor.shown == ["{}"]


@pytest.mark.parametrize("second", ("answered", "failed"))
def test_one_actor_invocation_cannot_hide_a_second_booking(tmp_path: Path, second: str) -> None:
    from rsi_eda.actor.request import Phase
    from rsi_eda.actor.session import ApiBudget, RecordedDecision

    class Twice(Recorded):
        def __call__(self, visible_input: str, budget: ApiBudget, *,
                     phase: Phase = "act") -> RecordedDecision:
            other = self if second == "failed" else Recorded()
            first = Recorded.__call__(other, visible_input, budget, phase=phase)
            assert first.outcome == "FAILED"
            return super().__call__(visible_input, budget, phase=phase)

    scope, driver, _, _ = setup_rsi_eda(tmp_path)
    actor = Twice(_stop("done")) if second == "answered" else Twice()
    run = run_rsi_eda(scope, replace(driver, actor=lambda s: actor),
                      scope.memory.view_id, scope.memory.view_digest)
    assert run.cost.api == 2 and run.cost.drc_completed == 1
    assert run.status == "invalid" and run.delivery is None
    assert not (scope.output / "score").exists()


def test_backend_cannot_book_an_unreported_model_call(tmp_path: Path) -> None:
    from rsi_eda.actor.session import ApiBudget
    from rsi_eda.repair.diagnose import RepairBudget

    scope, driver, _, _ = setup_rsi_eda(tmp_path)

    def backend(budget: RepairBudget) -> Unchanged:
        request = replace(budget.charge, event_id="outside-actor", purpose="act")
        Recorded()("{}", ApiBudget(budget.ledger, request))
        return Unchanged()

    run = run_rsi_eda(scope, replace(driver, backend=backend),
                      scope.memory.view_id, scope.memory.view_digest)
    assert run.cost.api == 2 and run.cost.drc_completed == 1
    assert run.status == "invalid" and run.delivery is None
    assert not (scope.output / "score").exists()


@pytest.mark.parametrize("stage,resource", (
    ("export", "measure"), ("score", "api"), ("score", "measure"), ("score", "drc"),
))
def test_repair_funding_closes_before_export_and_score(
    tmp_path: Path, stage: str, resource: str,
) -> None:
    from rsi_eda.actor.session import ApiBudget
    from rsi_eda.repair.diagnose import RepairBudget
    from rsi_eda.runtime.budget import BudgetExhausted, reserve

    scope, driver, _, _ = setup_rsi_eda(tmp_path)
    retained: list[RepairBudget] = []
    outcomes: list[str] = []

    def backend(budget: RepairBudget) -> Unchanged:
        retained.append(budget)
        return Unchanged()

    def extra() -> None:
        budget, = retained
        if resource == "api":
            reply = Recorded()("{}", ApiBudget(budget.ledger, replace(
                budget.charge, event_id="late", purpose="act")))
            outcomes.append(reply.outcome)
            return
        charge = replace(budget.charge, event_id="late",
                         resource="measure" if resource == "measure" else "drc")
        try:
            permit = reserve(budget.ledger, charge)
        except BudgetExhausted:
            outcomes.append("NOT_BOOKED")
        else:
            permit.start(lambda _: outcomes.append("LAUNCHED"))
            permit.complete()

    def export(result: RepairResult) -> ReportExport:
        if stage == "export":
            extra()
        return driver.official_report(result)

    def scoring(command: tuple[str, ...]) -> ScoreProcess:
        if stage == "score":
            extra()
        return driver.score_runner(command)

    configured = replace(driver, backend=backend, official_report=export, score_runner=scoring)
    result = run_rsi_eda(scope, configured, scope.memory.view_id, scope.memory.view_digest)
    assert outcomes == ["NOT_BOOKED"]
    assert result.status == "invalid" and result.delivery is None
    assert result.cost.api == result.cost.drc == result.cost.drc_completed == 1
    assert result.cost.measure == 0
    if stage == "export":
        assert not (scope.output / "score").exists()


@pytest.mark.parametrize("stage", ("early", "failed", "reserved", "started"))
def test_unsealed_funding_cannot_escape_a_repair(tmp_path: Path, stage: str) -> None:
    from rsi_eda.repair.diagnose import RepairBudget
    from rsi_eda.runtime.budget import BudgetExhausted, Permit, reserve

    scope, driver, _, _ = setup_rsi_eda(tmp_path)
    held: list[RepairBudget] = []
    permits: list[Permit] = []

    def backend(budget: RepairBudget) -> Unchanged:
        held.append(budget)
        if stage == "failed":
            raise RuntimeError("backend unavailable")
        charge = replace(budget.charge, resource="measure", event_id="before-repair")
        permit = reserve(budget.ledger, charge)
        permits.append(permit)
        if stage != "reserved":
            permit.start(lambda _: None)
            if stage == "early":
                permit.complete()
        return Unchanged()

    result = run_rsi_eda(scope, replace(driver, backend=backend),
                         scope.memory.view_id, scope.memory.view_digest)
    assert result.status == "invalid" and result.delivery is None
    assert result.cost.measure == int(stage in ("early", "started"))
    assert result.cost.drc_completed == 1 and not (scope.output / "score").exists()
    budget, = held
    with pytest.raises(BudgetExhausted, match="closed"):
        reserve(budget.ledger, replace(budget.charge, resource="measure", event_id="later"))
    if stage == "reserved":
        with pytest.raises(BudgetExhausted, match="closed"):
            permits[0].start(lambda _: pytest.fail("unexpected launch"))
    if stage == "started":
        permits[0].complete()


def test_early_close_is_not_budget_exhaustion(tmp_path: Path) -> None:
    from rsi_eda.repair.diagnose import RepairBudget

    scope, driver, _, _ = setup_rsi_eda(tmp_path)

    def close_early(budget: RepairBudget) -> Unchanged:
        assert budget.ledger.balance("api").remaining > 0
        budget.ledger.close()
        return Unchanged()

    run = run_rsi_eda(scope, replace(driver, backend=close_early),
                      scope.memory.view_id, scope.memory.view_digest)
    assert run.cost.api == 0 and run.cost.drc_completed == 1
    assert run.status == "invalid" and run.delivery is None
    assert not (scope.output / "score").exists()


def expiring_actor(monkeypatch: pytest.MonkeyPatch) -> Recorded:
    """Let the first API reservation succeed and the task expire before launch."""
    from collections.abc import Iterator, Mapping
    from itertools import chain, repeat
    from rsi_eda.actor.request import Phase
    from rsi_eda.actor.session import ApiBudget, RecordedDecision
    from rsi_eda.runtime.budget import Ledger, Resource

    ticks: Iterator[float] = repeat(0.0)

    def timed(name: str, limits: Mapping[Resource, int], *, seconds: float,
              api_timeout: float | None) -> Ledger:
        return Ledger(name, limits, seconds=5, api_timeout=api_timeout,
                      clock=lambda: next(ticks))

    class Expiring(Recorded):
        def __call__(self, visible_input: str, budget: ApiBudget, *,
                     phase: Phase = "act") -> RecordedDecision:
            nonlocal ticks
            ticks = chain([0.0], repeat(6.0))
            return super().__call__(visible_input, budget, phase=phase)

    monkeypatch.setattr("rsi_eda.evaluation.native_rsi_eda.Ledger", timed)
    return Expiring(_stop("not called"))


@pytest.mark.parametrize("expires", (True, False))
def test_prelaunch_deadline_differs_from_a_failed_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expires: bool,
) -> None:
    scope, driver, _, _ = setup_rsi_eda(tmp_path)
    # An empty recording fails inside start, after the API slot has been charged.
    actor = expiring_actor(monkeypatch) if expires else Recorded()
    run = run_rsi_eda(scope, replace(driver, actor=lambda _: actor),
                      scope.memory.view_id, scope.memory.view_digest)
    answer = actor.session.last_decision
    assert answer and not actor.session.history and not actor.session.recording
    assert run.delivery and run.cost.drc_completed == 1
    record = json.loads((scope.output / "case/repair/repair-record.json").read_bytes())
    states = [e["state"] for e in record["events"] if e["kind"] == "spend" and e["resource"] == "api"]
    if expires:
        assert states == ["reserved", "cancelled"] and run.cost.api == 0
        assert answer.outcome == "NOT_STARTED" and run.status == "budget_exhausted"
    else:
        assert states == ["reserved", "charged", "not_started"] and run.cost.api == 1
        assert answer.outcome == "FAILED" and run.status == "model_failed"
