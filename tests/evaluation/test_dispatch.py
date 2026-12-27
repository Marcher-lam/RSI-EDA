from dataclasses import replace
from pathlib import Path

import pytest

from rsi_eda.evaluation.budgets import Resources
from rsi_eda.evaluation.dispatch import dispatch_pair
from rsi_eda.evaluation.isolation import RunScope
from rsi_eda.evaluation.manifest import FrozenPlan
from rsi_eda.evaluation.native_rsi_eda import ArmRun, RsiEdaDriver, run_rsi_eda

from .test_isolation import frozen
from .test_native_rsi_eda import Recorded, setup_rsi_eda
from .test_pair_plan import ORDER


def registered(root: Path) -> tuple[FrozenPlan, RsiEdaDriver]:
    scope, driver, _, _ = setup_rsi_eda(root / "source")
    profile = replace(scope.frozen.profile, memory=(scope.memory, scope.memory))
    return frozen(root / "dispatch", profile), driver


def repair(scope: RunScope, driver: RsiEdaDriver, reply: str = '{"stop":"done"}') -> ArmRun:
    driver = replace(driver, actor=lambda _: Recorded(reply))
    return run_rsi_eda(scope, driver, scope.memory.view_id, scope.memory.view_digest)


def test_eval_technical_retry(tmp_path: Path) -> None:
    plan, driver = registered(tmp_path)
    pair = plan.plan.pairs[0]
    seen: list[RunScope] = []
    fee = Resources(api=1, seconds=2, drc=1, drc_started=1)

    def execute(scope: RunScope) -> ArmRun:
        seen.append(scope)
        if len(seen) == 1:
            return ArmRun(scope, "infrastructure", ORDER.service, fee, "container unavailable")
        return repair(scope, driver)

    pair_runs = dispatch_pair(plan, pair.pair_id, execute, 1)
    assert [(s.index, s.technical_attempt) for s in seen] == [(0, 1), (0, 2), (1, 1)]
    assert len({s.session for s in seen}) == 3 and all(s.pair == pair for s in seen)
    assert seen[1].budget == seen[0].limit - fee and seen[2].budget == seen[2].limit
    first, retry, other = pair_runs.attempts
    assert first.status == "infrastructure" and first.retry and first.cost == fee
    assert retry.status == other.status == "unchanged" and not pair_runs.missing
    assert retry.cost and pair_runs.total(0) == fee + retry.cost
    for attempt in pair_runs.attempts:
        assert attempt.run and attempt.run.service == ORDER.service
        assert attempt.archive.is_file()
        attempt.verify()


def test_eval_no_best_of(tmp_path: Path) -> None:
    plan, driver = registered(tmp_path)
    for pair, expected in zip(plan.plan.pairs, ("unchanged", "program_failed"), strict=True):
        seen: list[int] = []

        def execute(scope: RunScope) -> ArmRun:
            seen.append(scope.index)
            if scope.index:
                return ArmRun(scope, "invalid", ORDER.service, Resources(seconds=4), "missing GDS")
            if expected == "program_failed":
                return repair(scope, driver, '{"program":"x = 1"}')
            return repair(scope, driver)

        result = dispatch_pair(plan, pair.pair_id, execute)
        assert tuple(seen) == pair.order
        assert {a.status for a in result.attempts} == {expected, "invalid"}
        assert result.total(1) == Resources(seconds=4)
        assert result.missing == ("paired_drs: missing GDS",)
        for attempt in result.attempts:
            assert not attempt.retry
            attempt.verify()


@pytest.mark.parametrize("fault", ["time", "api", "service", "decision", "report", "draft",
                                   "overrun", "completed", "unknown", "started", "relabel", "label", "suggestions"])
def test_paid_invalid_never_retries(tmp_path: Path, fault: str) -> None:
    plan, driver = registered(tmp_path)
    seen = []

    def execute(scope: RunScope) -> ArmRun:
        seen.append(scope.index)
        if fault == "unknown":
            scope.output.mkdir()
            (scope.output / "paid").write_bytes(b"evidence")
            raise RuntimeError("no receipt")
        if fault in ("draft", "overrun", "completed", "started"):
            fee = Resources(api=1)
            if fault == "draft":
                (scope.root / "drafts" / "program").write_text("answer")
            if fault == "overrun":
                fee = Resources(api=scope.budget.api + 1)
            if fault == "completed":
                fee = Resources(drc=1, drc_started=1, drc_completed=1)
            if fault == "started":
                fee = Resources(drc_started=1)
            return ArmRun(scope, "infrastructure", ORDER.service, fee, "fault")
        run = repair(scope, driver)
        assert run.delivery
        if fault == "time":
            return replace(run, cost=replace(run.cost, seconds=run.cost.seconds + 1))
        if fault == "api":
            return replace(run, cost=replace(run.cost, api=0))
        if fault == "service":
            return replace(run, service="drift")
        if fault == "label":
            return replace(run, status="model_failed")
        if fault == "suggestions":
            assert run.memory
            return replace(run, memory=(*run.memory[:2], "alien"))
        if fault == "decision":
            return replace(run, status="improved", accepted=("alien",))
        if fault == "relabel":
            return replace(run, status="infrastructure", delivery=None, reason="restart")
        (scope.output / "final.drc.json").write_bytes(b"other")
        return run

    pair = plan.plan.pairs[0]
    result = dispatch_pair(plan, pair.pair_id, execute)
    assert seen == [0, 1] and len(result.missing) == 2
    for a in result.attempts:
        assert a.status == "invalid" and not a.retry
        assert (a.cost is None) == (fault == "unknown")
        if fault == "unknown":
            assert result.total(a.scope.index) is None and a.files[0][0] == "paid"
        a.verify()


def test_drift_stops_subsequent_launch_and_keeps_charge(tmp_path: Path) -> None:
    plan, _ = registered(tmp_path)
    fee = Resources(api=1)

    def execute(scope: RunScope) -> ArmRun:
        (plan.registry.archive / plan.ref.key / "manifest.json").write_text("changed")
        return ArmRun(scope, "infrastructure", ORDER.service, fee, "fault")

    result = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    assert len(result.attempts) == 1 and len(result.missing) == 2
    assert result.total(0) == fee and result.total(1) is None
    assert result.attempts[0].archive.exists() and not result.attempts[0].retry


def test_retry_spend_is_cumulative_and_cannot_reopen(tmp_path: Path) -> None:
    plan, _ = registered(tmp_path)
    pair = plan.plan.pairs[0]
    seen = []

    def execute(scope: RunScope) -> ArmRun:
        seen.append(scope.index)
        fee = Resources(api=scope.limit.api - 1 if scope.index == 0 else scope.limit.api)
        return ArmRun(scope, "infrastructure", ORDER.service, fee, "offline")

    for value in (0, 2, True):
        with pytest.raises(ValueError):
            dispatch_pair(plan, pair.pair_id, execute, value)
    result = dispatch_pair(plan, pair.pair_id, execute)
    assert seen == [0, 0, 1]
    assert [a.status for a in result.attempts] == ["infrastructure", "invalid", "infrastructure"]
    first = result.attempts[0]
    assert first.cost and result.total(0) == first.cost + first.cost
    assert len(result.missing) == 2
    with pytest.raises(FileExistsError):
        dispatch_pair(plan, pair.pair_id, execute)
    assert seen == [0, 0, 1]
    first.archive.write_bytes(b"other")
    with pytest.raises(ValueError):
        first.verify()


def test_registration_pin_drift_preserves_unarchivable_charge(tmp_path: Path) -> None:
    plan, _ = registered(tmp_path)

    def execute(scope: RunScope) -> ArmRun:
        (plan.registry.pins / plan.ref.key).write_bytes(b"changed")
        return ArmRun(scope, "infrastructure", ORDER.service, Resources(seconds=2), "offline")

    result = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    assert len(result.attempts) == 1 and len(result.missing) == 2
    assert result.total(0) == Resources(seconds=2)
    attempt, = result.attempts
    assert attempt.status == "invalid" and not attempt.archive.exists()
    with pytest.raises(ValueError):
        attempt.verify()


@pytest.mark.parametrize("drift", ["api", "time", "foreign", "rewrite", "earlier_retry"])
def test_pair_reconciles_cost_and_prior_evidence(tmp_path: Path, drift: str) -> None:
    plan, driver = registered(tmp_path)
    first: list[ArmRun] = []

    def execute(scope: RunScope) -> ArmRun:
        if not first:
            if drift == "earlier_retry":
                outage = ArmRun(scope, "infrastructure", ORDER.service, Resources(seconds=1), "down")
                first.append(outage)
                return outage
            paid = repair(scope, driver)
            first.append(paid)
            if drift == "api":
                return replace(paid, cost=replace(paid.cost, api=0))
            if drift == "time":
                return replace(paid, cost=replace(paid.cost, seconds=8))
            return paid
        if drift == "foreign":
            return first[0]
        if drift == "rewrite":
            (first[0].scope.output / "final.drc.json").write_bytes(b"replacement")
        if drift == "earlier_retry" and scope.index:
            prior = first[0].scope
            (plan.registry.archive / plan.ref.key / "attempts" / prior.session).write_bytes(b"forged")
        return repair(scope, driver)

    result = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    assert len(result.missing) == 1
    if drift == "foreign":
        assert result.attempts[1].run is first[0]
        assert result.total(1) is None and result.total(0) == first[0].cost
    else:
        assert result.missing[0].startswith("continue_wide:")
        assert result.attempts[0].cost == first[0].cost
    if drift in ("api", "time"):
        a = result.attempts[0]
        assert a.status == "invalid" and a.run and a.run.cost != a.cost
        a.verify()


@pytest.mark.parametrize("fault", ["inner", "service_fee", "hidden_delivery", "late_answer",
                                   "late_handoff", "late_cache"])
def test_settlement_requires_local_proof_and_no_late_answers(tmp_path: Path, fault: str) -> None:
    plan, driver = registered(tmp_path)
    previous: list[ArmRun] = []

    def execute(scope: RunScope) -> ArmRun:
        if not previous:
            if fault.startswith("late"):
                outage = ArmRun(scope, "infrastructure", ORDER.service, Resources(seconds=1), "down")
                previous.append(outage)
                return outage
            original = repair(scope, driver)
            previous.append(original)
            if fault == "service_fee":
                return replace(original, service="drift", cost=Resources())
            if fault == "hidden_delivery":
                return replace(original, delivery=None, status="invalid", cost=Resources())
            return original
        first = previous[0]
        if fault == "inner":
            return replace(first, scope=scope)
        if scope.index and fault.startswith("late"):
            late = {"late_answer": "drafts/answer", "late_cache": "cache/model",
                    "late_handoff": "rsi-eda-handoff.json"}[fault]
            (first.scope.root / late).write_text("late output")
        return repair(scope, driver)

    result = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    assert len(result.missing) == 1
    if fault == "inner":
        assert result.total(1) is None and result.attempts[-1].run
        assert result.total(0) == previous[0].cost
    else:
        assert result.missing[0].startswith("continue_wide:")
        assert result.attempts[0].cost == previous[0].cost


def test_invalid_charge_does_not_hide_output_inventory(tmp_path: Path) -> None:
    plan, driver = registered(tmp_path)

    def execute(scope: RunScope) -> ArmRun:
        run = repair(scope, driver)
        (scope.output / "agent_meta.json").write_bytes(b"altered")
        return run

    result = dispatch_pair(plan, plan.plan.pairs[0].pair_id, execute)
    for attempt in result.attempts:
        assert attempt.status == "invalid" and attempt.cost is None
        assert attempt.run and attempt.run.cost.api == 1
        assert "agent_meta.json" in dict(attempt.files)
        attempt.verify()


@pytest.mark.parametrize("mislabel", (False, True))
def test_dispatch_rechecks_expiry_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mislabel: bool,
) -> None:
    from .test_native_rsi_eda import expiring_actor

    plan, driver = registered(tmp_path)
    pair = plan.plan.pairs[0]

    def execute(scope: RunScope) -> ArmRun:
        with monkeypatch.context() as clock:
            actor = expiring_actor(clock) if scope.index == 0 else Recorded()
            run = run_rsi_eda(scope, replace(driver, actor=lambda _: actor),
                              scope.memory.view_id, scope.memory.view_digest)
        if scope.index == 0 and mislabel:
            return replace(run, status="model_failed")
        return run

    result = dispatch_pair(plan, pair.pair_id, execute, 1)
    assert len(result.attempts) == 2
    expired, failed = sorted(result.attempts, key=lambda a: a.scope.index)
    assert expired.cost and expired.cost.api == 0
    assert failed.cost and failed.cost.api == 1
    assert failed.status == "model_failed"
    assert expired.status == ("invalid" if mislabel else "budget_exhausted")
    assert len(result.missing) == int(mislabel)
    for attempt in result.attempts:
        assert not attempt.retry and attempt.run and attempt.run.delivery
        attempt.verify()
