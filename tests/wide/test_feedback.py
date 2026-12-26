from pathlib import Path

import pytest

from rsi_eda.wide.coverage import summarize_batch
from rsi_eda.wide.feedback import Claim, Policy, route_feedback
from .test_admission import cases
from .test_coverage import archived, stage


@pytest.mark.parametrize("rule", ["other", "LOCAL.S.1"])
def test_wide_interaction_trace(tmp_path: Path, rule: str) -> None:
    plan, _, _ = cases(tmp_path)
    first, second = plan.selected
    a, b = first.seed.task_id, second.seed.task_id
    target = dict(rule=first.cell.rule, key="old")
    verdict = dict(decision="REJECTED", reason="new_location", target_status=[[target, 0]],
                   delta=dict(removed=[dict(target, count=1)],
                              added=[dict(rule=rule, key="far", count=2)]))
    one = archived(tmp_path, plan, 0, (stage(a, 0),), status="REJECTED", verdict=verdict,
                   action=dict(role="edge", kind="translate_x", delta=3, number=1, parent="base"))
    two = archived(tmp_path, plan, 1, (stage(b, 0),))
    report = summarize_batch(plan, (one, two))
    claims = (Claim("safe", first.cell.cell_id, "translate_x", rule),)
    outcome = route_feedback(report, claims, Policy(1, 2))
    change, = outcome.interactions
    assert change.task == a and change.target.key == "old"
    assert (change.action.delta, change.added.key, change.added.rule, change.count) == (3, "far", rule, 2)
    assert change.novel and outcome.disputes == (("safe", a),)
    assert outcome.totals == ((change.key, 2),)
    repeated = route_feedback(report, claims, Policy(1, 2, outcome.totals))
    assert not repeated.interactions[0].novel and repeated.totals == ((change.key, 4),)


def test_wide_technical_route(tmp_path: Path) -> None:
    from dataclasses import replace

    plan, _, _ = cases(tmp_path)
    x, y = plan.selected
    z = replace(y, seed=replace(y.seed, task_id="w-000003"))
    plan = replace(plan, selected=(x, y, z))
    a, b, c = (p.seed.task_id for p in plan.selected)
    rows = (archived(tmp_path, plan, 0, (stage(a, 0, "REJECTED", reason="missing_marker"),),
                     status="NOT_ADMITTED"),
            archived(tmp_path, plan, 1, (stage(b, 0),), status="REJECTED",
                     verdict=dict(decision="REJECTED", reason="target_retained")),
            archived(tmp_path, plan, 2, (stage(c, 0, "UNVERIFIED", reason="timeout"),),
                     status="NOT_ADMITTED"))
    q = route_feedback(summarize_batch(plan, rows), (), Policy(1, 2))
    assert [(s.task, s.queue) for s in q.signals] == [(a, "construction"), (b, "conditions"), (c, "technical")]
    assert q.signals[-1].reason == "timeout" and q.signals[-1].cost.initial == 1
    assert not q.interactions and not q.disputes
    assert q.need_families == (x.cell.cell_id,) and not q.transfer


def test_transfer_uses_registered_threshold(tmp_path: Path) -> None:
    from dataclasses import replace

    plan, _, _ = cases(tmp_path)
    a, b = plan.selected
    plan = replace(plan, selected=(a, replace(b, cell=a.cell)))
    rows = tuple(archived(tmp_path, plan, i, (stage(p.seed.task_id, 0),), family=str(i),
                          status="SIMULATED_PASS", verdict=dict(task_complete=True))
                 for i, p in enumerate(plan.selected))
    report = summarize_batch(plan, rows)
    assert route_feedback(report, (), Policy(2, 2)).transfer == (a.cell.cell_id,)
    assert not route_feedback(report, (), Policy(2, 3)).transfer


def test_timeout_after_worker_started(tmp_path: Path) -> None:
    from dataclasses import asdict

    plan, _, _ = cases(tmp_path)
    a, b = (p.seed.task_id for p in plan.selected)
    s = stage(a, 0)
    initial, = s.charges
    events = [dict(state="charged", request=asdict(initial))]
    for resource in ("program", "measure", "preview", "sanity"):
        events.append(dict(state="charged", request=dict(asdict(initial), resource=resource,
                                                         event_id=resource, purpose="worker")))
    row = archived(tmp_path, plan, 0, (s,), status="UNVERIFIED", decision={"reason": "timeout"}, events=events,
                   spent=dict(program=1, measure=1, preview=1, drc=1, sanity=1))
    second = archived(tmp_path, plan, 1, (stage(b, 0),))
    report = summarize_batch(plan, (row, second))
    signal, = route_feedback(report, (), Policy(1, 2)).signals
    assert signal.queue == "technical" and signal.reason == "timeout"
    assert dict(signal.worker_spent) == dict(program=1, measure=1, preview=1, drc=0, sanity=1)


def test_one_addition_for_two_removed_targets(tmp_path: Path) -> None:
    plan, _, _ = cases(tmp_path)
    a, b = (p.seed.task_id for p in plan.selected)
    targets = [dict(rule="R", key=k) for k in ["left", "right"]]
    verdict = dict(decision="REJECTED", reason="new_location", target_status=[[t, 0] for t in targets],
                   delta=dict(removed=[dict(t, count=1) for t in targets],
                              added=[dict(rule="S", key="far", count=1)]))
    one = archived(tmp_path, plan, 0, (stage(a, 0),), status="REJECTED", verdict=verdict,
                   action=dict(role="edge", kind="translate_x", delta=3, number=1, parent="base"))
    two = archived(tmp_path, plan, 1, (stage(b, 0),))
    q = route_feedback(summarize_batch(plan, (one, two)), (), Policy(1, 2))
    assert sum(n for _, n in q.totals) == 1
    assert {s.target.key for s in q.interactions} == {"left", "right"}


def test_skipped_cell_keeps_independent_families(tmp_path: Path) -> None:
    from dataclasses import replace
    from rsi_eda.wide.allocation import plan_batch
    from rsi_eda.wide.explore import CellProposals

    first, _, _ = cases(tmp_path)
    a, b = (p.seed.task_id for p in first.selected)
    rows = (archived(tmp_path / "one", first, 0, (stage(a, 0),)),
            archived(tmp_path / "one", first, 1, (stage(b, 0, "REJECTED"),), status="NOT_ADMITTED"))
    original = summarize_batch(first, rows)
    covered, pending = (p.cell for p in first.selected)
    counts = tuple((c.cell, len(c.families)) for c in original.cells)
    assert route_feedback(original, (), Policy(1, 2)).need_families == (pending.cell_id,)
    second = plan_batch(replace(first.previous, independent=counts),
                        CellProposals((covered, pending), (), first.archive),
                        replace(first.policy, batch_id="next"), first.remaining)
    other, = second.selected
    assert other.cell == pending
    new = archived(tmp_path / "two", second, 0, (stage(other.seed.task_id, 0),), family="second")
    report = summarize_batch(second, (new,))
    assert not report.cells[0].families
    assert route_feedback(report, (), Policy(1, 2)).need_families == ()


def test_accumulated_families_use_union(tmp_path: Path) -> None:
    from dataclasses import replace

    first, _, _ = cases(tmp_path)
    a, b = (p.cell.cell_id for p in first.selected)
    plan = replace(first, previous=replace(first.previous, independent=((a, 1), (b, 1))))
    rows = tuple(archived(tmp_path, plan, i, (stage(p.seed.task_id, 0),), family="same")
                 for i, p in enumerate(plan.selected))
    report = summarize_batch(plan, rows)
    history = ((a, ("same",)), (b, ("diff",)))
    assert route_feedback(report, (), Policy(2, 2, prior_families=history)).need_families == (a,)
    with pytest.raises(ValueError, match="famil"):
        route_feedback(report, (), Policy(2, 2))
    with pytest.raises(ValueError, match="famil"):
        route_feedback(report, (), Policy(2, 2, prior_families=((a, ("same", "same")),)))
