from dataclasses import replace
from pathlib import Path

import pytest

from rsi_eda.core.geometry import Rect
from rsi_eda.gates.pair_checks import Endpoint
from rsi_eda.runtime.budget import Ledger
from rsi_eda.wide.admission import Slot, admit_slot
from rsi_eda.wide.allocation import BatchPlan, Demand, Funds, Policy, Previous, plan_batch
from rsi_eda.wide.catalog import Domain, register_template
from rsi_eda.wide.explore import Cell, CellProposals
from rsi_eda.wide.partition import Registry
from .test_mechanism import fixture as flat
from .test_transfer import fixture as hierarchy


def cases(out: Path) -> tuple[BatchPlan, Slot, Slot]:
    a, b = flat(out / "first"), hierarchy(out / "second")
    rule = a.rule.name
    x = Cell(rule, "spacing", "translate")
    y = Cell(rule, "spacing", "shared")
    budget = Funds(2, 1, 2, 1, 1, 1)
    policy = Policy("batch", 19, "wide-v1", 2, 1, 2, (("gap", 2),), (
        Demand(x, "mechanism", "gap", 1, 1, budget),
        Demand(y, "transfer", "gap", 1, 1, budget),
    ))
    previous = Previous((), (), (), "commit", "a" * 64)
    plan = plan_batch(previous, CellProposals((x, y), (), "b" * 64), policy, budget + budget)
    registry = Registry(a.registry.grid, "v1", 1, (a.template.source, b.template.source))
    a = replace(a, seeds=plan.seeds, registry=registry)
    b = replace(b, seeds=plan.seeds, registry=registry)
    spec = replace(b.template.spec, domains=(Domain("dx", -10, -4),))
    b = replace(b, template=register_template(spec, b.template.source, b.permissions))
    bounds = Rect(-20, -20, 120, 100)
    return plan, Slot(plan.selected[0], a, bounds, 10, (
        Endpoint("left", 1, 1), Endpoint("left", 2, 2),
        Endpoint("right", 26, 1), Endpoint("right", 27, 1),
    ), (("via", ((20, 0),)),)), Slot(plan.selected[1], b, bounds, 10, (
        Endpoint("i0001_pad", 34, 6), Endpoint("i0002_pad", 96, 34), Endpoint("wall", 2, 2),
    ))


def test_wide_sibling_revision(tmp_path: Path) -> None:
    plan, a, b = cases(tmp_path)
    ledger = Ledger("batch", {"drc": 5}, seconds=30)
    first = admit_slot(a, (), plan, ledger)
    assert first.result.status == "ADMITTED" and len(first.steps) == 1
    assert first.ready
    original = first.ready.parent.report
    saved = (original.gds.read_bytes(), original.report.read_bytes(), ledger.events)
    second = admit_slot(b, (first,), plan, ledger)
    assert second.result.status == "ADMITTED" and second.ready
    start, fixed = second.steps
    assert start.result.status == "REJECTED" and "missing_marker" in start.result.reason
    assert (start.revision, fixed.revision, fixed.parent_revision) == (0, 1, 0)
    assert start.parameters == (("dx", -6),) and fixed.parameters == (("dx", -9),)
    assert fixed.input_digest != start.input_digest and fixed.previous_failure == start.result.reason
    assert first.ready.parent.report == original
    assert saved == (original.gds.read_bytes(), original.report.read_bytes(),
                     tuple(e for e in ledger.events if e.request.task_id == "w-000001"))
    assert ledger.balance("drc").charged == 5
    assert [s.cost for s in second.steps] == [Funds(1, 1, 1), Funds(1, 0, 1)]
    for changed in (replace(b, bounds=Rect(0, 0, 1, 1)), replace(b, max_delta=99),
                    replace(b, binding=replace(b.binding, goal=replace(b.binding.goal, roles=("x",)))),
                    replace(b, binding=replace(b.binding, goal=replace(b.binding.goal,
                                                                       window=Rect(0, 0, 2, 2))))):
        with pytest.raises(ValueError, match="frozen"):
            admit_slot(changed, (first, second), plan, ledger)


def test_wide_retry_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, a, _ = cases(tmp_path)
    a = replace(a, technical_retries=1)
    ledger = Ledger("batch", {"drc": 3}, seconds=30)
    is_file = Path.is_file

    def absent(path: Path) -> bool:
        if path.name == "report.json" and "attempt-0" in path.parts:
            return False
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", absent)
    stopped = admit_slot(a, (), plan, ledger)
    assert stopped.result.status == "UNVERIFIED" and not stopped.ready
    assert len(stopped.steps) == 1 and ledger.balance("drc").charged == 2
    recovered = admit_slot(a, (stopped,), plan, ledger)
    assert recovered.result.status == "ADMITTED" and recovered.ready
    first, retry = recovered.steps
    assert first.revision == retry.revision == 0
    assert retry.attempt_id == 1 and retry.input_digest == first.input_digest
    assert retry.result.gds_sha256 == first.result.gds_sha256
    assert retry.cost == Funds(initial=1) and ledger.balance("drc").charged == 3
    again = replace(a.binding, cache=recovered.ready.sample.baseline, out=tmp_path / "duplicate")
    duplicate = admit_slot(replace(a, binding=again), (), plan, ledger)
    assert duplicate.result.status == "REJECTED" and duplicate.result.reason == "duplicate"
    assert duplicate.steps[0].cost == Funds(generation=1)
    assert ledger.balance("drc").charged == 3 and len(duplicate.steps) == 1


def test_no_progress_or_exhausted_budget_stops_one_task(tmp_path: Path) -> None:
    plan, a, b = cases(tmp_path)
    ledger = Ledger("batch", {"drc": 4}, seconds=30)
    first = admit_slot(a, (), plan, ledger)
    other = b.binding
    spec = replace(other.template.spec, domains=(Domain("dx", -6, -6),))
    fixed = register_template(spec, other.template.source, other.permissions)
    second = admit_slot(replace(b, binding=replace(other, template=fixed)), (first,), plan, ledger)
    assert second.result.status == "REJECTED" and second.steps[-1].result.reason == "duplicate"
    assert second.steps[-1].cost == Funds(generation=1)
    assert ledger.balance("drc").charged == 4
    plan, a, b = cases(tmp_path / "short")
    short = Ledger("insufficient", {"drc": 1}, seconds=30)
    blocked = admit_slot(a, (), plan, short)
    assert blocked.result.status == "UNVERIFIED" and blocked.result.reason == "budget"
    assert not short.events and not blocked.ready


def test_known_geometry_never_rechecks_baseline(tmp_path: Path) -> None:
    plan, a, b = cases(tmp_path)
    ledger = Ledger("batch", {"drc": 5}, seconds=30)
    first = admit_slot(a, (), plan, ledger)
    second = admit_slot(b, (first,), plan, ledger)
    assert first.ready and second.ready
    previous = ledger.events
    count = a.binding.registry.independent_count
    for slot, prefix in ((a, ()), (b, (first,))):
        cold = replace(slot.binding, out=slot.binding.out / "cold")
        assert cold.cache is None
        duplicate = admit_slot(replace(slot, binding=cold), prefix, plan, ledger)
        assert duplicate.result.reason == "duplicate"
        assert duplicate.steps[0].cost == Funds(generation=1) and not duplicate.ready
        assert cold.registry.history[-1].reason == "duplicate"
    assert a.binding.registry.independent_count == count and ledger.events == previous


def test_frozen_retry_and_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, a, _ = cases(tmp_path)
    a = replace(a, technical_retries=1)
    ledger = Ledger("task", {"drc": 3}, seconds=30)
    reader = Path.read_bytes

    def timeout(path: Path) -> bytes:
        if path.name == "report.json" and "attempt-0" in path.parts:
            raise TimeoutError("read deadline")
        return reader(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", timeout)
        stopped = admit_slot(a, (), plan, ledger)
    assert stopped.result.status == "UNVERIFIED" and stopped.pending
    assert "read deadline" in stopped.result.reason
    binding, sample = stopped.pending
    changed = replace(sample, initial=replace(sample.initial, max_actions=999))
    with pytest.raises(ValueError, match="frozen"):
        admit_slot(a, (replace(stopped, pending=(binding, changed)),), plan, ledger)
    assert ledger.balance("drc").charged == 2
    recovered = admit_slot(a, (stopped,), plan, ledger)
    assert recovered.ready and recovered.steps[1].cost == Funds(initial=1)
    assert (a.binding.out / "admission-v0-t1.json").is_file()
    assert ledger.balance("drc").charged == 3


def test_missing_baseline_is_unverified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, a, b = cases(tmp_path)
    ledger = Ledger("task", {"drc": 2}, seconds=30)
    reader = Path.read_bytes

    def missing(path: Path) -> bytes:
        if path.name == "report.json" and "first" in path.parts:
            raise FileNotFoundError("lost baseline")
        return reader(path)

    monkeypatch.setattr(Path, "read_bytes", missing)
    trace = admit_slot(a, (), plan, ledger)
    assert trace.result.status == "UNVERIFIED" and trace.ready is None
    assert trace.steps[0].cost == Funds(1, 1)
    assert len(trace.steps) == 1 and ledger.balance("drc").failed == 1
    with pytest.raises(ValueError, match="order"):
        admit_slot(b, (), plan, ledger)
    with pytest.raises(ValueError, match="frozen"):
        admit_slot(b, (trace,), replace(plan, previous=replace(plan.previous, commit="new")), ledger)


def test_two_missing_reports_stop_before_third_revision(tmp_path: Path) -> None:
    original, a, b = cases(tmp_path)
    x, y = original.policy.demands
    increased = replace(y, cost=replace(y.cost, generation=3, initial=3))
    policy = replace(original.policy, demands=(x, increased), max_revisions=2)
    plan = plan_batch(original.previous, CellProposals((x.cell, y.cell), (), original.archive),
                      policy, x.cost + increased.cost)
    ledger = Ledger("batch", {"drc": 6}, seconds=30)
    first = admit_slot(a, (), plan, ledger)
    other = b.binding
    spec = replace(other.template.spec, domains=(Domain("dx", -6, -4),))
    binding = replace(other, template=register_template(spec, other.template.source, other.permissions))
    second = admit_slot(replace(b, pick=plan.selected[1], binding=binding), (first,), plan, ledger)
    assert len(second.steps) == 2
    assert second.steps[0].parameters != second.steps[1].parameters
    assert all(s.result.reason.endswith("missing_marker") for s in second.steps)
    assert ledger.balance("drc").charged == 5


def test_g1_targets_control_parent_policy(tmp_path: Path) -> None:
    plan, a, _ = cases(tmp_path)
    g = a.binding.goal
    assert g.interval
    narrower = replace(g, window=Rect(13, 0, 24, 16), tolerance_dbu=1, interval=replace(g.interval, lo=1))
    ledger = Ledger("task", {"drc": 2}, seconds=30)
    trace = admit_slot(replace(a, binding=replace(a.binding, goal=narrower)), (), plan, ledger)
    assert trace.result.status == "ADMITTED" and trace.ready
    assert tuple(t.key for t in trace.ready.parent.policy.targets) == trace.result.goals[0].marker_keys


def test_invalid_draw_seals_rejection(tmp_path: Path) -> None:
    plan, a, _ = cases(tmp_path)
    b = a.binding
    spec = replace(b.template.spec, domains=(Domain("dx", 0, 0),))
    invalid = replace(b, template=register_template(spec, b.template.source, b.permissions))
    ledger = Ledger("task", {"drc": 2}, seconds=30)
    trace = admit_slot(replace(a, binding=invalid), (), plan, ledger)
    assert trace.result.status == "REJECTED" and trace.result.reason == "invalid translation"
    assert trace.steps[0].cost == Funds(generation=1) and not ledger.events


def test_baseline_corruption_is_technical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, a, _ = cases(tmp_path)
    reader = Path.read_bytes

    def corrupt(path: Path) -> bytes:
        data = reader(path)
        return data + b"x" if path.name == "report.json" else data

    monkeypatch.setattr(Path, "read_bytes", corrupt)
    ledger = Ledger("task", {"drc": 2}, seconds=30)
    trace = admit_slot(a, (), plan, ledger)
    assert trace.result.status == "UNVERIFIED" and "changed" in trace.result.reason
    assert len(trace.steps) == 1 and ledger.balance("drc").charged == 1


def test_reference_gap_does_not_retry_drc(tmp_path: Path) -> None:
    from rsi_eda.wide.catalog import Reference

    plan, a, _ = cases(tmp_path)
    b = a.binding
    spec = replace(b.template.spec, solvability="solvable",
                   reference=Reference("f" * 64, b.template.spec.actions))
    slot = replace(a, binding=replace(b, template=register_template(spec, b.template.source, b.permissions)),
                   technical_retries=1)
    ledger = Ledger("task", {"drc": 3}, seconds=30)
    trace = admit_slot(slot, (), plan, ledger)
    assert trace.result.status == "UNVERIFIED" and "reference" in trace.result.reason
    assert admit_slot(slot, (trace,), plan, ledger) == trace
    assert ledger.balance("drc").charged == 2
