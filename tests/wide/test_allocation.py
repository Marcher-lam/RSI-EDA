from dataclasses import replace

import pytest

from rsi_eda.wide.allocation import Demand, Funds, Policy, Previous, plan_batch
from rsi_eda.wide.explore import Cell, CellProposals

BASE = Cell("R", "flat", "fixed")
A = Cell("S", "corner", "protected")
B = Cell("T", "opposed", "protected")
LOW, HIGH = sorted((A, B), key=lambda c: c.cell_id)
STATE = Previous(("verified",), ((BASE.cell_id, 1),), ("claim",), "commit", "a" * 64)
CELLS = CellProposals((A, BASE, B), (), "b" * 64)
COST = Funds(1, 1, 1, 1, 1, 2)
POLICY = Policy("batch", 7, "wide-v1", 2, 1, 2, (("expand", 1),), (
    Demand(BASE, "mechanism", "expand", 2, 2, COST),
    Demand(A, "transfer", "expand", 0, 4, COST),
    Demand(B, "transfer", "expand", 0, 4, COST),
))
ENOUGH = Funds(10, 10, 10, 10, 10, 20)


def test_wide_quota_ties() -> None:
    result = plan_batch(STATE, CELLS, POLICY, ENOUGH)
    assert result == plan_batch(STATE, replace(CELLS, approved=(B, A, BASE)), POLICY, ENOUGH)
    assert result.previous == STATE and result.policy == POLICY
    assert [s.cell for s in result.selected] == [BASE, LOW]
    assert [s.reason for s in result.selected] == ["base", "gap"]
    assert [s.seed.task_id for s in result.selected] == ["w-000001", "w-000002"]
    assert result.seeds.rows[1].purpose == "transfer"
    assert any(skip.cell == HIGH and skip.reason == "batch_full" for skip in result.skipped)
    assert result.archive == CELLS.archive


def test_wide_reserve_short() -> None:
    for short in (replace(ENOUGH, candidate=0), replace(ENOUGH, settlement=0)):
        result = plan_batch(STATE, CELLS, POLICY, short)
        assert not result.selected and result.reserved == result.spent == Funds()
        assert len(result.skipped) == 3 and all(s.reason == "budget" for s in result.skipped)
    one = plan_batch(STATE, CELLS, POLICY, COST)
    assert len(one.selected) == 1 and one.selected[0].cell == BASE
    assert one.reserved == one.remaining == COST and one.spent == Funds()
    assert plan_batch(STATE, CELLS, POLICY, ENOUGH).reserved == Funds(2, 2, 2, 2, 2, 4)
    bad = replace(POLICY.demands[0], cost=replace(COST, candidate=0))
    with pytest.raises(ValueError, match="cost"):
        plan_batch(STATE, CELLS, replace(POLICY, demands=(bad,)), ENOUGH)


def test_invalid_freeze_is_not_a_batch() -> None:
    for invalid in (replace(POLICY, workers=0), replace(POLICY, max_revisions=-1),
                    replace(POLICY, categories=(("expand", 1), ("expand", 2)))):
        with pytest.raises(ValueError):
            plan_batch(STATE, CELLS, invalid, ENOUGH)
    with pytest.raises(ValueError):
        plan_batch(STATE, replace(CELLS, pending=(A,)), POLICY, ENOUGH)
    state = replace(STATE, independent=STATE.independent * 2)
    with pytest.raises(ValueError):
        plan_batch(state, CELLS, POLICY, ENOUGH)


def test_dynamic_gap_category_limit_and_pending() -> None:
    policy = replace(POLICY, batch_size=4, categories=(("first", 1), ("expand", 1)),
                     demands=(replace(POLICY.demands[0], goal=3, category="first"),
                              *POLICY.demands[1:]))
    plan = plan_batch(STATE, CELLS, policy, ENOUGH)
    assert [pick.cell for pick in plan.selected] == [BASE, BASE, LOW]
    assert any(skip.cell == HIGH and skip.reason == "category_cap" for skip in plan.skipped)
    pending = replace(CELLS, approved=(A, B), pending=(BASE,))
    plan = plan_batch(STATE, pending, replace(POLICY, categories=(("expand", 3),)), ENOUGH)
    assert [pick.cell for pick in plan.selected] == [LOW, HIGH]
    assert any(skip.cell == BASE and skip.reason == "pending" for skip in plan.skipped)


def test_one_reason_for_pending_cell() -> None:
    pending = replace(CELLS, approved=(A, B), pending=(BASE,))
    plan = plan_batch(STATE, pending, POLICY, ENOUGH)
    assert [s.reason for s in plan.skipped if s.cell == BASE] == ["pending"]


def test_base_survives_model_omission() -> None:
    omitted = replace(CELLS, approved=(A, B))
    plan = plan_batch(STATE, omitted, POLICY, ENOUGH)
    assert [p.cell for p in plan.selected] == [BASE, LOW]
    assert not any(skip.cell == BASE for skip in plan.skipped)


def test_zero_baseline_requires_cache() -> None:
    bad = replace(POLICY.demands[0], cost=replace(COST, baseline=0))
    with pytest.raises(ValueError, match="baseline"):
        plan_batch(STATE, CELLS, replace(POLICY, demands=(bad,)), ENOUGH)
    cached = replace(bad, baseline_sha256="d" * 64)
    plan = plan_batch(STATE, CELLS, replace(POLICY, demands=(cached,)), ENOUGH)
    assert plan.reserved.baseline == 0 and len(plan.selected) == 1
