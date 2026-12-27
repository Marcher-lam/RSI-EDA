from dataclasses import replace

import pytest

from rsi_eda.evaluation.budgets import Exploration, Policy, Resources, allocate_budget
from rsi_eda.evaluation.pair_plan import Arm, Order, plan_pairs
from rsi_eda.evaluation.splits import audit_splits

from .test_splits import block, registry

W = Arm("RSI-EDA", "continue_wide", "1" * 64, "model", "repair", "local3+2")
D = replace(W, arm="paired_drs")
SPLIT = audit_splits((block(),), registry(block()), ())
LIMIT = Resources(12, 90, 6, 6, 12, 100, 12, 6, 6)
BILLS = tuple(Exploration(a.arm, "4" * 64, Resources(), Resources(), Resources(1, 1, 1),
                          Resources(), verified=True) for a in (W, D))
LEDGER = allocate_budget("equal_repair", BILLS, ("case",), Policy(LIMIT, 2))
ORDER = Order("DAC26", (13, 17), (0, 1), "actor_only", "service-v1")


def test_eval_pair_order() -> None:
    plan = plan_pairs("E2", SPLIT, (W, D), LEDGER, 2, ORDER)
    first, second = plan.pairs
    assert first.pair_id != second.pair_id and plan.denominator == 2
    assert (first.seed, second.seed) == (13, 17)
    assert (first.order, second.order) == ((0, 1), (1, 0))
    assert plan.order.seed_scope == "actor_only"
    for arms in ((replace(W, system="foreign"), D), (D, W), (W, W)):
        with pytest.raises(ValueError, match="arms"):
            plan_pairs("E2", SPLIT, arms, LEDGER, 2, ORDER)
    with pytest.raises(ValueError, match="arms"):
        plan_pairs("other", SPLIT, (W, D), LEDGER, 2, ORDER)


def test_eval_bad_drs_pair() -> None:
    drift = replace(D, build="2" * 64, actor="new", backend="other", retrieval="none",
                    policy="different", skills=True)
    bills = (BILLS[0], replace(BILLS[1], prefix="5" * 64, increment=Resources(2, 1, 1)))
    ledger = allocate_budget("equal_repair", bills, ("case",), LEDGER.policy)
    with pytest.raises(ValueError) as exc:
        plan_pairs("E2", SPLIT, (W, drift), ledger, 2, ORDER)
    for field in ("prefix", "increment", "build", "actor", "backend", "retrieval", "policy", "skills"):
        assert field in str(exc.value)
    with pytest.raises(ValueError, match="skills"):
        plan_pairs("E2", SPLIT, (replace(W, skills=True), replace(D, skills=True)), LEDGER, 2, ORDER)


def test_order_and_registered_inputs_are_bound_before_execution() -> None:
    for drift in (replace(ORDER, service=""), replace(ORDER, first=(1, 1)),
                  replace(ORDER, seeds=(True, 3)), replace(ORDER, seed_scope="unknown")):
        with pytest.raises(ValueError, match="order"):
            plan_pairs("E2", SPLIT, (W, D), LEDGER, 2, drift)
    with pytest.raises(ValueError, match="allocation"):
        plan_pairs("E2", SPLIT, (W, D), replace(LEDGER, execution_actual=None), 2, ORDER)
    with pytest.raises(ValueError, match="changed"):
        plan_pairs("E2", replace(SPLIT, unseen=()), (W, D), LEDGER, 2, ORDER)
    total = allocate_budget("equal_total", BILLS, ("case",), LEDGER.policy)
    repair_ids = {p.pair_id for p in plan_pairs("E2", SPLIT, (W, D), LEDGER, 2, ORDER).pairs}
    total_ids = {p.pair_id for p in plan_pairs("E2", SPLIT, (W, D), total, 2, ORDER).pairs}
    assert not repair_ids & total_ids


def test_registration_refuses_mutable_branch_and_order_lists() -> None:
    from typing import cast

    # Simulate decoded arrays passed through a dynamically typed boundary.
    branches = cast(tuple[Arm, Arm], [W, D])
    seeds = cast(tuple[int, ...], [13, 17])
    first = cast(tuple[int, ...], [0, 1])
    with pytest.raises(ValueError, match="immutable"):
        plan_pairs("E2", SPLIT, branches, LEDGER, 2, ORDER)
    for drift in (replace(ORDER, seeds=seeds), replace(ORDER, first=first)):
        with pytest.raises(ValueError, match="immutable"):
            plan_pairs("E2", SPLIT, (W, D), LEDGER, 2, drift)


def test_freeze_rejects_nested_mutable_split_inputs() -> None:
    from typing import cast
    from rsi_eda.evaluation.splits import Block, Exposure

    items = cast(tuple[Block, ...], list(SPLIT.materials))
    events = cast(tuple[Exposure, ...], [])
    for split in (replace(SPLIT, materials=items), replace(SPLIT, exposures=events)):
        with pytest.raises(ValueError, match="immutable"):
            plan_pairs("E2", split, (W, D), LEDGER, 2, ORDER)
