from dataclasses import replace

import pytest

from rsi_eda.evaluation.budgets import Exploration, Policy, Resources, allocate_budget


P = Resources(4, 20, 3, drc_started=3, drc_completed=2)
INCREMENT = Resources(6, 10, 4)
WIDE = Exploration("continue_wide", "4" * 64, P, P, INCREMENT, Resources(4, 8, 2), verified=True)
DRS = replace(WIDE, arm="paired_drs", spent=Resources(1, 3, 1), stalled=True)
POLICY = Policy(Resources(19, 51, 15), repeats=2)


def test_eval_prefix_cost() -> None:
    ledger = allocate_budget("equal_total", (WIDE, DRS), ("x", "y"), POLICY)
    wide, drs = ledger.shares
    assert wide.per_block == drs.per_block == Resources(2, 5, 2)
    assert wide.remainder == drs.remainder == Resources(1, 1, 0)
    assert wide.actual == Resources(8, 28, 5, drc_started=3, drc_completed=2)
    assert drs.actual == Resources(5, 23, 4, drc_started=3, drc_completed=2)
    assert drs.unused == Resources(5, 7, 3) and drs.refund == Resources()
    assert ledger.execution_reserved == Resources(16, 40, 11, drc_started=3, drc_completed=2)
    assert ledger.execution_actual == Resources(9, 31, 6, drc_started=3, drc_completed=2)
    refund = allocate_budget("equal_total", (WIDE, DRS), ("x", "y"),
                             replace(POLICY, refund_stalled=True)).shares[1]
    assert refund.refund == drs.unused and refund.per_block == drs.per_block


def test_eval_missing_cost() -> None:
    unknown = replace(WIDE, spent=None)
    ledger = allocate_budget("equal_repair", (unknown, DRS), ("x",), POLICY)
    assert ledger.execution_actual is None
    assert ledger.shares[0].actual is None and ledger.shares[0].unused is None
    assert all(s.per_block == POLICY.limit for s in ledger.shares)
    with pytest.raises(ValueError, match="missing cost"):
        allocate_budget("equal_total", (unknown, DRS), ("x",), POLICY)
    for mode in ("equal_total", "equal_repair"):
        with pytest.raises(ValueError, match="unverified"):
            allocate_budget(mode, (replace(WIDE, verified=False), DRS), ("x",), POLICY)


@pytest.mark.parametrize("field", ("reserved_prefix", "spent_prefix", "increment", "spent"))
@pytest.mark.parametrize("bad", (Resources(drc=2, drc_started=3),
                                 Resources(drc=2, drc_started=1, drc_completed=2)))
def test_charge_start_and_completion_are_a_consistent_chain(field: str, bad: Resources) -> None:
    arm = {"reserved_prefix": replace(WIDE, reserved_prefix=bad),
           "spent_prefix": replace(WIDE, spent_prefix=bad),
           "increment": replace(WIDE, increment=bad),
           "spent": replace(WIDE, spent=bad)}[field]
    with pytest.raises(ValueError, match="DRC"):
        allocate_budget("equal_repair", (arm,), ("x",), POLICY)


def test_quotas_cannot_overdraw_or_conflict() -> None:
    for invalid in (replace(WIDE, spent=Resources(7)), replace(WIDE, spent_prefix=Resources(5)),
                    replace(WIDE, prefix=""), replace(WIDE, empty=True)):
        with pytest.raises(ValueError):
            allocate_budget("equal_total", (invalid,), ("x",), POLICY)
    with pytest.raises(ValueError, match="conflicting"):
        allocate_budget("equal_total", (WIDE, replace(DRS, spent_prefix=Resources())), ("x",), POLICY)
    with pytest.raises(ValueError, match="overdraft"):
        allocate_budget("equal_total", (WIDE,), ("x",), Policy(Resources(9, 100, 100)))
    empty = Exploration("continue_wide", spent=Resources(), verified=True, empty=True)
    ledger = allocate_budget("equal_total", (empty,), ("x",), POLICY)
    assert ledger.execution_actual == ledger.execution_reserved == Resources()


def test_omitted_prefix_spend_is_unknown_even_with_known_increment() -> None:
    partial = Exploration("continue_wide", prefix="4" * 64, reserved_prefix=Resources(4),
                          increment=Resources(2), spent=Resources(1), verified=True)
    ledger = allocate_budget("equal_repair", (partial,), ("x",), POLICY)
    assert ledger.execution_actual is None
    assert ledger.shares[0].actual is None and ledger.shares[0].unused is None
    with pytest.raises(ValueError, match="missing cost"):
        allocate_budget("equal_total", (partial,), ("x",), POLICY)
    known = replace(partial, spent_prefix=Resources())
    assert allocate_budget("equal_total", (known,), ("x",), POLICY).execution_actual == Resources(1)
    with pytest.raises(ValueError, match="overdraft"):
        allocate_budget("equal_repair", (replace(partial, spent=Resources(3)),), ("x",), POLICY)


def test_stalled_refund_uses_only_known_increment_even_when_prefix_spend_is_missing() -> None:
    partial = replace(DRS, spent_prefix=None)
    ledger = allocate_budget("equal_repair", (partial,), ("x",), replace(POLICY, refund_stalled=True))
    share, = ledger.shares
    assert share.refund == Resources(5, 7, 3)
    assert share.per_block == POLICY.limit
    assert share.actual is None and share.unused is None and ledger.execution_actual is None
