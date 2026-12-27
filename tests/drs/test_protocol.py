from dataclasses import replace
from pathlib import Path

import pytest

from rsi_eda.core.geometry import Interval
from rsi_eda.drs.selection import Branch, Budget, Claim, Selection, select_claim
from rsi_eda.memory.eligibility import LearningPermit, SealedSource
from .test_selection import controlled


def selected(root: Path, cap: int = 4) -> Selection:
    p = controlled(root)
    claim = Claim("via", "anomaly", SealedSource("dev", "repair", "development", True),
                  "translate clears spacing without new VIA", "via", 1, ("observation",))
    branch = Branch(p.digest, (claim,), (LearningPermit("dev", ("selection",), True),))
    return select_claim(p, branch, Budget(cap))


def test_drs_scope_check(tmp_path: Path) -> None:
    from rsi_eda.drs.protocol import Design, Ledger, Policy, register_pair

    pick = selected(tmp_path)
    ledger = Ledger(4)
    design = Design("p1", Interval(2, 8), (6, 2), Interval(0, 10))
    for bad in (replace(design, margins=(9, 2)), replace(design, margins=(6, 1)),
                replace(design, variables=("margin", "gap")), replace(design, unit=""),
                replace(design, tolerance=-1)):
        with pytest.raises(ValueError):
            register_pair(pick, bad, Policy(), ledger)
    assert ledger.spent == ledger.held == 0
    plan = register_pair(pick, design, Policy(), ledger)
    assert plan.selection == pick and plan.design == design and plan.identity


def test_drs_pair_reserve(tmp_path: Path) -> None:
    from rsi_eda.drs.protocol import Design, Ledger, Policy, register_pair

    pick = selected(tmp_path, 8)
    design = Design("p1", Interval(2, 8), (6, 2), Interval(0, 10))
    policy = Policy(retries=1, rebuilds=1, baseline=1)
    for cap, limits in ((3, Policy()), (7, policy)):
        low = Ledger(cap)
        stalled = register_pair(pick, design, limits, low)
        assert stalled.status == "STALLED" and stalled.reason == "drc:1"
        assert low.spent == low.held == 0
    ledger = Ledger(8)
    plan = register_pair(pick, design, policy, ledger)
    assert plan.status == "RESERVED" and plan.reserved == 8
    assert ledger.held == 8 and ledger.spent == 0
    with pytest.raises(ValueError):
        register_pair(pick, replace(design, minimum=6), policy, ledger)
    assert ledger.held == 8


def test_zero_reserve_cannot_be_relabelled(tmp_path: Path) -> None:
    from rsi_eda.drs.protocol import Design, Ledger, Policy, register_pair

    design = Design("p1", Interval(2, 8), (6, 2), Interval(0, 10))
    plan = register_pair(selected(tmp_path), design, Policy(), Ledger(3))
    with pytest.raises(ValueError):
        replace(plan, reason="").verify()
    with pytest.raises(ValueError):
        replace(plan, reason="", reserved=4).verify()


def test_stalled_continuation_does_not_reserve_a_funded_pair(tmp_path: Path) -> None:
    from rsi_eda.drs.protocol import Ledger, Policy, register_pair
    from .test_derive import design
    from .test_settlement import seeded

    prefix, branch, rules, _ = seeded(tmp_path)
    claim, = branch.candidates
    rest = replace(branch, history=("wide", "paired_drs"), candidates=(replace(claim, revision=2),))
    pick = select_claim(prefix, rest, Budget(5), policy=rules, design=design())
    ledger = Ledger(5)
    plan = register_pair(pick, design(), Policy(), ledger)
    assert plan.status == "STALLED" and "eligible claim" in plan.reason
    assert plan.reserved == ledger.spent == ledger.held == 0
    assert ledger.registration is None and plan.selection.balance == Budget(5)
