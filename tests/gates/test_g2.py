"""M12 contract for strict-target and block-progress G2 judgments."""

from collections import Counter
from dataclasses import replace
from typing import Literal

import pytest

from rsi_eda.gates.g2 import Policy, judge
from rsi_eda.gates.locations import Location, RuleCounts
from rsi_eda.runtime.binding import CheckStatus, MarkerFact, Verification

R = Location("TEST.S.1", "R")
S = Location("TEST.S.1", "S")
PARENT = (MarkerFact("TEST.S.1", "R", 1), MarkerFact("TEST.S.1", "S", 1))
STRICT = Policy("target_strict", (R,))
BLOCK = Policy("block_progress", (R,))


def _verification(
    parent: tuple[MarkerFact, ...],
    candidate: tuple[MarkerFact, ...],
    *,
    status: Literal["VERIFIED", "UNVERIFIED", "INVALID"] = "VERIFIED",
    reason: str = "",
    hard_status: CheckStatus | None = "PASSED",
) -> Verification:
    return Verification(
        status=status,
        reason=reason,
        parent_facts=parent,
        candidate_facts=candidate,
        hard_status=hard_status,
    )


def test_other_only() -> None:
    only_s_removed = _verification(PARENT, (MarkerFact("TEST.S.1", "R", 1),))

    strict = judge(only_s_removed, STRICT)
    assert strict.decision == "REJECTED" and strict.reason == "target_retained"
    assert not strict.advance and not strict.task_complete
    assert (strict.removed, strict.added, strict.retained) == (1, 0, 1)
    assert strict.delta is not None
    assert strict.delta.removed == Counter({S: 1})
    assert strict.delta.added == Counter()
    assert strict.delta.retained == Counter({R: 1})
    assert strict.residual == ((R, 1),)
    assert strict.target_status == ((R, 1),)
    assert strict.assigned_status == ((R, 1),)
    assert strict.by_rule == {"TEST.S.1": RuleCounts(removed=1, added=0, retained=1)}

    block = judge(only_s_removed, BLOCK)
    assert block.decision == "ADVANCE" and block.reason == "count_decreased"
    assert block.advance and not block.task_complete
    assert (block.removed, block.added, block.retained) == (1, 0, 1)
    assert block.residual == ((R, 1),)
    assert block.target_status == ((R, 1),)

    only_r_removed = _verification(PARENT, (MarkerFact("TEST.S.1", "S", 1),))
    strict_r = judge(only_r_removed, STRICT)
    assert strict_r.decision == "ADVANCE" and strict_r.reason == "target_removed"
    assert strict_r.advance and strict_r.task_complete
    assert (strict_r.removed, strict_r.added, strict_r.retained) == (1, 0, 1)
    assert strict_r.residual == ((S, 1),)
    assert strict_r.target_status == ((R, 0),)
    assert strict_r.by_rule == {"TEST.S.1": RuleCounts(removed=1, added=0, retained=1)}

    block_r = judge(only_r_removed, BLOCK)
    assert block_r.decision == "ADVANCE" and block_r.reason == "count_decreased"
    assert block_r.advance and not block_r.task_complete
    assert block_r.residual == ((S, 1),)
    assert block_r.target_status == ((R, 0),)

    grouped = Policy("target_strict", (R, S), assigned=(S,))
    step = judge(only_s_removed, grouped)
    assert step.decision == "ADVANCE" and step.reason == "target_removed"
    assert step.advance and not step.task_complete
    assert step.assigned_status == ((S, 0),)
    assert step.target_status == ((R, 1), (S, 0))
    with pytest.raises(ValueError):
        Policy("target_strict", (R,), assigned=(S,))
    with pytest.raises(ValueError):
        Policy("target_strict", (R, R))
    with pytest.raises(ValueError):
        Policy("block_progress", (R,), assigned=(R, R))


def test_new_location() -> None:
    relocated_marker = Location("TEST.S.1", "R2")
    relocated = _verification(PARENT, (MarkerFact("TEST.S.1", "R2", 1),))
    for policy in (STRICT, BLOCK):
        verdict = judge(relocated, policy)
        assert verdict.decision == "REJECTED" and verdict.reason == "new_location"
        assert not verdict.advance and not verdict.task_complete
        assert (verdict.removed, verdict.added, verdict.retained) == (2, 1, 0)
        assert verdict.delta is not None
        assert verdict.delta.added == Counter({relocated_marker: 1})
        assert verdict.residual == ((relocated_marker, 1),)
        assert verdict.by_rule == {"TEST.S.1": RuleCounts(removed=2, added=1, retained=0)}

    unchanged = _verification(PARENT, PARENT)
    block = judge(unchanged, BLOCK)
    assert block.decision == "REJECTED" and block.reason == "count_not_decreased"
    assert not block.advance and not block.task_complete
    assert (block.removed, block.added, block.retained) == (0, 0, 2)
    strict = judge(unchanged, STRICT)
    assert strict.decision == "REJECTED" and strict.reason == "target_retained"

    missing = judge(
        _verification(
            PARENT,
            (MarkerFact("TEST.S.1", "R2", 1),),
            status="UNVERIFIED",
            reason="hard checks UNVERIFIED: reachability",
        ),
        STRICT,
    )
    assert missing.decision == "UNVERIFIED" and "reachability" in missing.reason
    assert not missing.advance and missing.delta is None

    no_conn = judge(
        _verification(PARENT, (MarkerFact("TEST.S.1", "S", 1),), hard_status="UNVERIFIED"),
        STRICT,
    )
    assert no_conn.decision == "UNVERIFIED" and not no_conn.advance

    rejected_hard = judge(
        replace(
            _verification(
                PARENT, (MarkerFact("TEST.S.1", "S", 1),), hard_status="REJECTED"
            ),
            hard_items=(
                ("objects", "PASSED", ()),
                ("authorization", "PASSED", ()),
                ("protection", "REJECTED", ("protected left changed",)),
                ("reachability", "PASSED", ()),
                ("partitions", "PASSED", ()),
                ("no_shorts", "PASSED", ()),
            ),
        ),
        STRICT,
    )
    assert rejected_hard.decision == "REJECTED"
    assert "hard_checks" in rejected_hard.reason and "protection" in rejected_hard.reason
    assert not rejected_hard.advance

    invalid = judge(
        _verification(PARENT, (), status="INVALID", reason="tampered"), STRICT
    )
    assert invalid.decision == "INVALID" and invalid.reason == "tampered"

    no_hard = judge(
        _verification(PARENT, (MarkerFact("TEST.S.1", "S", 1),), hard_status=None),
        STRICT,
    )
    assert no_hard.decision == "UNVERIFIED" and no_hard.reason == "missing hard checks"

    bad_facts = judge(
        replace(relocated, candidate_facts=(MarkerFact(" ", "R2", 1),)), STRICT
    )
    assert bad_facts.decision == "INVALID" and bad_facts.reason == "invalid marker facts"
    bad_count = judge(
        replace(relocated, candidate_facts=(MarkerFact("TEST.S.1", "R2", 0),)), STRICT
    )
    assert bad_count.decision == "INVALID" and bad_count.reason == "invalid marker facts"
    absent_target = judge(
        _verification((MarkerFact("TEST.S.1", "R", 1),), ()),
        Policy("target_strict", (S,)),
    )
    assert absent_target.decision == "REJECTED"
    assert absent_target.reason == "target_not_in_parent: TEST.S.1 S"



def _chain(end: tuple[MarkerFact, ...]) -> tuple[Verification, Verification]:
    middle = (PARENT[0],)
    first = replace(
        _verification(PARENT, middle), parent_verification_id="initial", verification_id="a",
        parent_gds_sha256="0" * 64, candidate_digest="1" * 64,
        parent_report_sha256="a" * 64, report_sha256="b" * 64,
        parent_deck_sha256="d" * 64, deck_sha256="d" * 64, catalog=("TEST.S.1",),
    )
    second = replace(
        _verification(middle, end), parent_verification_id="a", verification_id="b",
        parent_gds_sha256="1" * 64, candidate_digest="2" * 64,
        parent_report_sha256="b" * 64, report_sha256="c" * 64,
        parent_deck_sha256="d" * 64, deck_sha256="d" * 64, catalog=("TEST.S.1",),
    )
    return first, second


def test_other_only_chain_compares_original_targets() -> None:
    from rsi_eda.gates import g2

    first, second = _chain((PARENT[0],))
    before = first.lock_digest, second.lock_digest
    # In isolation, the second transition removes nothing.
    assert judge(second, BLOCK).reason == "count_not_decreased"
    strict = g2.compare_chain(first, second, STRICT)
    block = g2.compare_chain(first, second, BLOCK)
    assert isinstance(block, g2.Verdict)
    assert (strict.decision, strict.reason) == ("REJECTED", "target_retained")
    assert block.advance and not block.task_complete and block.removed == 1
    assert block.delta and block.delta.removed == Counter({S: 1})
    assert (first.lock_digest, second.lock_digest) == before


@pytest.mark.parametrize("policy", [STRICT, BLOCK])
def test_new_location_chain_checks_both_bindings(policy: Policy) -> None:
    from rsi_eda.gates import g2

    first, second = _chain((MarkerFact("TEST.S.1", "R2", 1),))
    verdict = g2.compare_chain(first, second, policy)
    assert verdict.decision == "REJECTED" and verdict.reason == "new_location"
    assert (verdict.removed, verdict.added, verdict.retained) == (2, 1, 0)
    assert verdict.delta and verdict.delta.removed == Counter({R: 1, S: 1})
    assert verdict.delta.added == Counter({Location("TEST.S.1", "R2"): 1})
    for left, right in (
        (replace(first, hard_status="UNVERIFIED"), second),
        (first, replace(second, hard_status=None)),
        (replace(first, status="UNVERIFIED"), second),
        (first, replace(second, parent_gds_sha256=None)),
        (replace(first, report_sha256=None), replace(second, parent_report_sha256=None)),
        (first, replace(second, parent_facts=None)),
        (first, replace(second, verification_id="")),
        (first, replace(second, catalog=None)),
    ):
        failure = g2.compare_chain(left, right, policy)
        assert failure.decision == "UNVERIFIED" and failure.delta is None
    for altered in (
        replace(second, parent_gds_sha256="f" * 64),
        replace(second, parent_report_sha256="e" * 64),
        replace(second, parent_deck_sha256="e" * 64),
        replace(second, deck_sha256="e" * 64),
        replace(second, catalog=("T.S.2",)),
        replace(second, verification_id="initial"),
        replace(second, parent_verification_id="another"),
        replace(second, parent_facts=PARENT),
        replace(second, status="INVALID"),
    ):
        assert g2.compare_chain(first, altered, policy).decision == "INVALID"
    assert g2.compare_chain(replace(first, hard_status="REJECTED"), second, policy).reason == "hard_checks"


def test_repair_progress_accepts_any_removed_location() -> None:
    T = Location("TEST.S.1", "T")
    repaired = Policy("repair_progress")
    parent = (MarkerFact("TEST.S.1", "R", 1), MarkerFact("TEST.S.1", "S", 1))
    # One location removed and one new location added: block_progress rejects
    # new_location, repair_progress advances because a violation was removed.
    trade = _verification(parent, (
        MarkerFact("TEST.S.1", "S", 1), MarkerFact("TEST.S.1", "T", 1)))
    blocked = judge(trade, BLOCK)
    assert blocked.decision == "REJECTED" and blocked.reason == "new_location"
    advanced = judge(trade, repaired)
    assert advanced.decision == "ADVANCE" and advanced.reason == "removed_progress"
    assert advanced.advance and not advanced.task_complete
    assert (advanced.removed, advanced.added, advanced.retained) == (1, 1, 1)
    # Nothing removed: rejected even though the total changed.
    worse = _verification(parent, (
        MarkerFact("TEST.S.1", "R", 1), MarkerFact("TEST.S.1", "S", 1),
        MarkerFact("TEST.S.1", "T", 1)))
    refused = judge(worse, repaired)
    assert refused.decision == "REJECTED" and refused.reason == "no_removed"
    assert not refused.advance
    # Everything removed: completing advance.
    clean = judge(_verification(parent, ()), repaired)
    assert clean.decision == "ADVANCE" and clean.reason == "removed_progress"
    assert clean.advance and clean.task_complete
    # Location keys on another rule are just as acceptable as the first one.
    other_rule = _verification(
        (MarkerFact("TEST.S.1", "R", 1), MarkerFact("TEST.S.2", "T", 1)),
        (MarkerFact("TEST.S.2", "T", 1),))
    assert judge(other_rule, repaired).decision == "ADVANCE"
