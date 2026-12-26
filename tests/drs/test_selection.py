from dataclasses import replace
from pathlib import Path

import pytest

from rsi_eda.memory.eligibility import LearningPermit, SealedSource
from rsi_eda.wide.prefix import Prefix
from rsi_eda.wide.run import run_wide
from wide.test_run import digest, recording


def controlled(root: Path) -> Prefix:
    batch, store, policy = recording(root)
    return run_wide(batch, store, policy=policy, output=root / "offline",
                    workers=1, expected_digest=digest(batch)).prefix


def test_drs_source_filter(tmp_path: Path) -> None:
    from rsi_eda.drs.selection import Branch, Budget, Claim, select_claim

    p = controlled(tmp_path)
    good = Claim("via", "learn", SealedSource("d", "drs", "development", True),
                 "moving right removes spacing without losing enclosure", "rule-via", 1, ("proof",))
    bad = replace(good, name="eval", source=SealedSource("e", "evaluation", "development", True))
    shadow = replace(good, name="shadow", source=replace(good.source, derived_from=("acceptance",)))
    wide = replace(good, name="absent", kind="wide", source=replace(good.source, origin="wide"))
    branch = Branch(p.digest, (bad, shadow, wide, good), (LearningPermit("d", ("selection",)),), (good,))
    result = select_claim(p, branch, Budget(4))
    assert result.claim == good and result.status == "SELECTED"
    assert [name for name, _ in result.rejected] == ["eval", "shadow", "absent"]
    assert result.snapshot == p.state["snapshot"]["sha256"]
    assert result.route == ("wide", "paired_drs")
    assert result.controlled and result.balance == Budget(4)
    with pytest.raises(ValueError):
        select_claim(p, replace(branch, prefix_digest="a" * 64), Budget(4))


def test_drs_stalled(tmp_path: Path) -> None:
    from rsi_eda.drs.selection import Branch, Budget, Claim, select_claim

    p = controlled(tmp_path)
    case = Claim("via", "anomaly", SealedSource("repair", "repair", "development", True),
                 "translate preserves enclosure", "via", 1, ("anomaly",))
    permit = LearningPermit("repair", ("selection",), async_transfer=True)
    branch = Branch(p.digest, (case,), (permit,))
    stalled = select_claim(p, branch, Budget(3))
    assert stalled.status == "STALLED" and stalled.claim is None
    assert stalled.missing == ("drc:1",) and stalled.balance == Budget(3)
    incomplete = replace(case, missing=("interval",))
    gap = replace(case, name="other", kind="coverage")
    none = select_claim(p, replace(branch, candidates=(gap, incomplete)), Budget(8))
    assert none.status == "STALLED" and none.balance == Budget(8)
    assert none.next_wide == ("other",) and "interval" in none.missing
    for route in (("wide", "paired_drs", "wide"), ("continue_wide",)):
        with pytest.raises(ValueError):
            select_claim(p, replace(branch, history=route), Budget(4))
    with pytest.raises(ValueError):
        select_claim(p, branch, Budget(4, owner="continue_wide"))


def test_wide_claim_requires_matching_task(tmp_path: Path) -> None:
    from rsi_eda.drs.selection import Branch, Budget, Claim, select_claim
    from rsi_eda.memory.objects import ObjectStore
    from rsi_eda.wide.feedback import Claim as WideClaim, route_feedback
    from rsi_eda.wide.prefix import seal_prefix
    from rsi_eda.wide.stopping import next_batch

    batch, store, policy = recording(tmp_path)
    replay = run_wide(batch, store, policy=policy, output=tmp_path / "offline",
                      workers=1, expected_digest=digest(batch))
    d = replay.decision
    change, = d.queues.interactions
    rule = WideClaim("safe", change.cell, change.action.kind, change.added.rule)
    queues = route_feedback(d.report, (rule,), d.queues.policy)
    decision = next_batch(d.settlement, d.report, queues, d.policy, d.remaining)
    p = seal_prefix(tmp_path / "dispute.json", (decision,),
                    ObjectStore(Path(replay.prefix.state["memory"])), policy.registry)
    wrong, right = queues.sources
    good = Claim("safe", "wide", SealedSource(right, "wide", "development", True),
                 "translate safely", "safe", 1, (right,))
    other = replace(good, source=replace(good.source, seal_id=wrong), evidence=(wrong,))
    permits = tuple(LearningPermit(key, ("selection",)) for key in queues.sources)
    branch = Branch(p.digest, (other, replace(other, kind="learn"), good), permits)
    selection = select_claim(p, branch, Budget(4))
    assert selection.claim == good and len(selection.rejected) == 2
