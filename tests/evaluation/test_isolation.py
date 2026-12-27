from dataclasses import replace
from pathlib import Path

import pytest

from rsi_eda import SYSTEM_NAME
from rsi_eda.evaluation.budgets import Resources
from rsi_eda.evaluation.isolation import isolate_arm
from rsi_eda.evaluation.manifest import FrozenPlan, Profile, freeze_manifest, resolve_manifest
from rsi_eda.evaluation.pair_plan import PairPlan
from rsi_eda.memory.eligibility import LearningPermit, admit_learning

from .test_manifest import PLAN, PROFILE, VIEW, store
from .test_pair_plan import D, W


def frozen(tmp_path: Path, profile: Profile = PROFILE, plan: PairPlan = PLAN) -> FrozenPlan:
    registry = store(tmp_path)
    ref = freeze_manifest(plan, profile, registry)
    return resolve_manifest(ref, registry, plan, profile)


def test_eval_private_sessions(tmp_path: Path) -> None:
    wide = replace(VIEW, view_id="wide-text", view_digest="1" * 64)
    drs = replace(VIEW, view_id="drs-text", view_digest="2" * 64)
    plan = frozen(tmp_path, replace(PROFILE, memory=(wide, drs)))
    pair = PLAN.pairs[0].pair_id
    spent = Resources(api=1, seconds=2, drc=1, drc_started=1)
    scopes = (isolate_arm(plan, pair, SYSTEM_NAME, W.arm, 1),
              isolate_arm(plan, pair, SYSTEM_NAME, D.arm, 1),
              isolate_arm(plan, pair, SYSTEM_NAME, W.arm, 2, spent=spent))
    assert len({s.session for s in scopes}) == len({s.root for s in scopes}) == 3
    for scope in scopes:
        assert not scope.output.exists()
        for name in ("cache", "history", "drafts"):
            private = scope.root / name / "private"
            assert not private.exists()
            private.write_text(scope.session)
    for scope, expected in zip(scopes, (wide, drs, wide)):
        assert scope.memory == expected
        resumed = isolate_arm(plan, pair, SYSTEM_NAME, scope.arm.arm, scope.technical_attempt,
                              resume=True)
        assert resumed == scope and resumed.memory == expected
        for name in ("cache", "history", "drafts"):
            assert (resumed.root / name / "private").read_text() == scope.session
    assert scopes[2].budget == scopes[0].limit - spent
    with pytest.raises(ValueError):
        isolate_arm(plan, pair, SYSTEM_NAME, W.arm, 2, resume=True, spent=Resources())
    with pytest.raises(FileExistsError):
        isolate_arm(plan, pair, SYSTEM_NAME, W.arm, 1)


@pytest.mark.parametrize(("consumer", "purpose"), (
    ("Learn", "learn"), ("Wide", "selection"), ("DRS", "selection"),
    ("dispute", "dispute"), ("skill", "skill_evidence"),
))
def test_eval_feedback_denied(tmp_path: Path, consumer: str, purpose: str) -> None:
    plan = frozen(tmp_path)
    scope = isolate_arm(plan, PLAN.pairs[0].pair_id, SYSTEM_NAME, W.arm, 1)
    assert not scope.feedback_allowed
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    for source in (scope.source(), scope.source(consumer)):
        permit = LearningPermit(source.seal_id, (purpose,), async_transfer=True)
        result = admit_learning(source, purpose, (permit,))
        assert not result.admitted and result.source_ref is None
        assert "evaluation" in result.reason and "flow back" in result.reason
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_retry_must_preserve_real_resource_limits(tmp_path: Path) -> None:
    plan = frozen(tmp_path)
    pair = PLAN.pairs[0].pair_id
    for attempt, spent in ((1, Resources(api=1)), (2, Resources(api=13)),
                           (2, Resources(drc=1, drc_completed=1)), (3, Resources())):
        with pytest.raises(ValueError):
            isolate_arm(plan, pair, SYSTEM_NAME, W.arm, attempt, spent=spent)
    scope = isolate_arm(plan, pair, SYSTEM_NAME, W.arm, 1)
    with pytest.raises(ValueError):
        replace(scope, spent=Resources(api=1)).verify()
    directory = scope.root / "history"
    directory.rename(scope.root / "previous")
    directory.symlink_to(scope.root / "previous")
    with pytest.raises(ValueError):
        scope.verify()


@pytest.mark.parametrize("alias", ("symlink", "hardlink", "swapped"))
def test_restore_rejects_foreign_private_history(tmp_path: Path, alias: str) -> None:
    plan = frozen(tmp_path)
    pair = PLAN.pairs[0].pair_id
    left = isolate_arm(plan, pair, SYSTEM_NAME, W.arm, 1)
    right = isolate_arm(plan, pair, SYSTEM_NAME, D.arm, 1)
    source = left.root / "history" / "messages"
    source.write_text("private")
    target = right.root / "history" / "messages"
    if alias == "symlink":
        target.symlink_to(source)
    elif alias == "hardlink":
        target.hardlink_to(source)
    else:
        target.parent.rename(right.root / "original")
        source.parent.rename(target.parent)
    with pytest.raises(ValueError):
        right.verify()
