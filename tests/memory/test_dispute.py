"""L19: register a reviewable dispute between conflicting experiences."""

from collections.abc import Sequence

import pytest

from rsi_eda.memory.dispute import open_dispute
from rsi_eda.memory.evidence import EvidenceFact, EvidenceProblem, EvidenceReview
from rsi_eda.memory.rebase import MergeDecision
from rsi_eda.memory.revision import FactRegistry, FactSpec, Revision, validate_revision


def _registry() -> FactRegistry:
    return FactRegistry(
        facts={
            "gap_dbu": FactSpec(
                fact="gap_dbu",
                value_type="int",
                unit="dbu",
                operators=("eq", "lt", "lte", "gte", "gt"),
                source="measure",
                scope="interval",
            ),
        },
        rule_bundles=frozenset({"asap7-config-a"}),
    )


def _revision(
    experience_id: str,
    *,
    revision: int = 1,
    previous_revision: int | None = None,
    status: str = "recommended",
    evidence_refs: Sequence[str] = ("evidence-00001",),
    claim: str = "退让单片金属前先核对有效边",
) -> Revision:
    entry: dict[str, object] = {
        "format_version": 1,
        "experience_id": experience_id,
        "revision": revision,
        "previous_revision": previous_revision,
        "status": status,
        "match": {
            "rule_bundle": "asap7-config-a",
            "physical_relation": "spacing",
            "topology": "same_net_overlapping_metal",
            "required_observations": [
                {"fact": "gap_dbu", "operator": "gte", "value": 4, "unit": "dbu"}
            ],
        },
        "guidance": {
            "claim": claim,
            "procedure": ["查询有效边"],
            "recheck": ["目标间距"],
        },
        "skill_refs": [],
        "evidence_refs": list(evidence_refs),
        "change_reason": "新增经验",
    }
    return validate_revision(entry, _registry())


def _fact(
    evidence_id: str,
    *,
    action: str = "retreat_right_edge",
    interval: tuple[int, int] = (0, 18),
    rule_bundle: str = "asap7-config-a",
    unit: str = "dbu",
    outcome: str = "repaired",
    hard_status: str = "PASSED",
) -> EvidenceFact:
    return EvidenceFact(
        evidence_id=evidence_id,
        run_id="run-0001",
        task_id="task-0001",
        revision=1,
        attempt_id=1,
        outcome=outcome,
        hard_status=hard_status,
        action=action,
        interval=interval,
        unit=unit,
        rule_bundle=rule_bundle,
    )


def _review(
    *facts: EvidenceFact, publishable: bool = True
) -> EvidenceReview:
    return EvidenceReview(facts=facts, problems=(), publishable=publishable)


_COMPARISON = MergeDecision(
    "coordinate", "cross-entry conflict on the same scope; coordination required"
)


def test_dispute_key() -> None:
    first = _revision("exp-000001", evidence_refs=("evidence-00001",))
    second = _revision(
        "exp-000002",
        evidence_refs=("evidence-00002",),
        claim="保持原间距，不主动退让",
    )
    positive = _fact("evidence-00001")
    negative = _fact(
        "evidence-00002", outcome="failed", hard_status="REJECTED"
    )
    evidence = _review(positive, negative)

    decision = open_dispute(
        _COMPARISON,
        (first, second),
        evidence,
        (),
        snapshot_id="snap-0001",
        commit_id="commit-0001",
    )

    assert decision.status == "registered"
    assert decision.learn_coordination is True
    assert decision.dispute is not None
    dispute = decision.dispute
    assert dispute.key.revisions == ("exp-000001@1", "exp-000002@1")
    assert dispute.key.scope.action == "retreat_right_edge"
    assert dispute.key.scope.interval == (0, 18)
    assert dispute.key.scope.rule_bundle == "asap7-config-a"
    assert dispute.key.scope.unit == "dbu"
    assert dispute.key.evidence == ("evidence-00001", "evidence-00002")
    assert dispute.claims == (
        "退让单片金属前先核对有效边",
        "保持原间距，不主动退让",
    )
    assert dispute.reason == _COMPARISON.reason
    assert dispute.snapshot_id == "snap-0001"
    assert dispute.commit_id == "commit-0001"

    reordered = _review(negative, positive)
    resent = open_dispute(
        _COMPARISON, (second, first), reordered, (dispute,)
    )
    assert resent.status == "duplicate"
    assert resent.learn_coordination is False
    assert resent.dispute == dispute
    assert len({dispute.dispute_id, resent.dispute.dispute_id}) == 1

    updated_evidence = EvidenceFact(
        evidence_id="evidence-00003",
        run_id="run-0002",
        task_id="task-0002",
        revision=1,
        attempt_id=1,
        outcome="repaired",
        hard_status="PASSED",
        action="retreat_right_edge",
        interval=(0, 18),
        unit="dbu",
        rule_bundle="asap7-config-a",
    )
    updated_first = _revision(
        "exp-000001",
        revision=2,
        previous_revision=1,
        evidence_refs=("evidence-00001", "evidence-00003"),
    )
    reopened = open_dispute(
        _COMPARISON,
        (updated_first, second),
        _review(positive, negative, updated_evidence),
        (dispute,),
    )
    assert reopened.status == "registered"
    assert reopened.learn_coordination is True
    assert reopened.dispute is not None
    assert reopened.dispute.dispute_id != dispute.dispute_id
    assert reopened.dispute.key.evidence == (
        "evidence-00001",
        "evidence-00002",
        "evidence-00003",
    )


@pytest.mark.parametrize(
    ("evidence", "comparison"),
    [
        pytest.param(
            _review(_fact("evidence-00001"), _fact("evidence-00002")),
            _COMPARISON,
            id="both-positive-same-action",
        ),
        pytest.param(
            _review(
                _fact("evidence-00001"),
                _fact("evidence-00002", action="shift_left_route"),
            ),
            _COMPARISON,
            id="two-legitimate-actions",
        ),
        pytest.param(
            _review(
                _fact("evidence-00001"),
                _fact("evidence-00002", outcome="failed", hard_status="ERROR"),
            ),
            _COMPARISON,
            id="technical-failure",
        ),
        pytest.param(
            EvidenceReview(
                facts=(
                    _fact("evidence-00001"),
                    _fact(
                        "evidence-00002", outcome="failed", hard_status="REJECTED"
                    ),
                ),
                problems=(
                    EvidenceProblem(
                        "evidence-00002",
                        "rehearsal",
                        "rehearsal evidence cannot support publication",
                    ),
                ),
                publishable=False,
            ),
            _COMPARISON,
            id="rehearsal-guess",
        ),
        pytest.param(
            _review(
                _fact("evidence-00001"),
                _fact("evidence-00002", outcome="failed", hard_status="REJECTED"),
            ),
            MergeDecision("reject", "retry budget exhausted; deferred to next batch"),
            id="retry-exhausted",
        ),
    ],
)
def test_no_false_dispute(
    evidence: EvidenceReview, comparison: MergeDecision
) -> None:
    first = _revision("exp-000001", evidence_refs=("evidence-00001",))
    second = _revision(
        "exp-000002",
        evidence_refs=("evidence-00002",),
        claim="保持原间距，不主动退让",
    )

    decision = open_dispute(comparison, (first, second), evidence, ())

    assert decision.status == "no_dispute"
    assert decision.dispute is None
    assert decision.learn_coordination is False


def test_retry_failure_keeps_dispute() -> None:
    first = _revision("exp-000001", evidence_refs=("evidence-00001",))
    second = _revision(
        "exp-000002",
        evidence_refs=("evidence-00002",),
        claim="保持原间距，不主动退让",
    )
    registered = open_dispute(
        _COMPARISON,
        (first, second),
        _review(
            _fact("evidence-00001"),
            _fact("evidence-00002", outcome="failed", hard_status="REJECTED"),
        ),
        (),
    )
    assert registered.dispute is not None
    dispute = registered.dispute

    failed = open_dispute(
        _COMPARISON,
        (first, second),
        _review(
            _fact("evidence-00001"),
            _fact("evidence-00002", outcome="failed", hard_status="ERROR"),
        ),
        (dispute,),
    )

    assert failed.status == "no_dispute"
    assert failed.dispute is None
    assert dispute.status == "open"


def test_unrelated_revision_does_not_duplicate_dispute() -> None:
    first = _revision("exp-000001", evidence_refs=("evidence-00001",))
    second = _revision(
        "exp-000002",
        evidence_refs=("evidence-00002",),
        claim="保持原间距，不主动退让",
    )
    unrelated = _revision(
        "exp-000003",
        evidence_refs=("evidence-00009",),
        claim="另一动作说明",
    )
    evidence = _review(
        _fact("evidence-00001"),
        _fact("evidence-00002", outcome="failed", hard_status="REJECTED"),
        _fact("evidence-00009", action="shift_left_route"),
    )
    registered = open_dispute(_COMPARISON, (first, second), evidence, ())
    assert registered.dispute is not None

    resent = open_dispute(
        _COMPARISON, (first, second, unrelated), evidence, (registered.dispute,)
    )

    assert resent.status == "duplicate"
    assert resent.dispute == registered.dispute
    assert resent.dispute is not None
    assert resent.dispute.key.revisions == ("exp-000001@1", "exp-000002@1")


def test_not_affecting_recommendation() -> None:
    recommended = _revision("exp-000001", evidence_refs=("evidence-00001",))
    pending = _revision(
        "exp-000002",
        status="pending",
        evidence_refs=("evidence-00002",),
        claim="保持原间距，不主动退让",
    )
    retired = _revision(
        "exp-000003",
        status="retired",
        evidence_refs=("evidence-00003",),
        claim="已退役旧说法",
    )
    evidence = _review(
        _fact("evidence-00001"),
        _fact("evidence-00002", outcome="failed", hard_status="REJECTED"),
        _fact("evidence-00003", outcome="failed", hard_status="REJECTED"),
    )

    mixed = open_dispute(_COMPARISON, (recommended, pending, retired), evidence, ())
    assert mixed.status == "registered"
    assert mixed.dispute is not None
    assert mixed.dispute.key.revisions == ("exp-000001@1", "exp-000002@1")

    pending_only = open_dispute(_COMPARISON, (pending, retired), evidence, ())
    assert pending_only.status == "no_dispute"
    assert pending_only.dispute is None
    assert pending_only.learn_coordination is False
