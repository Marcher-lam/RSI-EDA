"""L20: resolve the effective recommended range during a dispute."""

from collections.abc import Sequence

import pytest

from rsi_eda.memory.dispute import Dispute, open_dispute
from rsi_eda.memory.evidence import EvidenceFact, EvidenceReview
from rsi_eda.memory.overlap import Scope
from rsi_eda.memory.rebase import MergeDecision
from rsi_eda.memory.resolution import ResolutionProposal, resolve_dispute
from rsi_eda.memory.revision import (
    FactRegistry,
    FactSpec,
    Revision,
    revision_to_json,
    validate_revision,
)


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
        unit="dbu",
        rule_bundle="asap7-config-a",
    )


def _review(*facts: EvidenceFact, publishable: bool = True) -> EvidenceReview:
    return EvidenceReview(facts=facts, problems=(), publishable=publishable)


def _dispute(interval: tuple[int, int] = (0, 18)) -> Dispute:
    first = _revision("exp-000001", evidence_refs=("evidence-00001",))
    second = _revision(
        "exp-000002",
        evidence_refs=("evidence-00002",),
        claim="保持原间距，不主动退让",
    )
    comparison = MergeDecision(
        "coordinate", "cross-entry conflict on the same scope; coordination required"
    )
    decision = open_dispute(
        comparison,
        (first, second),
        _review(
            _fact("evidence-00001", interval=interval),
            _fact(
                "evidence-00002",
                interval=interval,
                outcome="failed",
                hard_status="REJECTED",
            ),
        ),
        (),
        snapshot_id="snap-0001",
        commit_id="commit-0001",
    )
    assert decision.dispute is not None
    return decision.dispute


def _current(interval: tuple[int, int] | None = (0, 36)) -> Scope:
    return Scope(
        revision=_revision("exp-000001"),
        action="retreat_right_edge",
        action_object="right_route",
        interval=interval,
        protections=("keep_connection",),
    )


def test_split_overlap() -> None:
    dispute = _dispute()
    evidence = _review(
        _fact("evidence-00001"),
        _fact("evidence-00002", outcome="failed", hard_status="REJECTED"),
    )
    proposal = ResolutionProposal(operation="split", reason="按区间拆分争议范围")

    plan = resolve_dispute(dispute, _current((0, 36)), proposal, evidence)

    assert plan.outcome == "split"
    assert plan.reason
    assert len(plan.entries) == 2
    pending = [entry for entry in plan.entries if entry.status == "pending"]
    recommended = [entry for entry in plan.entries if entry.status == "recommended"]
    assert len(pending) == 1 and len(recommended) == 1
    assert pending[0].interval == (0, 18)
    assert pending[0].revision.status == "pending"
    assert recommended[0].interval == (18, 36)
    assert recommended[0].revision.status == "recommended"
    for entry in plan.entries:
        assert entry.source_experience_id == "exp-000001"
        assert entry.source_revision == 1
        assert entry.revision.experience_id == entry.experience_id
        assert entry.revision.experience_id != "exp-000001"
        assert entry.revision.revision == 1
        assert entry.revision.previous_revision is None
        assert entry.revision.guidance == _revision("exp-000001").guidance
        assert entry.revision.evidence_refs == ("evidence-00001",)
        assert entry.revision.match.interval == entry.interval
        rebuilt = validate_revision(revision_to_json(entry.revision), _registry())
        assert rebuilt == entry.revision
    ids = {entry.experience_id for entry in plan.entries}
    assert len(ids) == 2
    assert plan.proposition.scope == dispute.key.scope
    assert plan.proposition.open_facts == ("gap_dbu",)
    assert plan.proposition.evidence == ("evidence-00001", "evidence-00002")
    assert plan.proposition.statement
    assert plan.retired == (("exp-000001", 1),)

    repeated = resolve_dispute(dispute, _current((0, 36)), proposal, evidence)
    assert [entry.experience_id for entry in repeated.entries] == [
        entry.experience_id for entry in plan.entries
    ]


@pytest.mark.parametrize(
    ("current", "proposal", "evidence", "keyword"),
    [
        pytest.param(
            _current((0, 18)),
            ResolutionProposal(operation="split", reason="试图拆分但无剩余范围"),
            _review(
                _fact("evidence-00001"),
                _fact("evidence-00002", outcome="failed", hard_status="REJECTED"),
            ),
            "separable boundary",
            id="whole-range-disputed",
        ),
        pytest.param(
            _current(None),
            ResolutionProposal(operation="split", reason="缺少区间无法证明边界"),
            _review(
                _fact("evidence-00001"),
                _fact("evidence-00002", outcome="failed", hard_status="REJECTED"),
            ),
            "separable boundary",
            id="missing-interval",
        ),
        pytest.param(
            _current((0, 36)),
            ResolutionProposal(operation="reject", reason="拒绝新提案"),
            _review(
                _fact("evidence-00001"),
                _fact("evidence-00002", outcome="failed", hard_status="REJECTED"),
            ),
            "does not authorize",
            id="rejected-proposal",
        ),
        pytest.param(
            _current((0, 36)),
            ResolutionProposal(operation="split", reason="证据不足仍拆分"),
            _review(
                _fact("evidence-00001"),
                _fact("evidence-00002", outcome="failed", hard_status="REJECTED"),
                publishable=False,
            ),
            "evidence is insufficient",
            id="insufficient-evidence",
        ),
        pytest.param(
            _current((0, 36)),
            ResolutionProposal(operation="split", reason="证据范围不符仍拆分"),
            _review(
                _fact("evidence-00001", action="shift_left_route"),
                _fact(
                    "evidence-00002",
                    action="shift_left_route",
                    outcome="failed",
                    hard_status="REJECTED",
                ),
            ),
            "evidence is insufficient",
            id="scope-mismatch-evidence",
        ),
        pytest.param(
            _current((0, 36)),
            ResolutionProposal(operation="split", reason="证据方向不相反仍拆分"),
            _review(
                _fact("evidence-00001"),
                _fact("evidence-00002"),
            ),
            "evidence is insufficient",
            id="non-opposing-evidence",
        ),
    ],
)
def test_pause_all(
    current: Scope,
    proposal: ResolutionProposal,
    evidence: EvidenceReview,
    keyword: str,
) -> None:
    dispute = _dispute()

    plan = resolve_dispute(dispute, current, proposal, evidence)

    assert plan.outcome == "pause"
    assert keyword in plan.reason
    assert plan.retired == ()
    assert len(plan.entries) == 1
    entry = plan.entries[0]
    assert entry.status == "pending"
    assert entry.revision.status == "pending"
    assert entry.experience_id == "exp-000001"
    assert entry.revision.experience_id == "exp-000001"
    assert entry.revision.revision == 2
    assert entry.revision.previous_revision == 1
    assert entry.source_experience_id == "exp-000001"
    assert entry.source_revision == 1
    assert entry.interval == current.interval
    if current.interval is not None:
        assert entry.revision.match.interval == current.interval
    assert all(item.status != "recommended" for item in plan.entries)
    assert plan.proposition.scope == dispute.key.scope
    assert plan.proposition.open_facts == ("gap_dbu",)


def test_retired_not_revived() -> None:
    dispute = _dispute()
    retired = Scope(
        revision=_revision("exp-000001", status="retired"),
        action="retreat_right_edge",
        action_object="right_route",
        interval=(0, 36),
        protections=("keep_connection",),
    )
    evidence = _review(
        _fact("evidence-00001"),
        _fact("evidence-00002", outcome="failed", hard_status="REJECTED"),
    )

    plan = resolve_dispute(
        dispute,
        retired,
        ResolutionProposal(operation="split", reason="尝试拆分已退役条目"),
        evidence,
    )

    assert plan.outcome == "pause"
    assert plan.entries == ()
    assert plan.retired == ()
    assert "retired" in plan.reason
