"""L06: idempotent request identity from canonical serialization."""

import pytest

from rsi_eda.memory.evidence import EvidenceFact, EvidenceReview
from rsi_eda.memory.request import (
    RequestConflict,
    RequestIdentity,
    identify_request,
)

EVIDENCE = [
    {
        "evidence_id": "evidence-00001",
        "task_id": "task-7",
        "attempt_id": 1,
        "outcome": "failed",
        "hard_status": "REJECTED",
    }
]


def _proposal(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "operation": "add",
        "reason": "记录同网重叠场景的经验",
        "task_id": "task-7",
        "scope": "same_net_overlapping_metal",
        "citations": ["evidence-00001"],
        "claims": [{"text": "退让单片金属不保证等量退让", "kind": "negative"}],
        "skill_refs": [],
        "temporary_base": "commit-temp-1",
        "candidate_manifest_sha256": "a" * 64,
    }
    data.update(overrides)
    return data


def test_same_request_retry() -> None:
    base = identify_request("event-0001", _proposal(), "commit-0001", EVIDENCE)
    assert isinstance(base, RequestIdentity)
    assert base.event_id == "event-0001"
    assert base.original_base == "commit-0001"
    assert len(base.request_digest) == 64

    retry_proposal = {
        "candidate_manifest_sha256": "b" * 64,
        "temporary_base": "commit-temp-2",
        "skill_refs": [],
        "claims": [{"kind": "negative", "text": "退让单片金属不保证等量退让"}],
        "citations": ["evidence-00001"],
        "scope": "same_net_overlapping_metal",
        "task_id": "task-7",
        "reason": "记录同网重叠场景的经验",
        "operation": "add",
    }
    retry = identify_request("event-0001", retry_proposal, "commit-0001", EVIDENCE)
    assert retry.request_digest == base.request_digest
    assert retry.original_base == "commit-0001"

    same = identify_request(
        "event-0001", retry_proposal, "commit-0001", EVIDENCE, previous=base
    )
    assert same.request_digest == base.request_digest


def test_material_change() -> None:
    base = identify_request("event-0001", _proposal(), "commit-0001", EVIDENCE)

    changed_evidence = identify_request(
        "event-0001",
        _proposal(),
        "commit-0001",
        [
            {
                "evidence_id": "evidence-00001",
                "task_id": "task-7",
                "attempt_id": 1,
                "outcome": "succeeded",
                "hard_status": "PASSED",
            }
        ],
    )
    assert changed_evidence.request_digest != base.request_digest

    changed_base = identify_request("event-0001", _proposal(), "commit-0002", EVIDENCE)
    assert changed_base.request_digest != base.request_digest

    review = EvidenceReview(
        facts=(
            EvidenceFact(
                evidence_id="evidence-00001",
                run_id="run-1",
                task_id="task-7",
                revision=1,
                attempt_id=1,
                outcome="failed",
                hard_status="REJECTED",
                action="translate_x",
                interval=(3, 11),
                unit="dbu",
                rule_bundle="asap7-config-a",
            ),
        ),
        problems=(),
        publishable=True,
    )
    from_review = identify_request(
        "event-0001", _proposal(), "commit-0001", review
    )
    changed_review = EvidenceReview(
        facts=(
            EvidenceFact(
                evidence_id="evidence-00001",
                run_id="run-1",
                task_id="task-7",
                revision=1,
                attempt_id=1,
                outcome="failed",
                hard_status="REJECTED",
                action="translate_x",
                interval=(3, 12),
                unit="dbu",
                rule_bundle="asap7-config-a",
            ),
        ),
        problems=(),
        publishable=True,
    )
    assert (
        identify_request("event-0001", _proposal(), "commit-0001", changed_review)
        .request_digest
        != from_review.request_digest
    )

    with pytest.raises(RequestConflict):
        identify_request(
            "event-0001", _proposal(), "commit-0002", EVIDENCE, previous=base
        )

    fresh = identify_request(
        "event-0002", _proposal(), "commit-0002", EVIDENCE, previous=base
    )
    assert fresh.event_id == "event-0002"
    assert fresh.request_digest != base.request_digest
