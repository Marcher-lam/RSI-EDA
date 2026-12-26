"""L18: three-way comparison of a stale proposal against the current set."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from rsi_eda.memory.evidence import EvidenceFact, EvidenceReview
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.rebase import rebase
from rsi_eda.memory.revision import (
    FactRegistry,
    FactSpec,
    Revision,
    revision_to_bytes,
    validate_revision,
)
from rsi_eda.memory.snapshot import (
    Snapshot,
    SnapshotRef,
    manifest_bytes,
    snapshot_manifest,
    verify_snapshot,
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
        rule_bundles=frozenset({"asap7-config-a", "asap7-config-b"}),
    )


def _revision(
    experience_id: str,
    *,
    revision: int = 1,
    previous_revision: int | None = None,
    status: str = "recommended",
    min_gap: int = 4,
    evidence_refs: Sequence[str] = ("evidence-00001",),
    claim: str = "退让单片金属前先核对有效边",
    procedure: Sequence[str] = ("查询有效边",),
    rule_bundle: str = "asap7-config-a",
) -> Revision:
    entry: dict[str, object] = {
        "format_version": 1,
        "experience_id": experience_id,
        "revision": revision,
        "previous_revision": previous_revision,
        "status": status,
        "match": {
            "rule_bundle": rule_bundle,
            "physical_relation": "spacing",
            "topology": "same_net_overlapping_metal",
            "required_observations": [
                {"fact": "gap_dbu", "operator": "gte", "value": min_gap, "unit": "dbu"}
            ],
        },
        "guidance": {
            "claim": claim,
            "procedure": list(procedure),
            "recheck": ["目标间距"],
        },
        "skill_refs": [],
        "evidence_refs": list(evidence_refs),
        "change_reason": "追加证据",
    }
    return validate_revision(entry, _registry())


def _evidence(*refs: str, rule_bundle: str = "asap7-config-a") -> EvidenceReview:
    facts = tuple(
        EvidenceFact(
            evidence_id=ref,
            run_id="run-0001",
            task_id="task-0001",
            revision=1,
            attempt_id=1,
            outcome="repaired",
            hard_status="PASSED",
            action="retreat_right_edge",
            interval=(0, 18),
            unit="dbu",
            rule_bundle=rule_bundle,
        )
        for ref in refs
    )
    return EvidenceReview(facts=facts, problems=(), publishable=bool(facts))


def _snapshot(tmp_path: Path, name: str, revisions: Sequence[Revision]) -> Snapshot:
    store = ObjectStore(tmp_path / name)
    entries: list[dict[str, object]] = []
    for value in revisions:
        ref = store.store(
            ObjectIdentity("experience", value.experience_id, value.revision),
            revision_to_bytes(value),
        )
        entries.append(
            {
                "experience_id": value.experience_id,
                "revision": value.revision,
                "path": ref.relative_path,
                "sha256": ref.sha256,
            }
        )
    manifest = snapshot_manifest(parent_snapshot_id=None, entries=entries)
    snapshot_id = manifest["snapshot_id"]
    assert isinstance(snapshot_id, str)
    ref = store.store(
        ObjectIdentity("snapshot", snapshot_id), manifest_bytes(manifest)
    )
    return verify_snapshot(store, SnapshotRef(snapshot_id, ref.sha256), _registry())


def test_merge_subset(tmp_path: Path) -> None:
    original_revision = _revision("exp-000001", min_gap=4)
    narrowed = _revision(
        "exp-000001",
        revision=2,
        previous_revision=1,
        min_gap=8,
        evidence_refs=("evidence-00001",),
    )
    original = _snapshot(tmp_path, "original", [original_revision])
    current = _snapshot(tmp_path, "current", [narrowed])
    intent = _revision(
        "exp-000001",
        revision=2,
        previous_revision=1,
        min_gap=4,
        evidence_refs=("evidence-00001", "evidence-00002"),
    )

    decision = rebase(
        original, current, intent, _evidence("evidence-00001", "evidence-00002")
    )

    assert decision.outcome == "merge_evidence"
    assert decision.reason
    assert decision.added_evidence == ("evidence-00002",)
    assert decision.revision is not None
    merged = decision.revision
    assert merged.revision == 3
    assert merged.previous_revision == 2
    assert merged.status == "recommended"
    assert merged.match == narrowed.match
    assert merged.match != intent.match
    assert merged.guidance == narrowed.guidance
    assert merged.evidence_refs == ("evidence-00001", "evidence-00002")
    assert merged.change_reason == intent.change_reason

    covered = _revision(
        "exp-000001",
        revision=2,
        previous_revision=1,
        min_gap=4,
        evidence_refs=("evidence-00001",),
    )
    exhausted = rebase(original, current, covered, _evidence("evidence-00001"))

    assert exhausted.outcome == "no_update"
    assert exhausted.revision is None
    assert exhausted.added_evidence == ()

    base_evidence = _evidence("evidence-00001", "evidence-00002")
    opposite_evidence = EvidenceReview(
        facts=(
            base_evidence.facts[0],
            replace(
                base_evidence.facts[1], outcome="failed", hard_status="REJECTED"
            ),
        ),
        problems=(),
        publishable=True,
    )
    contrary = rebase(original, current, intent, opposite_evidence)

    assert contrary.outcome == "coordinate"
    assert contrary.revision is None
    assert contrary.added_evidence == ()


@pytest.mark.parametrize(
    ("original_revision", "current_revision", "intent", "outcome", "keyword"),
    [
        pytest.param(
            _revision("exp-000001"),
            _revision(
                "exp-000001", revision=2, previous_revision=1, status="retired"
            ),
            _revision(
                "exp-000001",
                revision=2,
                previous_revision=1,
                evidence_refs=("evidence-00001", "evidence-00002"),
            ),
            "reject",
            "retired",
            id="restore-retired",
        ),
        pytest.param(
            _revision("exp-000001"),
            _revision(
                "exp-000001",
                revision=2,
                previous_revision=1,
                procedure=("查询有效边", "预演"),
            ),
            _revision(
                "exp-000001",
                revision=2,
                previous_revision=1,
                procedure=("查询有效边", "直接移动"),
            ),
            "coordinate",
            "coordination",
            id="change-action",
        ),
        pytest.param(
            _revision("exp-000001", rule_bundle="asap7-config-a"),
            _revision(
                "exp-000001",
                revision=2,
                previous_revision=1,
                rule_bundle="asap7-config-b",
            ),
            _revision(
                "exp-000001",
                revision=2,
                previous_revision=1,
                rule_bundle="asap7-config-a",
                evidence_refs=("evidence-00001", "evidence-00002"),
            ),
            "reject",
            "rule",
            id="incompatible-rule-bundle",
        ),
    ],
)
def test_no_resurrection(
    tmp_path: Path,
    original_revision: Revision,
    current_revision: Revision,
    intent: Revision,
    outcome: str,
    keyword: str,
) -> None:
    original = _snapshot(tmp_path, "original", [original_revision])
    current = _snapshot(tmp_path, "current", [current_revision])

    decision = rebase(
        original, current, intent, _evidence("evidence-00001", "evidence-00002")
    )

    assert decision.outcome == outcome
    assert decision.revision is None
    assert decision.added_evidence == ()
    assert keyword in decision.reason.lower()


def test_replay_unrelated_update(tmp_path: Path) -> None:
    first = _revision("exp-000001")
    unrelated = _revision("exp-000002", min_gap=16)
    original = _snapshot(tmp_path, "original", [first])
    current = _snapshot(tmp_path, "current", [first, unrelated])
    intent = _revision(
        "exp-000001",
        revision=2,
        previous_revision=1,
        claim="退让单片金属不保证合并后的有效边等量退让",
        procedure=("查询有效边", "预演后复测同一区间"),
    )

    decision = rebase(original, current, intent, _evidence("evidence-00001"))

    assert decision.outcome == "apply"
    assert decision.revision == intent
    assert decision.revision is not None
    assert decision.revision.experience_id == "exp-000001"
    assert decision.added_evidence == ()
    assert "revalidated" in decision.reason


def test_cross_entry_conflict(tmp_path: Path) -> None:
    original = _snapshot(tmp_path, "original", [_revision("exp-000001")])
    peer = _revision("exp-000002", claim="保持原间距")
    current = _snapshot(tmp_path, "current", [_revision("exp-000001"), peer])
    intent = _revision(
        "exp-000001",
        revision=2,
        previous_revision=1,
        claim="退让单片金属不保证合并后的有效边等量退让",
    )

    decision = rebase(original, current, intent, _evidence("evidence-00001"))

    assert decision.outcome == "coordinate"
    assert decision.revision is None
    assert "exp-000002" in decision.reason


def test_overlapping_peer_conflict(tmp_path: Path) -> None:
    original = _snapshot(tmp_path, "original", [_revision("exp-000001", min_gap=4)])
    narrowed = _snapshot(
        tmp_path,
        "current",
        [_revision("exp-000001", revision=2, previous_revision=1, min_gap=8)],
    )
    peer = _revision(
        "exp-000002",
        min_gap=4,
        evidence_refs=("evidence-00002",),
        claim="不能退让单片金属",
    )
    base_evidence = _evidence("evidence-00001", "evidence-00002")
    opposite_evidence = EvidenceReview(
        facts=(
            base_evidence.facts[0],
            replace(
                base_evidence.facts[1], outcome="failed", hard_status="REJECTED"
            ),
        ),
        problems=(),
        publishable=True,
    )

    decision = rebase(original, narrowed, peer, opposite_evidence)

    assert decision.outcome == "coordinate"
    assert decision.revision is None
    assert "exp-000001" in decision.reason


def test_apply_new_experience(tmp_path: Path) -> None:
    original = _snapshot(tmp_path, "original", [])
    current = _snapshot(tmp_path, "current", [])
    intent = _revision("exp-000003")

    decision = rebase(original, current, intent, _evidence("evidence-00001"))

    assert decision.outcome == "apply"
    assert decision.revision == intent

    malformed = _revision("exp-000003", revision=2, previous_revision=1)
    rejected = rebase(original, current, malformed, _evidence("evidence-00001"))
    assert rejected.outcome == "reject"
    assert rejected.revision is None


def test_same_scope_evidence_only(tmp_path: Path) -> None:
    original = _snapshot(tmp_path, "original", [_revision("exp-000001")])
    current = _snapshot(
        tmp_path,
        "current",
        [_revision("exp-000001", revision=2, previous_revision=1)],
    )
    intent = _revision(
        "exp-000001",
        revision=2,
        previous_revision=1,
        evidence_refs=("evidence-00001", "evidence-00002"),
    )

    outside = rebase(
        original, current, intent, _evidence("evidence-00001", "evidence-00003")
    )
    assert outside.outcome == "reject"
    assert "outside the sealed review" in outside.reason

    decision = rebase(
        original, current, intent, _evidence("evidence-00001", "evidence-00002")
    )
    assert decision.outcome == "merge_evidence"
    assert decision.revision is not None
    assert decision.revision.revision == 3
    assert decision.revision.evidence_refs == ("evidence-00001", "evidence-00002")
    assert decision.added_evidence == ("evidence-00002",)
