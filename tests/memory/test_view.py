"""L22: export a minimal empty or text-only frozen view."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from rsi_eda.memory.evidence import (
    EvidenceFact,
    EvidenceProblem,
    EvidenceReview,
)
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.request import canonical_bytes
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
from rsi_eda.memory.view import (
    ViewError,
    ViewPolicy,
    export_view,
    verify_frozen_view,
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
    rule_bundle: str = "asap7-config-a",
    outcome: str = "succeeded",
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
        action="retreat_right_edge",
        interval=(0, 18),
        unit="dbu",
        rule_bundle=rule_bundle,
    )


def _review(
    *facts: EvidenceFact,
    problems: tuple[EvidenceProblem, ...] = (),
    publishable: bool = True,
) -> EvidenceReview:
    return EvidenceReview(facts=facts, problems=problems, publishable=publishable)


def _snapshot(tmp_path: Path, revisions: Sequence[Revision]) -> Snapshot:
    store = ObjectStore(tmp_path / "memory")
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


def _library_snapshot(tmp_path: Path) -> tuple[Snapshot, EvidenceReview]:
    revisions = (
        _revision("exp-000001", evidence_refs=("evidence-00001",)),
        _revision(
            "exp-000002",
            status="pending",
            evidence_refs=("evidence-00002",),
            claim="待核经验",
        ),
        _revision(
            "exp-000003",
            status="retired",
            evidence_refs=("evidence-00003",),
            claim="已退役经验",
        ),
    )
    evidence = _review(
        _fact("evidence-00001"),
        _fact("evidence-00002"),
        _fact("evidence-00003"),
    )
    return _snapshot(tmp_path, revisions), evidence


def test_text_only_export(tmp_path: Path) -> None:
    snapshot, evidence = _library_snapshot(tmp_path)
    policy = ViewPolicy(
        kind="text", permitted_statuses=("recommended",), policy_version="1"
    )

    view = export_view(snapshot, policy, evidence)

    assert len(view.view_id) == 64
    assert view.kind == "text"
    assert view.source_snapshot_id == snapshot.snapshot_id
    assert view.source_snapshot_sha256 == snapshot.sha256
    assert view.policy_version == "1"
    assert [entry.experience_id for entry in view.entries] == ["exp-000001"]
    assert view.entries[0].revision == 1
    assert view.permitted_revisions == (("exp-000001", 1),)
    assert view.skill_whitelist == ()
    assert [(item.experience_id, item.revision) for item in view.excluded] == [
        ("exp-000002", 1),
        ("exp-000003", 1),
    ]
    assert "pending" in view.excluded[0].reason
    assert "retired" in view.excluded[1].reason
    assert len(view.visible_sha256) == 64
    payload = canonical_bytes(view)
    assert b"experiences/" not in payload
    assert b".gds" not in payload
    assert b"proposal" not in payload
    assert verify_frozen_view(view) == view

    empty_policy = ViewPolicy(kind="empty", policy_version="1")
    empty = export_view(snapshot, empty_policy, evidence)

    assert empty.kind == "empty"
    assert empty.entries == ()
    assert empty.permitted_revisions == ()
    assert empty.skill_whitelist == ()
    assert [(item.experience_id, item.revision) for item in empty.excluded] == [
        ("exp-000001", 1),
        ("exp-000002", 1),
        ("exp-000003", 1),
    ]
    assert empty.view_id != view.view_id
    assert verify_frozen_view(empty) == empty

    tampered = replace(view, entries=())
    with pytest.raises(ViewError):
        verify_frozen_view(tampered)
    retagged = replace(view, view_id=empty.view_id)
    with pytest.raises(ViewError):
        verify_frozen_view(retagged)
    rewritten_audit = replace(
        view,
        excluded=(
            replace(view.excluded[0], reason="tampered audit reason"),
            view.excluded[1],
        ),
    )
    with pytest.raises(ViewError):
        verify_frozen_view(rewritten_audit)

    swapped_entry = replace(
        snapshot.entries[0],
        value=replace(
            snapshot.entries[0].value,
            guidance=replace(
                snapshot.entries[0].value.guidance, claim="不在快照中"
            ),
        ),
    )
    swapped = replace(snapshot, entries=(swapped_entry,) + snapshot.entries[1:])
    with pytest.raises(ViewError):
        export_view(swapped, policy, evidence)


@pytest.mark.parametrize(
    ("evidence", "policy", "keyword"),
    [
        pytest.param(
            _review(_fact("evidence-00001"), publishable=True),
            ViewPolicy(kind="text", permitted_statuses=("recommended",)),
            "missing evidence evidence-00002",
            id="missing-fact-in-excluded",
        ),
        pytest.param(
            _review(
                _fact("evidence-00001"),
                problems=(
                    EvidenceProblem(
                        "evidence-00002",
                        "missing",
                        "evidence not found in sealed archive",
                    ),
                ),
                publishable=False,
            ),
            ViewPolicy(kind="text", permitted_statuses=("recommended",)),
            "evidence not found",
            id="missing-evidence-problem",
        ),
        pytest.param(
            _review(
                _fact("evidence-00001"),
                _fact("evidence-00002", rule_bundle="asap7-config-b"),
                publishable=True,
            ),
            ViewPolicy(kind="text", permitted_statuses=("recommended",)),
            "incompatible rule bundle",
            id="incompatible-rule-bundle-in-excluded",
        ),
        pytest.param(
            _review(_fact("evidence-00001"), publishable=True),
            ViewPolicy(kind="empty"),
            "missing evidence evidence-00002",
            id="missing-fact-in-empty-view",
        ),
        pytest.param(
            _review(
                _fact("evidence-00001"),
                _fact("evidence-00002"),
                publishable=False,
            ),
            ViewPolicy(kind="text", permitted_statuses=("recommended",)),
            "not publishable",
            id="not-publishable-review",
        ),
    ],
)
def test_bad_hidden_dependency(
    tmp_path: Path, evidence: EvidenceReview, policy: ViewPolicy, keyword: str
) -> None:
    snapshot = _snapshot(
        tmp_path,
        (
            _revision("exp-000001", evidence_refs=("evidence-00001",)),
            _revision(
                "exp-000002",
                status="pending",
                evidence_refs=("evidence-00002",),
                claim="待核经验",
            ),
        ),
    )

    with pytest.raises(ViewError) as excinfo:
        export_view(snapshot, policy, evidence)
    assert keyword in str(excinfo.value)
