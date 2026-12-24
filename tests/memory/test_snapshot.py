"""L08: complete snapshot manifest verification."""

from pathlib import Path

import pytest

from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.revision import (
    FactRegistry,
    FactSpec,
    Revision,
    revision_to_bytes,
    validate_revision,
)
from rsi_eda.memory.snapshot import (
    Snapshot,
    SnapshotError,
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
                operators=("eq", "gte"),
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
) -> Revision:
    entry: dict[str, object] = {
        "format_version": 1,
        "experience_id": experience_id,
        "revision": revision,
        "previous_revision": previous_revision,
        "status": "pending",
        "match": {
            "rule_bundle": "asap7-config-a",
            "physical_relation": "spacing",
            "topology": "same_net_overlapping_metal",
            "required_observations": [
                {"fact": "gap_dbu", "operator": "gte", "value": 4, "unit": "dbu"}
            ],
        },
        "guidance": {
            "claim": "经验命题 " + experience_id,
            "procedure": ["查询有效边"],
            "recheck": ["目标间距"],
        },
        "skill_refs": [],
        "evidence_refs": ["evidence-00001"],
        "change_reason": "新增经验",
    }
    return validate_revision(entry, _registry())


def _write_revision(store: ObjectStore, revision: Revision) -> dict[str, object]:
    ref = store.store(
        ObjectIdentity("experience", revision.experience_id, revision.revision),
        revision_to_bytes(revision),
    )
    return {
        "experience_id": revision.experience_id,
        "revision": revision.revision,
        "path": ref.relative_path,
        "sha256": ref.sha256,
    }


def _write_snapshot(
    store: ObjectStore,
    *,
    parent: str | None,
    entries: list[dict[str, object]],
) -> SnapshotRef:
    manifest = snapshot_manifest(parent_snapshot_id=parent, entries=entries)
    snapshot_id = manifest["snapshot_id"]
    assert isinstance(snapshot_id, str)
    ref = store.store(
        ObjectIdentity("snapshot", snapshot_id), manifest_bytes(manifest)
    )
    return SnapshotRef(snapshot_id=snapshot_id, sha256=ref.sha256)


def test_full_manifest(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "memory")
    registry = _registry()
    parent_entry = _write_revision(store, _revision("exp-000001"))
    parent_ref = _write_snapshot(store, parent=None, entries=[parent_entry])

    child_entry = _write_revision(store, _revision("exp-000002"))
    child_ref = _write_snapshot(store, parent=parent_ref.snapshot_id, entries=[child_entry])

    snapshot = verify_snapshot(store, child_ref, registry)

    assert isinstance(snapshot, Snapshot)
    assert snapshot.snapshot_id == child_ref.snapshot_id
    assert snapshot.sha256 == child_ref.sha256
    assert snapshot.parent_snapshot_id == parent_ref.snapshot_id
    assert [entry.experience_id for entry in snapshot.entries] == ["exp-000002"]
    assert snapshot.entries[0].revision == 1
    assert snapshot.entries[0].path == "experiences/exp-000002/rev-1.json"
    assert snapshot.entries[0].value.guidance.claim == "经验命题 exp-000002"
    assert snapshot.revision_for("exp-000001") is None

    empty_ref = _write_snapshot(store, parent=None, entries=[])
    empty = verify_snapshot(store, empty_ref, registry)
    assert empty.entries == ()


def test_corrupt_member(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "memory")
    registry = _registry()

    entry = _write_revision(store, _revision("exp-000010"))
    duplicate_ref = _write_snapshot(store, parent=None, entries=[entry, dict(entry)])
    with pytest.raises(SnapshotError) as info:
        verify_snapshot(store, duplicate_ref, registry)
    refs = " ".join(problem.ref for problem in info.value.problems)
    assert "exp-000010" in refs
    assert any("duplicate" in problem.reason for problem in info.value.problems)

    member_entry = _write_revision(store, _revision("exp-000011"))
    member_ref = _write_snapshot(store, parent=None, entries=[member_entry])
    target = tmp_path / "memory" / "experiences" / "exp-000011" / "rev-1.json"
    target.write_bytes(b"replaced revision bytes")
    with pytest.raises(SnapshotError) as info:
        verify_snapshot(store, member_ref, registry)
    refs = " ".join(problem.ref for problem in info.value.problems)
    assert "exp-000011" in refs
    assert any("mismatch" in problem.reason for problem in info.value.problems)

    skill_entry = _write_revision(store, _revision("exp-000012"))
    manifest = snapshot_manifest(
        parent_snapshot_id=None,
        entries=[skill_entry],
        skills=[
            {
                "skill_id": "skill-000001",
                "revision": 1,
                "metadata_path": "skills/skill-000001/rev-1.json",
                "sha256": "a" * 64,
                "content_sha256": "b" * 64,
            }
        ],
    )
    snapshot_id = manifest["snapshot_id"]
    assert isinstance(snapshot_id, str)
    skill_blob_ref = store.store(
        ObjectIdentity("snapshot", snapshot_id), manifest_bytes(manifest)
    )
    skill_ref = SnapshotRef(snapshot_id=snapshot_id, sha256=skill_blob_ref.sha256)
    with pytest.raises(SnapshotError) as info:
        verify_snapshot(store, skill_ref, registry)
    refs = " ".join(problem.ref for problem in info.value.problems)
    assert "skill-000001" in refs
    assert any("skill" in problem.reason for problem in info.value.problems)
