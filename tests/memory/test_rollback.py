"""L15: rollback creates a new commit and keeps running bindings intact."""

from pathlib import Path

from rsi_eda.memory.commit import Settlement
from rsi_eda.memory.event_lookup import AuditLog, lookup_event
from rsi_eda.memory.genesis import initialize
from rsi_eda.memory.history import (
    Commit,
    CommitChain,
    Pointer,
    build_commit,
    commit_bytes,
    pointer_bytes,
    read_history,
    read_pointer,
)
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.request import RequestIdentity
from rsi_eda.memory.revision import (
    FactRegistry,
    FactSpec,
    Revision,
    revision_to_bytes,
    validate_revision,
)
from rsi_eda.memory.rollback import RollbackPolicy, rollback
from rsi_eda.memory.snapshot import (
    SnapshotRef,
    manifest_bytes,
    snapshot_manifest,
    verify_snapshot,
)
from rsi_eda.memory.writer import WriterPolicy

PUBLISHER = "runtime-publisher"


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
    previous: int | None = None,
    claim: str,
) -> Revision:
    entry: dict[str, object] = {
        "format_version": 1,
        "experience_id": experience_id,
        "revision": revision,
        "previous_revision": previous,
        "status": "recommended",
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
        "evidence_refs": ["evidence-00001"],
        "change_reason": "修订经验",
    }
    return validate_revision(entry, _registry())


def _publish(
    store: ObjectStore,
    *,
    parent: str,
    parent_snapshot: str,
    revision: Revision,
    event_id: str,
    digest: str,
) -> tuple[Commit, SnapshotRef]:
    rev_ref = store.store(
        ObjectIdentity("experience", revision.experience_id, revision.revision),
        revision_to_bytes(revision),
    )
    manifest = snapshot_manifest(
        parent_snapshot_id=parent_snapshot,
        entries=[
            {
                "experience_id": revision.experience_id,
                "revision": revision.revision,
                "path": rev_ref.relative_path,
                "sha256": rev_ref.sha256,
            }
        ],
    )
    snapshot_id = manifest["snapshot_id"]
    assert isinstance(snapshot_id, str)
    snap_ref = store.store(
        ObjectIdentity("snapshot", snapshot_id), manifest_bytes(manifest)
    )
    snapshot_ref = SnapshotRef(snapshot_id=snapshot_id, sha256=snap_ref.sha256)
    commit = build_commit(
        parent_commit_id=parent,
        operation="publish",
        snapshot_id=snapshot_id,
        snapshot_sha256=snap_ref.sha256,
        event_id=event_id,
        request_digest=digest,
        timestamp="2026-12-25T00:00:00+00:00",
        reason=f"publish {revision.revision}",
    )
    store.store(ObjectIdentity("commit", commit.commit_id), commit_bytes(commit))
    return commit, snapshot_ref


def _two_revisions(
    tmp_path: Path,
) -> tuple[
    Path,
    ObjectStore,
    Commit,
    SnapshotRef,
    Commit,
    SnapshotRef,
    Pointer,
]:
    root = tmp_path / "memory"
    binding = initialize(root, PUBLISHER, _registry())
    store = ObjectStore(root)
    empty_snapshot = SnapshotRef(binding.snapshot_id, binding.snapshot_sha256)
    rev1 = _revision("exp-000001", claim="第一条")
    c1, s1 = _publish(
        store,
        parent=binding.genesis_commit_id,
        parent_snapshot=empty_snapshot.snapshot_id,
        revision=rev1,
        event_id="event-0001",
        digest="a" * 64,
    )
    rev2 = _revision("exp-000001", revision=2, previous=1, claim="第二条")
    c2, s2 = _publish(
        store,
        parent=c1.commit_id,
        parent_snapshot=s1.snapshot_id,
        revision=rev2,
        event_id="event-0002",
        digest="b" * 64,
    )
    pointer = Pointer(
        format_version=1,
        commit_id=c2.commit_id,
        snapshot_id=s2.snapshot_id,
        sha256=s2.sha256,
    )
    (root / "current.json").write_bytes(pointer_bytes(pointer))
    return root, store, c1, s1, c2, s2, pointer


def _policy() -> RollbackPolicy:
    return RollbackPolicy(
        publisher=PUBLISHER,
        writer=WriterPolicy(registered=(PUBLISHER,), lock_timeout_ms=100),
        registry=_registry(),
    )


def test_rollback_commit(tmp_path: Path) -> None:
    root, store, c1, s1, c2, s2, s2_pointer = _two_revisions(tmp_path)
    identity = RequestIdentity(
        event_id="event-0003",
        request_digest="c" * 64,
        original_base=c2.commit_id,
    )

    settlement = rollback(store, identity, s1, _policy())

    assert isinstance(settlement, Settlement)
    assert settlement.status == "ROLLED_BACK"
    assert settlement.commit_id is not None
    assert settlement.commit_id != c1.commit_id
    assert settlement.snapshot_id == s1.snapshot_id
    pointer = read_pointer(store)
    assert pointer.commit_id == settlement.commit_id
    assert pointer.snapshot_id == s1.snapshot_id
    chain = read_history(store, pointer)
    assert chain.head.operation == "rollback"
    assert chain.head.parent_commit_id == c2.commit_id
    assert chain.head.snapshot_id == s1.snapshot_id
    assert [commit.commit_id for commit in chain.commits] == [
        settlement.commit_id,
        c2.commit_id,
        c1.commit_id,
        chain.commits[-1].commit_id,
    ]
    assert chain.commits[-1].parent_commit_id is None

    s2_chain = read_history(store, s2_pointer)
    assert s2_chain.head.commit_id == c2.commit_id
    assert s2_chain.head.snapshot_id == s2.snapshot_id
    s2_snapshot = verify_snapshot(store, s2, _registry())
    assert s2_snapshot.snapshot_id == s2.snapshot_id
    assert s2_snapshot.entries[0].value.guidance.claim == "第二条"

    replay = rollback(store, identity, s1, _policy())
    assert replay.status == "ROLLED_BACK"
    assert replay.replayed is True
    assert replay.commit_id == settlement.commit_id
    assert read_pointer(store).commit_id == settlement.commit_id
    assert len(read_history(store, read_pointer(store)).commits) == 4

    committed = lookup_event(
        read_history(store, read_pointer(store)),
        AuditLog(root),
        RequestIdentity(
            event_id="event-0001",
            request_digest="a" * 64,
            original_base="0" * 64,
        ),
    )
    assert committed.outcome == "REPLAYED"
    assert committed.commit_id == c1.commit_id
    assert read_pointer(store).commit_id == settlement.commit_id

    orphan_manifest = snapshot_manifest(
        parent_snapshot_id=s1.snapshot_id, entries=[]
    )
    orphan_id = orphan_manifest["snapshot_id"]
    assert isinstance(orphan_id, str)
    orphan_ref = store.store(
        ObjectIdentity("snapshot", orphan_id), manifest_bytes(orphan_manifest)
    )
    orphan_identity = RequestIdentity(
        event_id="event-0004",
        request_digest="d" * 64,
        original_base=settlement.commit_id,
    )
    orphan = rollback(
        store, orphan_identity, SnapshotRef(orphan_id, orphan_ref.sha256), _policy()
    )
    assert orphan.status == "REJECTED"
    assert "history" in orphan.reason or "effective" in orphan.reason
    assert read_pointer(store).commit_id == settlement.commit_id


def test_rollback_tamper(tmp_path: Path) -> None:
    root, store, c1, s1, c2, s2, _ = _two_revisions(tmp_path)
    target = root / "experiences" / "exp-000001" / "rev-1.json"
    target.write_bytes(b'{"tampered":true}')
    identity = RequestIdentity(
        event_id="event-0005",
        request_digest="e" * 64,
        original_base=c2.commit_id,
    )

    settlement = rollback(store, identity, s1, _policy())

    assert settlement.status == "REJECTED"
    assert settlement.commit_id is None
    assert settlement.snapshot_id is None
    assert settlement.reason != ""
    pointer = read_pointer(store)
    assert pointer.commit_id == c2.commit_id
    assert pointer.snapshot_id == s2.snapshot_id
    chain = read_history(store, pointer)
    assert len(chain.commits) == 3
    assert chain.head.commit_id == c2.commit_id
    assert len(list((root / "commits").glob("*.json"))) == 3
    records = AuditLog(root).for_event("event-0005")
    assert any(record.status == "REJECTED" for record in records)
