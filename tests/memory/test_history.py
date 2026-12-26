"""L09: pointer and commit chain verification."""

import json
from pathlib import Path

import pytest

from rsi_eda.memory.history import (
    Commit,
    CommitChain,
    HistoryError,
    Pointer,
    build_commit,
    commit_bytes,
    read_history,
)
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.snapshot import SnapshotRef, manifest_bytes, snapshot_manifest


def _empty_snapshot(store: ObjectStore, *, parent: str | None) -> SnapshotRef:
    manifest = snapshot_manifest(parent_snapshot_id=parent, entries=[])
    snapshot_id = manifest["snapshot_id"]
    assert isinstance(snapshot_id, str)
    ref = store.store(ObjectIdentity("snapshot", snapshot_id), manifest_bytes(manifest))
    return SnapshotRef(snapshot_id=snapshot_id, sha256=ref.sha256)


def _store_commit(store: ObjectStore, commit: Commit) -> Commit:
    store.store(ObjectIdentity("commit", commit.commit_id), commit_bytes(commit))
    return commit


def test_ignore_orphan(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "memory")
    s0 = _empty_snapshot(store, parent=None)
    c0 = _store_commit(
        store,
        build_commit(
            parent_commit_id=None,
            operation="publish",
            snapshot_id=s0.snapshot_id,
            snapshot_sha256=s0.sha256,
            event_id="genesis",
            request_digest="1" * 64,
            timestamp="2026-12-25T00:00:00+00:00",
            reason="genesis",
        ),
    )
    s1 = _empty_snapshot(store, parent=s0.snapshot_id)
    c1 = _store_commit(
        store,
        build_commit(
            parent_commit_id=c0.commit_id,
            operation="publish",
            snapshot_id=s1.snapshot_id,
            snapshot_sha256=s1.sha256,
            event_id="event-0001",
            request_digest="2" * 64,
            timestamp="2026-12-25T00:01:00+00:00",
            reason="publish",
        ),
    )
    pointer = Pointer(
        format_version=1,
        commit_id=c1.commit_id,
        snapshot_id=s1.snapshot_id,
        sha256=s1.sha256,
    )
    s2 = _empty_snapshot(store, parent=s1.snapshot_id)
    orphan = _store_commit(
        store,
        build_commit(
            parent_commit_id=c1.commit_id,
            operation="publish",
            snapshot_id=s2.snapshot_id,
            snapshot_sha256=s2.sha256,
            event_id="event-0002",
            request_digest="3" * 64,
            timestamp="2026-12-25T00:02:00+00:00",
            reason="orphan",
        ),
    )
    assert orphan.commit_id != c1.commit_id

    chain = read_history(store, pointer)

    assert isinstance(chain, CommitChain)
    assert chain.head == c1
    assert chain.head.commit_id == pointer.commit_id
    assert [commit.commit_id for commit in chain.commits] == [
        c1.commit_id,
        c0.commit_id,
    ]
    assert chain.by_event("event-0002") == ()
    assert chain.pointer == pointer


def test_broken_history(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path / "memory")
    s0 = _empty_snapshot(store, parent=None)

    missing = _store_commit(
        store,
        build_commit(
            parent_commit_id="commit-missing",
            operation="publish",
            snapshot_id=s0.snapshot_id,
            snapshot_sha256=s0.sha256,
            event_id="event-0003",
            request_digest="4" * 64,
            timestamp="2026-12-25T00:03:00+00:00",
            reason="dangling parent",
        ),
    )
    with pytest.raises(HistoryError) as info:
        read_history(
            store,
            Pointer(
                format_version=1,
                commit_id=missing.commit_id,
                snapshot_id=s0.snapshot_id,
                sha256=s0.sha256,
            ),
        )
    assert any("missing" in problem.reason for problem in info.value.problems)

    cycle_a = Commit(
        format_version=1,
        commit_id="commit-a",
        parent_commit_id="commit-b",
        operation="publish",
        snapshot_id=s0.snapshot_id,
        snapshot_sha256=s0.sha256,
        event_id="event-0004",
        request_digest="5" * 64,
        timestamp="2026-12-25T00:04:00+00:00",
        reason="cycle a",
    )
    cycle_b = Commit(
        format_version=1,
        commit_id="commit-b",
        parent_commit_id="commit-a",
        operation="publish",
        snapshot_id=s0.snapshot_id,
        snapshot_sha256=s0.sha256,
        event_id="event-0005",
        request_digest="6" * 64,
        timestamp="2026-12-25T00:05:00+00:00",
        reason="cycle b",
    )
    _store_commit(store, cycle_a)
    _store_commit(store, cycle_b)
    with pytest.raises(HistoryError) as info:
        read_history(
            store,
            Pointer(
                format_version=1,
                commit_id="commit-a",
                snapshot_id=s0.snapshot_id,
                sha256=s0.sha256,
            ),
        )
    assert any("cycle" in problem.reason for problem in info.value.problems)

    genesis = _store_commit(
        store,
        build_commit(
            parent_commit_id=None,
            operation="publish",
            snapshot_id=s0.snapshot_id,
            snapshot_sha256=s0.sha256,
            event_id="genesis",
            request_digest="7" * 64,
            timestamp="2026-12-25T00:06:00+00:00",
            reason="genesis",
        ),
    )
    s1 = _empty_snapshot(store, parent=s0.snapshot_id)
    with pytest.raises(HistoryError) as info:
        read_history(
            store,
            Pointer(
                format_version=1,
                commit_id=genesis.commit_id,
                snapshot_id=s1.snapshot_id,
                sha256=s1.sha256,
            ),
        )
    assert any(
        "pointer" in problem.reason or "snapshot" in problem.reason
        for problem in info.value.problems
    )

    child = _store_commit(
        store,
        build_commit(
            parent_commit_id=genesis.commit_id,
            operation="publish",
            snapshot_id=s1.snapshot_id,
            snapshot_sha256=s1.sha256,
            event_id="event-0006",
            request_digest="8" * 64,
            timestamp="2026-12-25T00:07:00+00:00",
            reason="publish",
        ),
    )
    pointer = Pointer(
        format_version=1,
        commit_id=child.commit_id,
        snapshot_id=s1.snapshot_id,
        sha256=s1.sha256,
    )
    assert len(read_history(store, pointer).commits) == 2

    commit_path = store.root / "commits" / f"{child.commit_id}.json"
    record = json.loads(commit_path.read_bytes())
    record["parent_commit_id"] = None
    commit_path.write_text(json.dumps(record))
    with pytest.raises(HistoryError) as info:
        read_history(store, pointer)
    assert any(
        "content" in problem.reason or "id" in problem.reason
        for problem in info.value.problems
    )
