"""L11: atomic pointer activation with sync-uncertainty handling."""

import os
import threading
import time
from pathlib import Path

import pytest

from rsi_eda.memory import pointer as pointer_module
from rsi_eda.memory.history import (
    Commit,
    Pointer,
    build_commit,
    commit_bytes,
    pointer_bytes,
    read_history,
    read_pointer,
)
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.pointer import activate
from rsi_eda.memory.snapshot import SnapshotRef, manifest_bytes, snapshot_manifest
from rsi_eda.memory.writer import WriterPolicy, acquire_writer


def _snapshot(store: ObjectStore, *, parent: str | None) -> SnapshotRef:
    manifest = snapshot_manifest(parent_snapshot_id=parent, entries=[])
    snapshot_id = manifest["snapshot_id"]
    assert isinstance(snapshot_id, str)
    ref = store.store(ObjectIdentity("snapshot", snapshot_id), manifest_bytes(manifest))
    return SnapshotRef(snapshot_id=snapshot_id, sha256=ref.sha256)


def _commit(
    store: ObjectStore,
    *,
    parent: str | None,
    snapshot: SnapshotRef,
    event_id: str,
) -> Commit:
    commit = build_commit(
        parent_commit_id=parent,
        operation="publish",
        snapshot_id=snapshot.snapshot_id,
        snapshot_sha256=snapshot.sha256,
        event_id=event_id,
        request_digest="a" * 64,
        timestamp="2026-12-25T00:00:00+00:00",
        reason="publish",
    )
    store.store(ObjectIdentity("commit", commit.commit_id), commit_bytes(commit))
    return commit


def _root(tmp_path: Path) -> tuple[Path, ObjectStore, Commit, SnapshotRef]:
    root = tmp_path / "memory"
    root.mkdir()
    store = ObjectStore(root)
    s0 = _snapshot(store, parent=None)
    c0 = _commit(store, parent=None, snapshot=s0, event_id="genesis")
    (root / "current.json").write_bytes(
        pointer_bytes(
            Pointer(
                format_version=1,
                commit_id=c0.commit_id,
                snapshot_id=s0.snapshot_id,
                sha256=s0.sha256,
            )
        )
    )
    return root, store, c0, s0


def test_atomic_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, store, c0, s0 = _root(tmp_path)
    s1 = _snapshot(store, parent=s0.snapshot_id)
    c1 = _commit(store, parent=c0.commit_id, snapshot=s1, event_id="event-0001")
    policy = WriterPolicy(registered=("runtime-publisher",), lock_timeout_ms=100)
    lease = acquire_writer(root, "runtime-publisher", policy)
    assert lease.held

    events: list[str] = []
    real_replace = os.replace
    real_sync = pointer_module._fsync_dir

    def tracked_replace(
        src: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        dst: str | bytes | os.PathLike[str] | os.PathLike[bytes],
    ) -> None:
        events.append("replace")
        real_replace(src, dst)

    def tracked_sync(directory: Path) -> None:
        events.append("dir_synced")
        real_sync(directory)

    monkeypatch.setattr(os, "replace", tracked_replace)
    monkeypatch.setattr(pointer_module, "_fsync_dir", tracked_sync)

    observed: list[tuple[str, int]] = []
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader() -> None:
        try:
            while not stop.is_set():
                pointer = read_pointer(ObjectStore(root))
                chain = read_history(ObjectStore(root), pointer)
                observed.append((chain.head.commit_id, len(chain.commits)))
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        activation = activate(lease, c0.commit_id, c1.commit_id)
        deadline = time.monotonic() + 2.0
        while (
            (c1.commit_id, 2) not in observed
            and not errors
            and time.monotonic() < deadline
        ):
            time.sleep(0.005)
    finally:
        stop.set()
        thread.join(timeout=5)

    assert activation.status == "ACTIVATED"
    assert activation.commit_id == c1.commit_id
    assert activation.previous_commit == c0.commit_id
    assert activation.snapshot_id == s1.snapshot_id
    assert activation.directory_synced is True
    assert events == ["replace", "dir_synced"]
    assert errors == []
    assert observed
    assert {(head, length) for head, length in observed} <= {
        (c0.commit_id, 1),
        (c1.commit_id, 2),
    }
    assert (c1.commit_id, 2) in observed
    pointer = read_pointer(store)
    assert pointer.commit_id == c1.commit_id
    assert pointer.snapshot_id == s1.snapshot_id

    bad_manifest = snapshot_manifest(
        parent_snapshot_id=s1.snapshot_id,
        entries=[
            {
                "experience_id": "exp-000001",
                "revision": 1,
                "path": "experiences/exp-000001/rev-1.json",
                "sha256": "3" * 64,
            }
        ],
    )
    bad_id = bad_manifest["snapshot_id"]
    assert isinstance(bad_id, str)
    bad_ref = store.store(
        ObjectIdentity("snapshot", bad_id), manifest_bytes(bad_manifest)
    )
    bad_commit = _commit(
        store,
        parent=c1.commit_id,
        snapshot=SnapshotRef(bad_id, bad_ref.sha256),
        event_id="bad-members",
    )
    rejected = activate(lease, c1.commit_id, bad_commit.commit_id)
    assert rejected.status == "STALE"
    assert "member" in rejected.reason or "missing object" in rejected.reason
    assert read_pointer(store).commit_id == c1.commit_id
    assert events == ["replace", "dir_synced"]
    lease.release()


def test_sync_uncertain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, store, c0, s0 = _root(tmp_path)
    s1 = _snapshot(store, parent=s0.snapshot_id)
    c1 = _commit(store, parent=c0.commit_id, snapshot=s1, event_id="event-0002")
    policy = WriterPolicy(registered=("runtime-publisher",), lock_timeout_ms=100)
    lease = acquire_writer(root, "runtime-publisher", policy)
    assert lease.held

    stale = activate(lease, "commit-unknown", c1.commit_id)
    assert stale.status == "STALE"
    assert stale.directory_synced is False
    current = read_pointer(store)
    assert current.commit_id == c0.commit_id
    assert current.snapshot_id == s0.snapshot_id

    further = _snapshot(store, parent=s1.snapshot_id)
    c_further = _commit(
        store, parent=c1.commit_id, snapshot=further, event_id="event-0003"
    )
    mismatch = activate(lease, c0.commit_id, c_further.commit_id)
    assert mismatch.status == "STALE"
    assert read_pointer(store).commit_id == c0.commit_id

    calls: list[Path] = []

    def failing_sync(directory: Path) -> None:
        calls.append(directory)
        raise OSError("simulated directory fsync failure")

    monkeypatch.setattr(pointer_module, "_fsync_dir", failing_sync)
    uncertain = activate(lease, c0.commit_id, c1.commit_id)
    assert uncertain.status == "NEEDS_RECOVERY"
    assert uncertain.directory_synced is False
    assert "sync" in uncertain.reason
    assert len(calls) == 1
    assert read_pointer(store).commit_id == c1.commit_id
