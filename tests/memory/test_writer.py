"""L10: single registered writer with a fixed publish.lock."""

import stat
import subprocess
import sys
from pathlib import Path

from rsi_eda.memory.history import (
    Pointer,
    build_commit,
    commit_bytes,
    pointer_bytes,
    read_history,
    read_pointer,
)
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.snapshot import manifest_bytes, snapshot_manifest
from rsi_eda.memory.writer import WriterPolicy, acquire_writer


def _minimal_library(root: Path) -> Pointer:
    store = ObjectStore(root)
    manifest = snapshot_manifest(parent_snapshot_id=None, entries=[])
    snapshot_id = manifest["snapshot_id"]
    assert isinstance(snapshot_id, str)
    snapshot = store.store(
        ObjectIdentity("snapshot", snapshot_id), manifest_bytes(manifest)
    )
    commit = build_commit(
        parent_commit_id=None,
        operation="publish",
        snapshot_id=snapshot_id,
        snapshot_sha256=snapshot.sha256,
        event_id="genesis",
        request_digest="0" * 64,
        timestamp="2026-12-25T00:00:00+00:00",
        reason="genesis",
    )
    store.store(ObjectIdentity("commit", commit.commit_id), commit_bytes(commit))
    pointer = Pointer(
        format_version=1,
        commit_id=commit.commit_id,
        snapshot_id=snapshot_id,
        sha256=snapshot.sha256,
    )
    (root / "current.json").write_bytes(pointer_bytes(pointer))
    return pointer


def test_single_owner(tmp_path: Path) -> None:
    root = tmp_path / "memory"
    root.mkdir()
    _minimal_library(root)
    policy = WriterPolicy(registered=("runtime-publisher",), lock_timeout_ms=100)

    lease = acquire_writer(root, "runtime-publisher", policy)

    assert lease.status == "ACQUIRED"
    assert lease.held is True
    lock_path = root / "publish.lock"
    before = lock_path.stat()
    assert stat.S_IMODE(before.st_mode) == 0o600

    pointer = read_pointer(ObjectStore(root))
    chain = read_history(ObjectStore(root), pointer)
    assert chain.head.commit_id == pointer.commit_id

    lease.release()
    assert lease.held is False
    after = lock_path.stat()
    assert after.st_ino == before.st_ino
    assert stat.S_IMODE(after.st_mode) == 0o600

    again = acquire_writer(root, "runtime-publisher", policy)
    assert again.status == "ACQUIRED"
    again.release()


def test_blocked_writer(tmp_path: Path) -> None:
    root = tmp_path / "memory"
    root.mkdir()
    formal = b'{"formal":"content"}'
    (root / "current.json").write_bytes(formal)
    policy = WriterPolicy(registered=("runtime-publisher",), lock_timeout_ms=100)

    denied = acquire_writer(root, "worker-1", policy)
    assert denied.status == "DENIED"
    assert denied.held is False

    sym_root = tmp_path / "symlink-root"
    sym_root.mkdir()
    outside_lock = tmp_path / "outside.lock"
    outside_lock.write_bytes(b"")
    (sym_root / "publish.lock").symlink_to(outside_lock)
    refused = acquire_writer(sym_root, "runtime-publisher", policy)
    assert refused.status == "DENIED"
    assert outside_lock.read_bytes() == b""

    child_script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from rsi_eda.memory.writer import WriterPolicy, acquire_writer\n"
        "root = Path(sys.argv[1])\n"
        "policy = WriterPolicy(registered=('runtime-publisher',), lock_timeout_ms=100)\n"
        "lease = acquire_writer(root, 'runtime-publisher', policy)\n"
        "print(lease.status, flush=True)\n"
        "sys.stdin.readline()\n"
        "lease.release()\n"
        "print('RELEASED', flush=True)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", child_script, str(root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        first = proc.stdout.readline().strip()
        assert first == "ACQUIRED"
        busy = acquire_writer(root, "runtime-publisher", policy)
        assert busy.status == "BUSY"
        assert busy.held is False
        assert (root / "current.json").read_bytes() == formal
        denied_while_held = acquire_writer(root, "worker-1", policy)
        assert denied_while_held.status == "DENIED"
    finally:
        proc.stdin.write("\n")
        proc.stdin.flush()
        proc.stdin.close()
        rest = proc.stdout.readline().strip()
        proc.wait(timeout=10)
    assert rest == "RELEASED"
    assert (root / "current.json").read_bytes() == formal


def test_library_owner_policy(tmp_path: Path) -> None:
    from rsi_eda.memory.genesis import initialize
    from rsi_eda.memory.revision import FactRegistry

    root = tmp_path / "library"
    initialize(
        root,
        "runtime-publisher",
        FactRegistry(facts={}, rule_bundles=frozenset({"asap7-config-a"})),
    )
    other_policy = WriterPolicy(
        registered=("other-publisher",), lock_timeout_ms=100
    )
    denied = acquire_writer(root, "other-publisher", other_policy)
    assert denied.status == "DENIED"
    assert denied.held is False
    assert "binding" in denied.reason or "owner" in denied.reason

    owner_policy = WriterPolicy(
        registered=("runtime-publisher",), lock_timeout_ms=100
    )
    allowed = acquire_writer(root, "runtime-publisher", owner_policy)
    assert allowed.status == "ACQUIRED"
    allowed.release()
