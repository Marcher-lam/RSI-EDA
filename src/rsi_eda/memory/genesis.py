"""L12: explicit creation of an identified empty memory library."""

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from rsi_eda.memory.history import build_commit, commit_bytes
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.pointer import activate
from rsi_eda.memory.request import canonical_bytes, canonical_digest
from rsi_eda.memory.revision import FactRegistry
from rsi_eda.memory.snapshot import (
    SnapshotRef,
    manifest_bytes,
    snapshot_manifest,
    verify_snapshot,
)
from rsi_eda.memory.writer import WriterPolicy, acquire_writer


@dataclass(frozen=True)
class Binding:
    library_id: str
    publisher: str
    genesis_commit_id: str
    snapshot_id: str
    snapshot_sha256: str
    pointer_sha256: str


class GenesisError(ValueError):
    """The library could not be initialized or its state is corrupt."""


def _binding_to_json(binding: Binding) -> dict[str, object]:
    return {
        "format_version": 1,
        "library_id": binding.library_id,
        "publisher": binding.publisher,
        "genesis_commit_id": binding.genesis_commit_id,
        "snapshot_id": binding.snapshot_id,
        "snapshot_sha256": binding.snapshot_sha256,
        "pointer_sha256": binding.pointer_sha256,
    }


def _write_binding(root: Path, binding: Binding) -> None:
    path = root / "binding.json"
    raw = canonical_bytes(_binding_to_json(binding))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        view = memoryview(raw)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


def _state_problem(root_path: Path) -> str | None:
    try:
        if not root_path.is_dir():
            return "library root is not a directory"
        has_pointer = (root_path / "current.json").exists() or (
            root_path / "current.json"
        ).is_symlink()
        commits_dir = root_path / "commits"
        snapshots_dir = root_path / "snapshots"
        has_commits = commits_dir.is_dir() and any(commits_dir.iterdir())
        has_snapshots = snapshots_dir.is_dir() and any(snapshots_dir.iterdir())
        has_binding = (root_path / "binding.json").exists()
    except OSError as exc:
        raise GenesisError(f"cannot inspect library root: {exc}") from exc
    if has_pointer:
        return "library is already initialized"
    if has_commits or has_snapshots or has_binding:
        return "library is corrupted: pointer missing after initialization"
    return None


def initialize(root: Path, publisher: str, registry: FactRegistry) -> Binding:
    root_path = Path(root)
    if root_path.exists() and not root_path.is_dir():
        raise GenesisError("library root is not a directory")
    try:
        root_path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise GenesisError(f"cannot create library root: {exc}") from exc
    problem = _state_problem(root_path)
    if problem is not None:
        raise GenesisError(problem)
    lease = acquire_writer(
        root_path, publisher, WriterPolicy(registered=(publisher,))
    )
    if not lease.held:
        raise GenesisError(
            f"cannot acquire writer lock: {lease.status} {lease.reason}"
        )
    try:
        problem = _state_problem(root_path)
        if problem is not None:
            raise GenesisError(problem)
        store = ObjectStore(root_path)
        manifest = snapshot_manifest(parent_snapshot_id=None, entries=[])
        snapshot_id = manifest["snapshot_id"]
        assert isinstance(snapshot_id, str)
        snapshot_ref = store.store(
            ObjectIdentity("snapshot", snapshot_id), manifest_bytes(manifest)
        )
        verify_snapshot(
            store, SnapshotRef(snapshot_id, snapshot_ref.sha256), registry
        )
        timestamp = datetime.now(timezone.utc).isoformat()
        request_digest = canonical_digest(
            {
                "event_id": "genesis",
                "publisher": publisher,
                "snapshot_id": snapshot_id,
                "snapshot_sha256": snapshot_ref.sha256,
            }
        )
        commit = build_commit(
            parent_commit_id=None,
            operation="publish",
            snapshot_id=snapshot_id,
            snapshot_sha256=snapshot_ref.sha256,
            event_id="genesis",
            request_digest=request_digest,
            timestamp=timestamp,
            reason="initialize empty library",
        )
        store.store(ObjectIdentity("commit", commit.commit_id), commit_bytes(commit))
        activation = activate(lease, None, commit.commit_id)
        if activation.status != "ACTIVATED":
            raise GenesisError(
                f"pointer activation failed: {activation.status} {activation.reason}"
            )
        pointer_sha256 = sha256((root_path / "current.json").read_bytes()).hexdigest()
        library_id = canonical_digest(
            {
                "publisher": publisher,
                "genesis_commit_id": commit.commit_id,
                "snapshot_id": snapshot_id,
                "snapshot_sha256": snapshot_ref.sha256,
            }
        )
        binding = Binding(
            library_id=library_id,
            publisher=publisher,
            genesis_commit_id=commit.commit_id,
            snapshot_id=snapshot_id,
            snapshot_sha256=snapshot_ref.sha256,
            pointer_sha256=pointer_sha256,
        )
        _write_binding(root_path, binding)
        return binding
    finally:
        lease.release()
