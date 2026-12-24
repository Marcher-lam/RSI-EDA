"""L11: atomic switch of the verified current pointer under the writer lock."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from rsi_eda.memory.history import (
    Commit,
    HistoryError,
    Pointer,
    load_commit,
    pointer_bytes,
    read_pointer,
)
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.snapshot import (
    SnapshotError,
    SnapshotRef,
    check_snapshot_ref,
)
from rsi_eda.memory.writer import WriterLease

ActivationStatus = Literal["ACTIVATED", "STALE", "NEEDS_RECOVERY"]


@dataclass(frozen=True)
class Activation:
    status: ActivationStatus
    commit_id: str
    previous_commit: str | None
    snapshot_id: str
    directory_synced: bool
    reason: str


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_pointer(root: Path, pointer: Pointer) -> None:
    temp = root / ".current.json.tmp"
    raw = pointer_bytes(pointer)
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        view = memoryview(raw)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(temp, root / "current.json")


def _pointer_for(commit: Commit) -> Pointer:
    return Pointer(
        format_version=1,
        commit_id=commit.commit_id,
        snapshot_id=commit.snapshot_id,
        sha256=commit.snapshot_sha256,
    )


def activate(
    lease: WriterLease,
    expected_commit: str | None,
    prepared_commit: str,
) -> Activation:
    if not lease.held:
        raise ValueError("activate requires a held writer lease")
    root = lease.root
    store = ObjectStore(root)
    current_path = root / "current.json"
    current: Pointer | None
    try:
        current = read_pointer(store)
    except HistoryError as exc:
        if current_path.exists() or current_path.is_symlink():
            return Activation(
                status="STALE",
                commit_id=prepared_commit,
                previous_commit=None,
                snapshot_id="",
                directory_synced=False,
                reason=f"current pointer is unreadable: {exc}",
            )
        current = None
    previous = None if current is None else current.commit_id
    if previous != expected_commit:
        return Activation(
            status="STALE",
            commit_id=prepared_commit,
            previous_commit=previous,
            snapshot_id="" if current is None else current.snapshot_id,
            directory_synced=False,
            reason=(
                f"expected commit {expected_commit!r} does not match current "
                f"{previous!r}; pointer not switched"
            ),
        )
    try:
        commit = load_commit(store, prepared_commit)
    except HistoryError as exc:
        return Activation(
            status="STALE",
            commit_id=prepared_commit,
            previous_commit=previous,
            snapshot_id="" if current is None else current.snapshot_id,
            directory_synced=False,
            reason=f"prepared commit is invalid: {exc}",
        )
    if commit.parent_commit_id != expected_commit:
        return Activation(
            status="STALE",
            commit_id=prepared_commit,
            previous_commit=previous,
            snapshot_id=commit.snapshot_id,
            directory_synced=False,
            reason="prepared commit does not extend the expected commit",
        )
    try:
        check_snapshot_ref(
            store, SnapshotRef(commit.snapshot_id, commit.snapshot_sha256)
        )
    except SnapshotError as exc:
        return Activation(
            status="STALE",
            commit_id=prepared_commit,
            previous_commit=previous,
            snapshot_id=commit.snapshot_id,
            directory_synced=False,
            reason=f"prepared snapshot is invalid: {exc}",
        )
    _write_pointer(root, _pointer_for(commit))
    try:
        _fsync_dir(root)
    except OSError as exc:
        return Activation(
            status="NEEDS_RECOVERY",
            commit_id=prepared_commit,
            previous_commit=previous,
            snapshot_id=commit.snapshot_id,
            directory_synced=False,
            reason=(
                "pointer was replaced but directory sync failed; "
                f"outcome needs recovery verification: {exc}"
            ),
        )
    return Activation(
        status="ACTIVATED",
        commit_id=prepared_commit,
        previous_commit=previous,
        snapshot_id=commit.snapshot_id,
        directory_synced=True,
        reason="",
    )
