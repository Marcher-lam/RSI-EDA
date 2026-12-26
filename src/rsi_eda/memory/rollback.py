"""L15: roll back to an older snapshot by creating a new commit."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, cast

from rsi_eda.memory.commit import Settlement, SettlementStatus
from rsi_eda.memory.event_lookup import AuditLog, AuditRecord, lookup_event
from rsi_eda.memory.history import (
    build_commit,
    commit_bytes,
    read_history,
    read_pointer,
)
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.pointer import activate
from rsi_eda.memory.request import RequestIdentity
from rsi_eda.memory.revision import FactRegistry
from rsi_eda.memory.snapshot import SnapshotError, SnapshotRef, verify_snapshot
from rsi_eda.memory.writer import WriterPolicy, acquire_writer

_OPERATION_STATUS: dict[str, SettlementStatus] = {
    "publish": "PUBLISHED",
    "settle_noop": "SETTLED_NOOP",
    "rollback": "ROLLED_BACK",
}


@dataclass(frozen=True)
class RollbackPolicy:
    publisher: str
    writer: WriterPolicy
    registry: FactRegistry


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _settlement(
    status: SettlementStatus,
    identity: RequestIdentity,
    *,
    commit_id: str | None = None,
    snapshot_id: str | None = None,
    replayed: bool = False,
    reason: str = "",
    base_commit: str | None = None,
) -> Settlement:
    return Settlement(
        status=status,
        event_id=identity.event_id,
        request_digest=identity.request_digest,
        commit_id=commit_id,
        snapshot_id=snapshot_id,
        replayed=replayed,
        reason=reason,
        base_commit=base_commit,
        candidate_digest=None,
        attempt=1,
    )


def rollback(
    store: ObjectStore,
    identity: RequestIdentity,
    target_ref: SnapshotRef,
    policy: RollbackPolicy,
) -> Settlement:
    lease = acquire_writer(store.root, policy.publisher, policy.writer)
    if lease.status != "ACQUIRED":
        return _settlement(
            cast(SettlementStatus, lease.status), identity, reason=lease.reason
        )
    try:
        pointer = read_pointer(store)
        chain = read_history(store, pointer)
        audit = AuditLog(store.root)
        lookup = lookup_event(chain, audit, identity)
        if lookup.outcome == "REPLAYED":
            commit = next(
                item for item in chain.commits if item.commit_id == lookup.commit_id
            )
            return _settlement(
                _OPERATION_STATUS[commit.operation],
                identity,
                commit_id=commit.commit_id,
                snapshot_id=commit.snapshot_id,
                replayed=True,
                reason=lookup.reason,
                base_commit=chain.head.commit_id,
            )
        if lookup.outcome == "CONFLICT":
            return _settlement(
                "CONFLICT",
                identity,
                reason=lookup.reason,
                base_commit=chain.head.commit_id,
            )
        if lookup.outcome == "AUDIT_ONLY":
            return _settlement(
                "REJECTED",
                identity,
                replayed=True,
                reason=lookup.reason,
                base_commit=chain.head.commit_id,
            )
        head = chain.head
        effective = {
            (item.snapshot_id, item.snapshot_sha256) for item in chain.commits
        }
        if (target_ref.snapshot_id, target_ref.sha256) not in effective:
            reason = "target snapshot is not part of the effective history"
            audit.append(
                AuditRecord(
                    event_id=identity.event_id,
                    request_digest=identity.request_digest,
                    status="REJECTED",
                    reason=reason,
                    base_commit=head.commit_id,
                    candidate_digest=None,
                    attempt=1,
                )
            )
            return _settlement(
                "REJECTED",
                identity,
                reason=reason,
                base_commit=head.commit_id,
            )
        try:
            verify_snapshot(store, target_ref, policy.registry)
        except SnapshotError as exc:
            reason = f"target snapshot rejected: {exc}"
            audit.append(
                AuditRecord(
                    event_id=identity.event_id,
                    request_digest=identity.request_digest,
                    status="REJECTED",
                    reason=reason,
                    base_commit=head.commit_id,
                    candidate_digest=None,
                    attempt=1,
                )
            )
            return _settlement(
                "REJECTED",
                identity,
                reason=reason,
                base_commit=head.commit_id,
            )
        reason = f"rollback to snapshot {target_ref.snapshot_id}"
        commit = build_commit(
            parent_commit_id=head.commit_id,
            operation="rollback",
            snapshot_id=target_ref.snapshot_id,
            snapshot_sha256=target_ref.sha256,
            event_id=identity.event_id,
            request_digest=identity.request_digest,
            timestamp=_now(),
            reason=reason,
        )
        store.store(ObjectIdentity("commit", commit.commit_id), commit_bytes(commit))
        activation = activate(lease, head.commit_id, commit.commit_id)
        if activation.status == "ACTIVATED":
            audit.append(
                AuditRecord(
                    event_id=identity.event_id,
                    request_digest=identity.request_digest,
                    status="ROLLED_BACK",
                    reason=reason,
                    base_commit=head.commit_id,
                    candidate_digest=None,
                    attempt=1,
                )
            )
            return _settlement(
                "ROLLED_BACK",
                identity,
                commit_id=commit.commit_id,
                snapshot_id=target_ref.snapshot_id,
                reason=reason,
                base_commit=head.commit_id,
            )
        status: SettlementStatus = (
            "NEEDS_RECOVERY" if activation.status == "NEEDS_RECOVERY" else "STALE"
        )
        return _settlement(
            status,
            identity,
            commit_id=commit.commit_id,
            snapshot_id=target_ref.snapshot_id,
            reason=activation.reason,
            base_commit=head.commit_id,
        )
    finally:
        lease.release()
