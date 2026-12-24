"""L16: recover interrupted requests along the effective chain."""

from dataclasses import dataclass
from typing import Literal

from rsi_eda.memory.event_lookup import AuditLog, lookup_event
from rsi_eda.memory.history import HistoryError, read_history, read_pointer
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.request import RequestIdentity
from rsi_eda.memory.writer import WriterPolicy, acquire_writer

RecoveryOutcome = Literal["UNPUBLISHED", "SETTLED", "NEEDS_ATTENTION"]


@dataclass(frozen=True)
class Recovery:
    outcome: RecoveryOutcome
    event_id: str
    request_digest: str
    commit_id: str | None
    snapshot_id: str | None
    operation: str | None
    reason: str
    current_commit: str | None
    published: bool = False
    audit_status: str | None = None


def recover_event(
    store: ObjectStore, identity: RequestIdentity, publisher: str
) -> Recovery:
    lease = acquire_writer(
        store.root, publisher, WriterPolicy(registered=(publisher,))
    )
    if not lease.held:
        return Recovery(
            outcome="NEEDS_ATTENTION",
            event_id=identity.event_id,
            request_digest=identity.request_digest,
            commit_id=None,
            snapshot_id=None,
            operation=None,
            reason=f"publisher lock unavailable: {lease.status} {lease.reason}",
            current_commit=None,
        )
    try:
        try:
            pointer = read_pointer(store)
            chain = read_history(store, pointer)
        except HistoryError as exc:
            return Recovery(
                outcome="NEEDS_ATTENTION",
                event_id=identity.event_id,
                request_digest=identity.request_digest,
                commit_id=None,
                snapshot_id=None,
                operation=None,
                reason=f"storage fault stopped recovery: {exc}",
                current_commit=None,
            )
        audit = AuditLog(store.root)
        lookup = lookup_event(chain, audit, identity)
        head = chain.head
        if lookup.outcome == "REPLAYED":
            commit = next(
                item for item in chain.commits if item.commit_id == lookup.commit_id
            )
            return Recovery(
                outcome="SETTLED",
                event_id=identity.event_id,
                request_digest=identity.request_digest,
                commit_id=commit.commit_id,
                snapshot_id=commit.snapshot_id,
                operation=commit.operation,
                reason=lookup.reason,
                current_commit=head.commit_id,
                published=True,
            )
        if lookup.outcome == "CONFLICT":
            return Recovery(
                outcome="NEEDS_ATTENTION",
                event_id=identity.event_id,
                request_digest=identity.request_digest,
                commit_id=None,
                snapshot_id=None,
                operation=None,
                reason=lookup.reason,
                current_commit=head.commit_id,
            )
        if lookup.outcome == "AUDIT_ONLY":
            return Recovery(
                outcome="SETTLED",
                event_id=identity.event_id,
                request_digest=identity.request_digest,
                commit_id=None,
                snapshot_id=None,
                operation=None,
                reason=lookup.reason,
                current_commit=head.commit_id,
                published=False,
                audit_status=lookup.audit_status,
            )
        if lookup.outcome == "RETRYABLE":
            return Recovery(
                outcome="UNPUBLISHED",
                event_id=identity.event_id,
                request_digest=identity.request_digest,
                commit_id=None,
                snapshot_id=None,
                operation=None,
                reason=lookup.reason,
                current_commit=head.commit_id,
            )
        return Recovery(
            outcome="UNPUBLISHED",
            event_id=identity.event_id,
            request_digest=identity.request_digest,
            commit_id=None,
            snapshot_id=None,
            operation=None,
            reason="no committed or audited settlement; request was not published",
            current_commit=head.commit_id,
        )
    finally:
        lease.release()
