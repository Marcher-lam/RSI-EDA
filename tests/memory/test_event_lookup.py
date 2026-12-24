"""L13: event settle lookup across committed chain and non-publish audit."""

from pathlib import Path

from rsi_eda.memory.event_lookup import (
    AuditLog,
    AuditRecord,
    EventLookup,
    lookup_event,
)
from rsi_eda.memory.history import (
    Commit,
    CommitChain,
    Operation,
    Pointer,
    build_commit,
)
from rsi_eda.memory.request import RequestIdentity


def _commit(
    *,
    parent: str | None,
    operation: Operation,
    snapshot_id: str,
    snapshot_sha: str,
    event_id: str,
    digest: str,
) -> Commit:
    return build_commit(
        parent_commit_id=parent,
        operation=operation,
        snapshot_id=snapshot_id,
        snapshot_sha256=snapshot_sha,
        event_id=event_id,
        request_digest=digest,
        timestamp="2026-12-25T00:00:00+00:00",
        reason=f"{operation} for {event_id}",
    )


def _reverted_chain() -> tuple[CommitChain, Commit]:
    genesis = _commit(
        parent=None,
        operation="publish",
        snapshot_id="snap-0",
        snapshot_sha="0" * 64,
        event_id="genesis",
        digest="0" * 64,
    )
    published = _commit(
        parent=genesis.commit_id,
        operation="publish",
        snapshot_id="snap-1",
        snapshot_sha="1" * 64,
        event_id="event-0001",
        digest="a" * 64,
    )
    rollback = _commit(
        parent=published.commit_id,
        operation="rollback",
        snapshot_id="snap-0",
        snapshot_sha="0" * 64,
        event_id="event-0002",
        digest="b" * 64,
    )
    pointer = Pointer(
        format_version=1,
        commit_id=rollback.commit_id,
        snapshot_id="snap-0",
        sha256="0" * 64,
    )
    chain = CommitChain(
        pointer=pointer, commits=(rollback, published, genesis)
    )
    return chain, published


def test_event_replayed(tmp_path: Path) -> None:
    chain, published = _reverted_chain()
    audit = AuditLog(tmp_path / "root")
    identity = RequestIdentity(
        event_id="event-0001",
        request_digest="a" * 64,
        original_base="0" * 64,
    )

    lookup = lookup_event(chain, audit, identity)

    assert isinstance(lookup, EventLookup)
    assert lookup.outcome == "REPLAYED"
    assert lookup.commit_id == published.commit_id
    assert lookup.operation == "publish"
    assert lookup.published is True
    assert lookup.retryable is False
    assert lookup.reason == published.reason

    noop = _commit(
        parent=chain.head.commit_id,
        operation="settle_noop",
        snapshot_id="snap-0",
        snapshot_sha="0" * 64,
        event_id="event-0003",
        digest="c" * 64,
    )
    noop_chain = CommitChain(
        pointer=Pointer(
            format_version=1,
            commit_id=noop.commit_id,
            snapshot_id="snap-0",
            sha256="0" * 64,
        ),
        commits=(noop, *chain.commits),
    )
    noop_lookup = lookup_event(
        noop_chain,
        audit,
        RequestIdentity(
            event_id="event-0003", request_digest="c" * 64, original_base="0" * 64
        ),
    )
    assert noop_lookup.outcome == "REPLAYED"
    assert noop_lookup.commit_id == noop.commit_id
    assert noop_lookup.operation == "settle_noop"
    assert noop_lookup.published is True


def test_event_collision(tmp_path: Path) -> None:
    chain, _ = _reverted_chain()
    audit = AuditLog(tmp_path / "root")

    conflict = lookup_event(
        chain,
        audit,
        RequestIdentity(
            event_id="event-0001",
            request_digest="d" * 64,
            original_base="0" * 64,
        ),
    )
    assert conflict.outcome == "CONFLICT"
    assert conflict.published is False
    assert conflict.commit_id is None
    assert conflict.operation is None
    assert conflict.retryable is False
    assert "different" in conflict.reason

    audit.append(
        AuditRecord(
            event_id="event-0004",
            request_digest="e" * 64,
            status="BUSY",
            reason="publish lock held",
            base_commit="0" * 64,
        )
    )
    audit.append(
        AuditRecord(
            event_id="event-0004",
            request_digest="e" * 64,
            status="DEFERRED",
            reason="rebase retry exhausted",
            base_commit="0" * 64,
        )
    )
    retry = lookup_event(
        chain,
        audit,
        RequestIdentity(
            event_id="event-0004", request_digest="e" * 64, original_base="0" * 64
        ),
    )
    assert retry.outcome == "RETRYABLE"
    assert retry.retryable is True
    assert retry.published is False
    assert retry.commit_id is None

    audit_collision = lookup_event(
        chain,
        audit,
        RequestIdentity(
            event_id="event-0004", request_digest="9" * 64, original_base="0" * 64
        ),
    )
    assert audit_collision.outcome == "CONFLICT"
    assert audit_collision.published is False

    for index, status in enumerate(("REJECTED", "TRANSFERRED", "SUPERSEDED")):
        event_id = f"event-000{5 + index}"
        digest = f"{index + 1}" * 64
        audit.append(
            AuditRecord(
                event_id=event_id,
                request_digest=digest,
                status=status,
                reason=f"{status} decision",
                base_commit="0" * 64,
            )
        )
        lookup = lookup_event(
            chain,
            audit,
            RequestIdentity(
                event_id=event_id, request_digest=digest, original_base="0" * 64
            ),
        )
        assert lookup.outcome == "AUDIT_ONLY"
        assert lookup.published is False
        assert lookup.commit_id is None
        assert lookup.retryable is False
        assert lookup.audit_status == status
