"""L14: persist one reviewed decision under the single-writer protocol."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, cast

from rsi_eda.memory.event_lookup import AuditLog, AuditRecord, lookup_event
from rsi_eda.memory.evidence import EvidenceReview
from rsi_eda.memory.g3 import G3Decision
from rsi_eda.memory.history import (
    CommitChain,
    build_commit,
    commit_bytes,
    read_history,
    read_pointer,
)
from rsi_eda.memory.learn import Proposal
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.pointer import activate
from rsi_eda.memory.request import RequestIdentity
from rsi_eda.memory.revision import (
    FactRegistry,
    Revision,
    RevisionRejected,
    revision_to_bytes,
    revision_to_json,
    validate_revision,
)
from rsi_eda.memory.snapshot import (
    SnapshotError,
    SnapshotRef,
    manifest_bytes,
    snapshot_manifest,
    verify_snapshot,
)
from rsi_eda.memory.writer import WriterLease, WriterPolicy, acquire_writer

SettlementStatus = Literal[
    "PUBLISHED",
    "SETTLED_NOOP",
    "ROLLED_BACK",
    "REJECTED",
    "TRANSFERRED",
    "CONFLICT",
    "STALE",
    "BUSY",
    "DEFERRED",
    "DENIED",
    "NEEDS_RECOVERY",
]

_OPERATION_STATUS: dict[str, SettlementStatus] = {
    "publish": "PUBLISHED",
    "settle_noop": "SETTLED_NOOP",
    "rollback": "ROLLED_BACK",
}


@dataclass(frozen=True)
class CommitRequest:
    identity: RequestIdentity
    publisher: str
    policy: WriterPolicy
    registry: FactRegistry
    proposal: Proposal
    evidence: EvidenceReview
    revision: Revision | None = None
    candidate_digest: str = ""
    attempt: int = 1


@dataclass(frozen=True)
class Settlement:
    status: SettlementStatus
    event_id: str
    request_digest: str
    commit_id: str | None
    snapshot_id: str | None
    replayed: bool
    reason: str
    base_commit: str | None
    candidate_digest: str | None
    attempt: int


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _settlement(
    status: SettlementStatus,
    request: CommitRequest,
    *,
    commit_id: str | None = None,
    snapshot_id: str | None = None,
    replayed: bool = False,
    reason: str = "",
    base_commit: str | None = None,
) -> Settlement:
    return Settlement(
        status=status,
        event_id=request.identity.event_id,
        request_digest=request.identity.request_digest,
        commit_id=commit_id,
        snapshot_id=snapshot_id,
        replayed=replayed,
        reason=reason,
        base_commit=base_commit,
        candidate_digest=request.candidate_digest or None,
        attempt=request.attempt,
    )


def _reject(
    audit: AuditLog,
    request: CommitRequest,
    base_commit: str | None,
    reason: str,
    status: Literal["REJECTED", "TRANSFERRED"] = "REJECTED",
) -> Settlement:
    audit.append(
        AuditRecord(
            event_id=request.identity.event_id,
            request_digest=request.identity.request_digest,
            status=status,
            reason=reason,
            base_commit=base_commit,
            candidate_digest=request.candidate_digest or None,
            attempt=request.attempt,
        )
    )
    return _settlement(status, request, reason=reason, base_commit=base_commit)


def _publish(
    store: ObjectStore,
    request: CommitRequest,
    decision: G3Decision,
    chain: CommitChain,
    lease: WriterLease,
    audit: AuditLog,
) -> Settlement:
    head = chain.head
    review = request.evidence
    if not review.publishable or review.problems or not review.facts:
        return _reject(audit, request, head.commit_id, "evidence is not sealed for publication")
    revision = request.revision
    if revision is None:
        return _reject(audit, request, head.commit_id, "missing revision to publish")
    fact_ids = {fact.evidence_id for fact in review.facts}
    if not set(revision.evidence_refs) <= fact_ids:
        return _reject(
            audit, request, head.commit_id, "revision cites evidence outside the sealed review"
        )
    try:
        snapshot = verify_snapshot(
            store, SnapshotRef(head.snapshot_id, head.snapshot_sha256), request.registry
        )
    except SnapshotError as exc:
        return _settlement(
            "NEEDS_RECOVERY",
            request,
            reason=f"head snapshot invalid: {exc}",
            base_commit=head.commit_id,
        )
    previous = snapshot.revision_for(revision.experience_id)
    try:
        validated = validate_revision(
            revision_to_json(revision), request.registry, previous
        )
    except RevisionRejected as exc:
        return _reject(audit, request, head.commit_id, f"invalid revision: {exc}")
    if previous is None and validated.revision != 1:
        return _reject(
            audit, request, head.commit_id, "new experience must start at revision 1"
        )
    supported_claims = {
        verdict.claim
        for verdict in decision.verdicts
        if verdict.status
        in ("supported_positive", "conditional_negative", "verified_counterexample")
    }
    if not decision.publishable or validated.guidance.claim not in supported_claims:
        return _reject(
            audit, request, head.commit_id,
            "revision claim does not match the reviewed decision",
        )
    revision_ref = store.store(
        ObjectIdentity("experience", validated.experience_id, validated.revision),
        revision_to_bytes(validated),
    )
    entries: list[dict[str, object]] = []
    replaced = False
    for entry in snapshot.entries:
        if entry.experience_id == validated.experience_id:
            entries.append(
                {
                    "experience_id": entry.experience_id,
                    "revision": validated.revision,
                    "path": revision_ref.relative_path,
                    "sha256": revision_ref.sha256,
                }
            )
            replaced = True
        else:
            entries.append(
                {
                    "experience_id": entry.experience_id,
                    "revision": entry.revision,
                    "path": entry.path,
                    "sha256": entry.sha256,
                }
            )
    if not replaced:
        entries.append(
            {
                "experience_id": validated.experience_id,
                "revision": validated.revision,
                "path": revision_ref.relative_path,
                "sha256": revision_ref.sha256,
            }
        )
    manifest = snapshot_manifest(
        parent_snapshot_id=head.snapshot_id, entries=entries
    )
    snapshot_id = manifest["snapshot_id"]
    assert isinstance(snapshot_id, str)
    snapshot_ref = store.store(
        ObjectIdentity("snapshot", snapshot_id), manifest_bytes(manifest)
    )
    reason = request.proposal.reason.strip() or "; ".join(decision.reasons)
    commit = build_commit(
        parent_commit_id=head.commit_id,
        operation="publish",
        snapshot_id=snapshot_id,
        snapshot_sha256=snapshot_ref.sha256,
        event_id=request.identity.event_id,
        request_digest=request.identity.request_digest,
        timestamp=_now(),
        reason=reason or "publish",
    )
    store.store(ObjectIdentity("commit", commit.commit_id), commit_bytes(commit))
    activation = activate(lease, head.commit_id, commit.commit_id)
    if activation.status == "ACTIVATED":
        audit.append(
            AuditRecord(
                event_id=request.identity.event_id,
                request_digest=request.identity.request_digest,
                status="PUBLISHED",
                reason=reason or "publish",
                base_commit=head.commit_id,
                candidate_digest=request.candidate_digest or None,
                attempt=request.attempt,
            )
        )
        return _settlement(
            "PUBLISHED",
            request,
            commit_id=commit.commit_id,
            snapshot_id=snapshot_id,
            reason=reason or "publish",
            base_commit=head.commit_id,
        )
    if activation.status == "NEEDS_RECOVERY":
        return _settlement(
            "NEEDS_RECOVERY",
            request,
            commit_id=commit.commit_id,
            snapshot_id=snapshot_id,
            reason=activation.reason,
            base_commit=head.commit_id,
        )
    return _settlement(
        "STALE",
        request,
        commit_id=commit.commit_id,
        snapshot_id=snapshot_id,
        reason=activation.reason,
        base_commit=head.commit_id,
    )


def commit_decision(
    store: ObjectStore,
    request: CommitRequest,
    expected_commit: str | None,
    decision: G3Decision,
) -> Settlement:
    lease = acquire_writer(store.root, request.publisher, request.policy)
    if lease.status != "ACQUIRED":
        return _settlement(
            cast(SettlementStatus, lease.status),
            request,
            reason=lease.reason,
            base_commit=expected_commit,
        )
    try:
        pointer = read_pointer(store)
        chain = read_history(store, pointer)
        audit = AuditLog(store.root)
        lookup = lookup_event(chain, audit, request.identity)
        if lookup.outcome == "REPLAYED":
            commit = next(
                item for item in chain.commits if item.commit_id == lookup.commit_id
            )
            return _settlement(
                _OPERATION_STATUS[commit.operation],
                request,
                commit_id=commit.commit_id,
                snapshot_id=commit.snapshot_id,
                replayed=True,
                reason=lookup.reason,
                base_commit=expected_commit,
            )
        if lookup.outcome == "CONFLICT":
            return _reject(
                audit, request, chain.head.commit_id, lookup.reason
            )
        if lookup.outcome == "AUDIT_ONLY":
            status: SettlementStatus = (
                "TRANSFERRED"
                if lookup.audit_status == "TRANSFERRED"
                else "REJECTED"
            )
            return _settlement(
                status,
                request,
                replayed=True,
                reason=lookup.reason,
                base_commit=expected_commit,
            )
        if expected_commit != chain.head.commit_id:
            return _settlement(
                "STALE",
                request,
                reason=(
                    f"base commit changed: expected {expected_commit}, "
                    f"current {chain.head.commit_id}"
                ),
                base_commit=chain.head.commit_id,
            )
        head = chain.head
        if decision.outcome == "reject":
            reason = (
                "; ".join(decision.reasons)
                or request.proposal.reason
                or "decision rejected"
            )
            return _reject(audit, request, head.commit_id, reason)
        if decision.outcome == "transfer":
            reason = (
                "; ".join(decision.reasons)
                or request.proposal.reason
                or "decision transferred"
            )
            return _reject(audit, request, head.commit_id, reason, status="TRANSFERRED")
        if decision.outcome == "no_update":
            reason = (
                request.proposal.reason.strip()
                or "; ".join(decision.reasons)
                or "no_update"
            )
            commit = build_commit(
                parent_commit_id=head.commit_id,
                operation="settle_noop",
                snapshot_id=head.snapshot_id,
                snapshot_sha256=head.snapshot_sha256,
                event_id=request.identity.event_id,
                request_digest=request.identity.request_digest,
                timestamp=_now(),
                reason=reason,
            )
            store.store(
                ObjectIdentity("commit", commit.commit_id), commit_bytes(commit)
            )
            activation = activate(lease, head.commit_id, commit.commit_id)
            if activation.status == "ACTIVATED":
                audit.append(
                    AuditRecord(
                        event_id=request.identity.event_id,
                        request_digest=request.identity.request_digest,
                        status="SETTLED_NOOP",
                        reason=reason,
                        base_commit=head.commit_id,
                        candidate_digest=request.candidate_digest or None,
                        attempt=request.attempt,
                    )
                )
                return _settlement(
                    "SETTLED_NOOP",
                    request,
                    commit_id=commit.commit_id,
                    snapshot_id=head.snapshot_id,
                    reason=reason,
                    base_commit=head.commit_id,
                )
            status = (
                "NEEDS_RECOVERY"
                if activation.status == "NEEDS_RECOVERY"
                else "STALE"
            )
            return _settlement(
                status,
                request,
                commit_id=commit.commit_id,
                snapshot_id=head.snapshot_id,
                reason=activation.reason,
                base_commit=head.commit_id,
            )
        if decision.outcome == "publish":
            return _publish(store, request, decision, chain, lease, audit)
        return _settlement(
            "STALE", request, reason="decision outcome is not handled"
        )
    finally:
        lease.release()
