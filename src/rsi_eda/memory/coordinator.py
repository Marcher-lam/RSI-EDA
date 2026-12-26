"""L21: coordinate one proposal against the latest commit."""

import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from typing import cast

from rsi_eda.memory.commit import (
    CommitRequest,
    Settlement,
    SettlementStatus,
    commit_decision,
)
from rsi_eda.memory.dispute import open_dispute
from rsi_eda.memory.eligibility import LearningPermit
from rsi_eda.memory.event_lookup import AuditLog, AuditRecord, lookup_event
from rsi_eda.memory.evidence import EvidenceArchive, EvidenceReview, resolve_evidence
from rsi_eda.memory.g3 import G3Decision
from rsi_eda.memory.history import (
    HistoryError,
    build_commit,
    commit_bytes,
    load_commit,
    read_history,
    read_pointer,
)
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.overlap import Scope
from rsi_eda.memory.pointer import activate
from rsi_eda.memory.rebase import MergeDecision, conflicting_peers, rebase
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.resolution import ResolutionProposal, resolve_dispute
from rsi_eda.memory.revision import FactRegistry, Revision, revision_to_bytes
from rsi_eda.memory.snapshot import (
    Snapshot,
    SnapshotError,
    SnapshotRef,
    manifest_bytes,
    snapshot_manifest,
    verify_snapshot,
)
from rsi_eda.memory.writer import WriterLease, acquire_writer


@dataclass(frozen=True)
class CoordinatorPolicy:
    max_rebases: int = 2
    retry_budget_ms: int = 10000


def _result(
    status: SettlementStatus,
    request: CommitRequest,
    *,
    commit_id: str | None = None,
    snapshot_id: str | None = None,
    replayed: bool = False,
    reason: str = "",
    base_commit: str | None = None,
    candidate_digest: str | None = None,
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
        candidate_digest=(
            candidate_digest
            if candidate_digest is not None
            else (request.candidate_digest or None)
        ),
        attempt=request.attempt,
    )


def _snapshot_for(store: ObjectStore, commit_id: str, registry: FactRegistry) -> Snapshot:
    commit = load_commit(store, commit_id)
    return verify_snapshot(
        store, SnapshotRef(commit.snapshot_id, commit.snapshot_sha256), registry
    )


def _decision_digest(decision: MergeDecision, request: CommitRequest) -> str | None:
    if decision.revision is not None:
        return sha256(revision_to_bytes(decision.revision)).hexdigest()
    return request.candidate_digest or None


def _record(
    audit: AuditLog,
    request: CommitRequest,
    *,
    status: str = "DEFERRED",
    reason: str,
    base_commit: str | None,
    candidate_digest: str | None,
    attempt: int,
) -> None:
    audit.append(
        AuditRecord(
            event_id=request.identity.event_id,
            request_digest=request.identity.request_digest,
            status=status,
            reason=reason,
            base_commit=base_commit,
            candidate_digest=candidate_digest,
            attempt=attempt,
        )
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dispute_evidence(
    request: CommitRequest,
    peers: tuple[Revision, ...],
    archive: EvidenceArchive | None,
    permits: tuple[LearningPermit, ...],
) -> EvidenceReview:
    refs: set[str] = set()
    if request.revision is not None:
        refs.update(request.revision.evidence_refs)
    for peer in peers:
        refs.update(peer.evidence_refs)
    by_id = {fact.evidence_id: fact for fact in request.evidence.facts}
    problems = list(request.evidence.problems)
    if archive is not None and refs:
        resolved = resolve_evidence(tuple(sorted(refs)), archive, permits)
        for fact in resolved.facts:
            by_id.setdefault(fact.evidence_id, fact)
        known = set(by_id)
        problems.extend(item for item in resolved.problems if item.ref not in known)
    return EvidenceReview(
        facts=tuple(by_id.values()),
        problems=tuple(problems),
        publishable=bool(by_id) and not problems,
    )


def _pause_conflicts(
    store: ObjectStore,
    request: CommitRequest,
    decision: MergeDecision,
    peers: tuple[Revision, ...],
    current: Snapshot,
    head_commit: str,
    head_snapshot_id: str,
    head_snapshot_sha256: str,
    lease: WriterLease,
    archive: EvidenceArchive | None,
    permits: tuple[LearningPermit, ...],
) -> str | None:
    candidate = request.revision
    if candidate is None or not peers:
        return None
    evidence = _dispute_evidence(request, peers, archive, permits)
    dispute_decision = open_dispute(decision, (candidate, *peers), evidence, ())
    if dispute_decision.status != "registered" or dispute_decision.dispute is None:
        return None
    dispute = dispute_decision.dispute
    peer_ids = {peer.experience_id for peer in peers}
    entries: list[dict[str, object]] = []
    paused = False
    for entry in current.entries:
        if entry.experience_id not in peer_ids:
            entries.append(
                {
                    "experience_id": entry.experience_id,
                    "revision": entry.revision,
                    "path": entry.path,
                    "sha256": entry.sha256,
                }
            )
            continue
        scope = Scope(
            revision=entry.value,
            action=dispute.key.scope.action,
            action_object=None,
            interval=entry.value.match.interval,
            protections=None,
        )
        plan = resolve_dispute(
            dispute,
            scope,
            ResolutionProposal(
                operation="defer",
                reason="cross-entry conflict requires coordination",
            ),
            evidence,
        )
        if plan.outcome != "pause" or not plan.entries:
            entries.append(
                {
                    "experience_id": entry.experience_id,
                    "revision": entry.revision,
                    "path": entry.path,
                    "sha256": entry.sha256,
                }
            )
            continue
        new_revision = plan.entries[0].revision
        ref = store.store(
            ObjectIdentity(
                "experience",
                new_revision.experience_id,
                new_revision.revision,
            ),
            revision_to_bytes(new_revision),
        )
        entries.append(
            {
                "experience_id": new_revision.experience_id,
                "revision": new_revision.revision,
                "path": ref.relative_path,
                "sha256": ref.sha256,
            }
        )
        paused = True
    if not paused:
        return None
    manifest = snapshot_manifest(
        parent_snapshot_id=head_snapshot_id, entries=entries
    )
    snapshot_id = manifest["snapshot_id"]
    assert isinstance(snapshot_id, str)
    snap_ref = store.store(
        ObjectIdentity("snapshot", snapshot_id), manifest_bytes(manifest)
    )
    event_id = f"pause-{dispute.dispute_id[:16]}"
    digest = canonical_digest(
        {
            "dispute": dispute.dispute_id,
            "base": head_commit,
            "snapshot": snapshot_id,
        }
    )
    commit = build_commit(
        parent_commit_id=head_commit,
        operation="publish",
        snapshot_id=snapshot_id,
        snapshot_sha256=snap_ref.sha256,
        event_id=event_id,
        request_digest=digest,
        timestamp=_now(),
        reason=f"pause disputed range: {decision.reason}",
    )
    store.store(ObjectIdentity("commit", commit.commit_id), commit_bytes(commit))
    activation = activate(lease, head_commit, commit.commit_id)
    if activation.status != "ACTIVATED":
        return None
    return dispute.dispute_id


def coordinate(
    store: ObjectStore,
    request: CommitRequest,
    review: G3Decision,
    policy: CoordinatorPolicy,
    *,
    archive: EvidenceArchive | None = None,
    permits: tuple[LearningPermit, ...] = (),
) -> Settlement:
    deadline = time.monotonic() + max(policy.retry_budget_ms, 0) / 1000.0
    audit = AuditLog(store.root)
    identity = request.identity
    attempts_used = 0
    round_no = 0
    attempt_base = max(
        (record.attempt for record in audit.for_event(identity.event_id)),
        default=0,
    )
    last_candidate = request.candidate_digest or None

    def attempt_number() -> int:
        return attempt_base + round_no

    def defer(head_commit: str, reason: str) -> Settlement:
        _record(
            audit,
            request,
            reason=reason,
            base_commit=head_commit,
            candidate_digest=last_candidate,
            attempt=attempt_number(),
        )
        return _result(
            "DEFERRED",
            request,
            reason=reason,
            base_commit=head_commit,
            candidate_digest=last_candidate,
        )

    while True:
        round_no += 1
        try:
            pointer = read_pointer(store)
            chain = read_history(store, pointer)
        except HistoryError as exc:
            return _result(
                "NEEDS_RECOVERY", request, reason=f"storage fault: {exc}"
            )
        head = chain.head
        lookup = lookup_event(chain, audit, identity)
        if lookup.outcome not in ("UNKNOWN", "RETRYABLE"):
            return commit_decision(store, request, head.commit_id, review)
        if head.commit_id == identity.original_base or request.revision is None:
            result = commit_decision(store, request, head.commit_id, review)
            if result.status != "STALE":
                return result
            if attempts_used >= policy.max_rebases or time.monotonic() >= deadline:
                return defer(
                    head.commit_id,
                    "rebase budget exhausted: baseline kept moving after "
                    f"{attempts_used} retries",
                )
            attempts_used += 1
            _record(
                audit,
                request,
                reason=result.reason,
                base_commit=head.commit_id,
                candidate_digest=last_candidate,
                attempt=attempt_number(),
            )
            continue
        if attempts_used >= policy.max_rebases or time.monotonic() >= deadline:
            return defer(
                head.commit_id,
                "rebase budget exhausted: baseline kept moving after "
                f"{attempts_used} retries",
            )
        try:
            original = _snapshot_for(store, identity.original_base, request.registry)
            current = _snapshot_for(store, head.commit_id, request.registry)
        except (HistoryError, SnapshotError) as exc:
            return _result(
                "NEEDS_RECOVERY",
                request,
                reason=f"snapshot verification failed: {exc}",
                base_commit=head.commit_id,
            )
        decision = rebase(original, current, request.revision, request.evidence)
        attempts_used += 1
        last_candidate = _decision_digest(decision, request)
        if decision.outcome in ("reject", "coordinate"):
            status: SettlementStatus = (
                "REJECTED" if decision.outcome == "reject" else "CONFLICT"
            )
            lease = acquire_writer(
                store.root, request.publisher, request.policy
            )
            if lease.status != "ACQUIRED":
                return _result(
                    cast(SettlementStatus, lease.status),
                    request,
                    reason=lease.reason,
                    base_commit=head.commit_id,
                    candidate_digest=last_candidate,
                )
            try:
                try:
                    locked_pointer = read_pointer(store)
                    locked_chain = read_history(store, locked_pointer)
                except HistoryError as exc:
                    return _result(
                        "NEEDS_RECOVERY",
                        request,
                        reason=f"storage fault: {exc}",
                    )
                if locked_chain.head.commit_id != head.commit_id:
                    if (
                        attempts_used >= policy.max_rebases
                        or time.monotonic() >= deadline
                    ):
                        return defer(
                            locked_chain.head.commit_id,
                            "rebase budget exhausted: baseline kept moving after "
                            f"{attempts_used} retries",
                        )
                    _record(
                        audit,
                        request,
                        reason="base commit changed before terminal verdict",
                        base_commit=locked_chain.head.commit_id,
                        candidate_digest=last_candidate,
                        attempt=attempt_number(),
                    )
                    continue
                if decision.outcome == "coordinate" and request.revision is not None:
                    peers = conflicting_peers(
                        current, request.revision, request.evidence
                    )
                    _pause_conflicts(
                        store,
                        request,
                        decision,
                        peers,
                        current,
                        head.commit_id,
                        head.snapshot_id,
                        head.snapshot_sha256,
                        lease,
                        archive,
                        permits,
                    )
                _record(
                    audit,
                    request,
                    status=status,
                    reason=decision.reason,
                    base_commit=head.commit_id,
                    candidate_digest=last_candidate,
                    attempt=attempt_number(),
                )
                return _result(
                    status,
                    request,
                    reason=decision.reason,
                    base_commit=head.commit_id,
                    candidate_digest=last_candidate,
                )
            finally:
                lease.release()
        updated_request = request
        commit_review = review
        if decision.outcome == "merge_evidence" and decision.revision is not None:
            updated_request = replace(
                request,
                revision=decision.revision,
                candidate_digest=last_candidate or "",
            )
        if decision.outcome == "no_update":
            commit_review = replace(
                review,
                outcome="no_update",
                publishable=False,
                reasons=(decision.reason,),
            )
        result = commit_decision(
            store, updated_request, head.commit_id, commit_review
        )
        if result.status == "STALE":
            _record(
                audit,
                request,
                reason=result.reason,
                base_commit=head.commit_id,
                candidate_digest=last_candidate,
                attempt=attempt_number(),
            )
            continue
        return result
