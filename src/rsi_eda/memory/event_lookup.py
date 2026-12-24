"""L13: settle lookup by event id and original request digest."""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from rsi_eda.memory.history import CommitChain
from rsi_eda.memory.objects import ObjectPathError, safe_path
from rsi_eda.memory.request import RequestIdentity

_EVENT_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_RETRYABLE_STATUSES = frozenset({"BUSY", "DEFERRED"})
_AUDIT_KEYS = frozenset(
    {
        "format_version",
        "event_id",
        "request_digest",
        "status",
        "reason",
        "base_commit",
        "candidate_digest",
        "attempt",
        "sequence",
    }
)

EventOutcome = Literal["REPLAYED", "CONFLICT", "RETRYABLE", "AUDIT_ONLY", "UNKNOWN"]


@dataclass(frozen=True)
class AuditRecord:
    event_id: str
    request_digest: str
    status: str
    reason: str
    base_commit: str | None = None
    candidate_digest: str | None = None
    attempt: int = 1
    sequence: int = 0


@dataclass(frozen=True)
class EventLookup:
    outcome: EventOutcome
    event_id: str
    request_digest: str
    commit_id: str | None
    operation: str | None
    reason: str
    retryable: bool
    audit_status: str | None
    published: bool


def audit_to_json(record: AuditRecord) -> dict[str, object]:
    return {
        "format_version": 1,
        "event_id": record.event_id,
        "request_digest": record.request_digest,
        "status": record.status,
        "reason": record.reason,
        "base_commit": record.base_commit,
        "candidate_digest": record.candidate_digest,
        "attempt": record.attempt,
        "sequence": record.sequence,
    }


def audit_from_json(value: object) -> AuditRecord:
    if not isinstance(value, dict):
        raise ValueError("audit record must be an object")
    data = cast(dict[str, object], value)
    if set(data) != _AUDIT_KEYS:
        raise ValueError("audit record fields do not match schema")
    if data.get("format_version") != 1:
        raise ValueError("unsupported audit format version")
    event_id = data.get("event_id")
    request_digest = data.get("request_digest")
    status = data.get("status")
    reason = data.get("reason")
    base_commit = data.get("base_commit")
    candidate_digest = data.get("candidate_digest")
    attempt = data.get("attempt")
    sequence = data.get("sequence")
    if not isinstance(event_id, str) or not _EVENT_ID.fullmatch(event_id):
        raise ValueError("invalid audit event id")
    if not isinstance(request_digest, str) or len(request_digest) != 64:
        raise ValueError("invalid audit request digest")
    if not isinstance(status, str) or not status:
        raise ValueError("invalid audit status")
    if not isinstance(reason, str):
        raise ValueError("invalid audit reason")
    if base_commit is not None and not isinstance(base_commit, str):
        raise ValueError("invalid audit base commit")
    if candidate_digest is not None and not isinstance(candidate_digest, str):
        raise ValueError("invalid audit candidate digest")
    if type(attempt) is not int or attempt < 1:
        raise ValueError("invalid audit attempt")
    if type(sequence) is not int or sequence < 1:
        raise ValueError("invalid audit sequence")
    return AuditRecord(
        event_id=event_id,
        request_digest=request_digest,
        status=status,
        reason=reason,
        base_commit=base_commit,
        candidate_digest=candidate_digest,
        attempt=attempt,
        sequence=sequence,
    )


class AuditLog:
    """Non-publish proposal audit under <root>/audit/proposals/<event_id>/."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    def _event_dir(self, event_id: str) -> Path:
        if not _EVENT_ID.fullmatch(event_id):
            raise ValueError(f"invalid event id {event_id!r}")
        relative = f"audit/proposals/{event_id}"
        try:
            return safe_path(self._root, relative)
        except ObjectPathError:
            raise ValueError(f"unsafe audit path for event {event_id!r}") from None

    def append(self, record: AuditRecord) -> AuditRecord:
        directory = self._event_dir(record.event_id)
        directory.mkdir(parents=True, exist_ok=True)
        directory = self._event_dir(record.event_id)
        existing = sorted(directory.glob("*.json"))
        sequence = record.sequence
        if sequence < 1:
            highest = 0
            for item in existing:
                stem = item.stem
                if stem.isdigit():
                    highest = max(highest, int(stem))
            sequence = highest + 1
        stored = AuditRecord(
            event_id=record.event_id,
            request_digest=record.request_digest,
            status=record.status,
            reason=record.reason,
            base_commit=record.base_commit,
            candidate_digest=record.candidate_digest,
            attempt=record.attempt,
            sequence=sequence,
        )
        path = directory / f"{sequence:04d}.json"
        raw = json.dumps(
            audit_to_json(stored),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            view = memoryview(raw)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        return stored

    def for_event(self, event_id: str) -> tuple[AuditRecord, ...]:
        if not _EVENT_ID.fullmatch(event_id):
            return ()
        directory = self._event_dir(event_id)
        if not directory.is_dir():
            return ()
        records: list[AuditRecord] = []
        for path in sorted(directory.glob("*.json")):
            records.append(audit_from_json(json.loads(path.read_bytes())))
        return tuple(records)

    def records(self) -> tuple[AuditRecord, ...]:
        proposals = self._root / "audit" / "proposals"
        if not proposals.is_dir():
            return ()
        found: list[AuditRecord] = []
        for directory in sorted(proposals.iterdir()):
            if directory.is_dir() and _EVENT_ID.fullmatch(directory.name):
                found.extend(self.for_event(directory.name))
        return tuple(found)


def lookup_event(
    history: CommitChain, audit: AuditLog, identity: RequestIdentity
) -> EventLookup:
    committed = [
        commit for commit in history.commits if commit.event_id == identity.event_id
    ]
    if committed:
        for commit in committed:
            if commit.request_digest == identity.request_digest:
                return EventLookup(
                    outcome="REPLAYED",
                    event_id=identity.event_id,
                    request_digest=identity.request_digest,
                    commit_id=commit.commit_id,
                    operation=commit.operation,
                    reason=commit.reason,
                    retryable=False,
                    audit_status=None,
                    published=True,
                )
        return EventLookup(
            outcome="CONFLICT",
            event_id=identity.event_id,
            request_digest=identity.request_digest,
            commit_id=None,
            operation=None,
            reason="event id already committed with a different request digest",
            retryable=False,
            audit_status=None,
            published=False,
        )
    records = audit.for_event(identity.event_id)
    if records:
        for record in records:
            if record.request_digest != identity.request_digest:
                return EventLookup(
                    outcome="CONFLICT",
                    event_id=identity.event_id,
                    request_digest=identity.request_digest,
                    commit_id=None,
                    operation=None,
                    reason=(
                        "event id reused with a different request digest in the audit"
                    ),
                    retryable=False,
                    audit_status=None,
                    published=False,
                )
        terminal = [
            record
            for record in records
            if record.status not in _RETRYABLE_STATUSES
        ]
        if terminal:
            latest = max(terminal, key=lambda record: record.sequence)
            return EventLookup(
                outcome="AUDIT_ONLY",
                event_id=identity.event_id,
                request_digest=identity.request_digest,
                commit_id=None,
                operation=None,
                reason=f"non-publish decision {latest.status}: {latest.reason}",
                retryable=False,
                audit_status=latest.status,
                published=False,
            )
        return EventLookup(
            outcome="RETRYABLE",
            event_id=identity.event_id,
            request_digest=identity.request_digest,
            commit_id=None,
            operation=None,
            reason=(
                "only retryable BUSY/DEFERRED attempts recorded; "
                "the original request may be retried"
            ),
            retryable=True,
            audit_status=None,
            published=False,
        )
    return EventLookup(
        outcome="UNKNOWN",
        event_id=identity.event_id,
        request_digest=identity.request_digest,
        commit_id=None,
        operation=None,
        reason="no settled event found",
        retryable=False,
        audit_status=None,
        published=False,
    )
