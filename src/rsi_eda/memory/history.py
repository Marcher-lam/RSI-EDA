"""L09: current pointer and reachable commit history verification."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, cast

from rsi_eda.memory.objects import (
    ObjectError,
    ObjectIdentity,
    ObjectStore,
    identity_path,
)
from rsi_eda.memory.request import canonical_bytes
from rsi_eda.memory.snapshot import SnapshotError, SnapshotRef, check_snapshot_ref

Operation = Literal["publish", "rollback", "settle_noop"]

_TOKEN = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_OPERATIONS = frozenset({"publish", "rollback", "settle_noop"})
_POINTER_KEYS = frozenset({"format_version", "commit_id", "snapshot_id", "sha256"})
_COMMIT_KEYS = frozenset(
    {
        "format_version",
        "commit_id",
        "parent_commit_id",
        "operation",
        "snapshot_id",
        "snapshot_sha256",
        "event_id",
        "request_digest",
        "timestamp",
        "reason",
    }
)


@dataclass(frozen=True)
class Pointer:
    format_version: int
    commit_id: str
    snapshot_id: str
    sha256: str


@dataclass(frozen=True)
class Commit:
    format_version: int
    commit_id: str
    parent_commit_id: str | None
    operation: Operation
    snapshot_id: str
    snapshot_sha256: str
    event_id: str
    request_digest: str
    timestamp: str
    reason: str


@dataclass(frozen=True)
class CommitChain:
    pointer: Pointer
    commits: tuple[Commit, ...]

    @property
    def head(self) -> Commit:
        return self.commits[0]

    def by_event(self, event_id: str) -> tuple[Commit, ...]:
        return tuple(commit for commit in self.commits if commit.event_id == event_id)


@dataclass(frozen=True)
class HistoryProblem:
    ref: str
    reason: str


class HistoryError(ValueError):
    def __init__(self, problems: Sequence[HistoryProblem]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(f"{p.ref}: {p.reason}" for p in self.problems))


def pointer_to_json(pointer: Pointer) -> dict[str, object]:
    return {
        "format_version": pointer.format_version,
        "commit_id": pointer.commit_id,
        "snapshot_id": pointer.snapshot_id,
        "sha256": pointer.sha256,
    }


def pointer_bytes(pointer: Pointer) -> bytes:
    return canonical_bytes(pointer_to_json(pointer))


def pointer_from_json(value: object) -> Pointer:
    if not isinstance(value, Mapping):
        raise ValueError("pointer must be an object")
    data = cast(Mapping[str, object], value)
    if set(data) != _POINTER_KEYS:
        raise ValueError("pointer fields do not match schema")
    fmt = data.get("format_version")
    if type(fmt) is not int or fmt != 1:
        raise ValueError("unsupported pointer format version")
    commit_id = data.get("commit_id")
    snapshot_id = data.get("snapshot_id")
    digest = data.get("sha256")
    if not isinstance(commit_id, str) or not _TOKEN.fullmatch(commit_id):
        raise ValueError("invalid pointer commit id")
    if not isinstance(snapshot_id, str) or not _TOKEN.fullmatch(snapshot_id):
        raise ValueError("invalid pointer snapshot id")
    if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
        raise ValueError("invalid pointer snapshot digest")
    return Pointer(
        format_version=1,
        commit_id=commit_id,
        snapshot_id=snapshot_id,
        sha256=digest,
    )


def read_pointer(store: ObjectStore) -> Pointer:
    try:
        raw = store.read_path("current.json")
    except ObjectError as exc:
        raise HistoryError([HistoryProblem("current.json", str(exc))]) from exc
    try:
        return pointer_from_json(json.loads(raw))
    except (ValueError, UnicodeDecodeError) as exc:
        raise HistoryError([HistoryProblem("current.json", str(exc))]) from exc


def commit_to_json(commit: Commit) -> dict[str, object]:
    return {
        "format_version": commit.format_version,
        "commit_id": commit.commit_id,
        "parent_commit_id": commit.parent_commit_id,
        "operation": commit.operation,
        "snapshot_id": commit.snapshot_id,
        "snapshot_sha256": commit.snapshot_sha256,
        "event_id": commit.event_id,
        "request_digest": commit.request_digest,
        "timestamp": commit.timestamp,
        "reason": commit.reason,
    }


def commit_bytes(commit: Commit) -> bytes:
    return canonical_bytes(commit_to_json(commit))


def new_commit_id(body: Mapping[str, object]) -> str:
    return sha256(canonical_bytes(body)).hexdigest()


def build_commit(
    *,
    parent_commit_id: str | None,
    operation: Operation,
    snapshot_id: str,
    snapshot_sha256: str,
    event_id: str,
    request_digest: str,
    timestamp: str,
    reason: str,
) -> Commit:
    body: dict[str, object] = {
        "format_version": 1,
        "parent_commit_id": parent_commit_id,
        "operation": operation,
        "snapshot_id": snapshot_id,
        "snapshot_sha256": snapshot_sha256,
        "event_id": event_id,
        "request_digest": request_digest,
        "timestamp": timestamp,
        "reason": reason,
    }
    commit_id = new_commit_id(body)
    return Commit(
        format_version=1,
        commit_id=commit_id,
        parent_commit_id=parent_commit_id,
        operation=operation,
        snapshot_id=snapshot_id,
        snapshot_sha256=snapshot_sha256,
        event_id=event_id,
        request_digest=request_digest,
        timestamp=timestamp,
        reason=reason,
    )


def commit_from_json(value: object) -> Commit:
    if not isinstance(value, Mapping):
        raise ValueError("commit must be an object")
    data = cast(Mapping[str, object], value)
    if set(data) != _COMMIT_KEYS:
        raise ValueError("commit fields do not match schema")
    fmt = data.get("format_version")
    if type(fmt) is not int or fmt != 1:
        raise ValueError("unsupported commit format version")
    commit_id = data.get("commit_id")
    if not isinstance(commit_id, str) or not _TOKEN.fullmatch(commit_id):
        raise ValueError("invalid commit id")
    parent = data.get("parent_commit_id")
    if parent is not None and (not isinstance(parent, str) or not _TOKEN.fullmatch(parent)):
        raise ValueError("invalid parent commit id")
    operation = data.get("operation")
    if not isinstance(operation, str) or operation not in _OPERATIONS:
        raise ValueError("unknown commit operation")
    snapshot_id = data.get("snapshot_id")
    if not isinstance(snapshot_id, str) or not _TOKEN.fullmatch(snapshot_id):
        raise ValueError("invalid snapshot id")
    snapshot_sha = data.get("snapshot_sha256")
    if not isinstance(snapshot_sha, str) or not _DIGEST.fullmatch(snapshot_sha):
        raise ValueError("invalid snapshot digest")
    event_id = data.get("event_id")
    if not isinstance(event_id, str) or not event_id.strip():
        raise ValueError("invalid event id")
    request_digest = data.get("request_digest")
    if not isinstance(request_digest, str) or not _DIGEST.fullmatch(request_digest):
        raise ValueError("invalid request digest")
    timestamp = data.get("timestamp")
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise ValueError("invalid timestamp")
    reason = data.get("reason")
    if not isinstance(reason, str):
        raise ValueError("invalid reason")
    return Commit(
        format_version=1,
        commit_id=commit_id,
        parent_commit_id=parent,
        operation=cast(Operation, operation),
        snapshot_id=snapshot_id,
        snapshot_sha256=snapshot_sha,
        event_id=event_id,
        request_digest=request_digest,
        timestamp=timestamp,
        reason=reason,
    )


def load_commit(store: ObjectStore, commit_id: str) -> Commit:
    try:
        path = identity_path(ObjectIdentity("commit", commit_id))
    except ObjectError as exc:
        raise HistoryError([HistoryProblem(commit_id, str(exc))]) from exc
    try:
        raw = store.read_path(path)
    except ObjectError as exc:
        raise HistoryError([HistoryProblem(commit_id, str(exc))]) from exc
    try:
        commit = commit_from_json(json.loads(raw))
    except (ValueError, UnicodeDecodeError) as exc:
        raise HistoryError([HistoryProblem(commit_id, f"invalid commit: {exc}")]) from exc
    if commit.commit_id != commit_id:
        raise HistoryError(
            [HistoryProblem(commit_id, "commit id does not match its file name")]
        )
    return commit


def read_history(store: ObjectStore, pointer: Pointer) -> CommitChain:
    commits: list[Commit] = []
    seen: set[str] = set()
    current_id = pointer.commit_id
    while True:
        if current_id in seen:
            raise HistoryError(
                [HistoryProblem(current_id, "cycle in commit history")]
            )
        seen.add(current_id)
        try:
            commit = load_commit(store, current_id)
        except HistoryError as exc:
            if commits:
                raise HistoryError(
                    [HistoryProblem(current_id, f"missing parent commit: {exc}")]
                ) from exc
            raise
        if not commits and (
            pointer.snapshot_id != commit.snapshot_id
            or pointer.sha256 != commit.snapshot_sha256
        ):
            raise HistoryError(
                [
                    HistoryProblem(
                        pointer.commit_id,
                        "pointer snapshot does not match head commit snapshot",
                    )
                ]
            )
        try:
            check_snapshot_ref(
                store, SnapshotRef(commit.snapshot_id, commit.snapshot_sha256)
            )
        except SnapshotError as exc:
            raise HistoryError(
                [
                    HistoryProblem(
                        commit.commit_id,
                        f"snapshot reference invalid: {problem.reason}",
                    )
                    for problem in exc.problems
                ]
            ) from exc
        if commits:
            parent_expected = commits[-1].parent_commit_id
            if parent_expected != commit.commit_id:
                raise HistoryError(
                    [HistoryProblem(current_id, "parent link is inconsistent")]
                )
        if commit.parent_commit_id is None and commit.operation != "publish":
            raise HistoryError(
                [
                    HistoryProblem(
                        commit.commit_id,
                        "genesis commit must be a publish creation",
                    )
                ]
            )
        commits.append(commit)
        if commit.parent_commit_id is None:
            break
        current_id = commit.parent_commit_id
    for commit in commits:
        body = {
            key: value
            for key, value in commit_to_json(commit).items()
            if key != "commit_id"
        }
        if new_commit_id(body) != commit.commit_id:
            raise HistoryError(
                [
                    HistoryProblem(
                        commit.commit_id,
                        "commit content does not match its id",
                    )
                ]
            )
    return CommitChain(pointer=pointer, commits=tuple(commits))
