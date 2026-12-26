"""L23: lock the read version at start and restore it on resume."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, cast

from rsi_eda.memory.history import HistoryError, load_commit, read_history, read_pointer
from rsi_eda.memory.objects import ObjectError, ObjectStore
from rsi_eda.memory.revision import FactRegistry, Revision, validate_revision
from rsi_eda.memory.snapshot import (
    Snapshot,
    SnapshotError,
    SnapshotRef,
    verify_snapshot,
)
from rsi_eda.memory.view import (
    ExcludedEntry,
    FrozenView,
    ViewError,
    ViewKind,
    verify_frozen_view,
)

BindingMode = Literal["repair", "acceptance", "evaluation"]
LoadStatus = Literal["LOADED", "DEGRADED", "INVALID"]

_VIEW_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
_KINDS = frozenset({"empty", "text"})


@dataclass(frozen=True)
class BindingRequest:
    mode: BindingMode
    registry: FactRegistry
    retrieval_strategy: str = "rank-v1"
    snapshot_ref: SnapshotRef | None = None
    expected_commit: str | None = None
    view_id: str | None = None
    view_sha256: str | None = None
    allow_empty_fallback: bool = False


@dataclass(frozen=True)
class Binding:
    mode: BindingMode
    commit_id: str | None
    snapshot_id: str | None
    snapshot_sha256: str | None
    view_id: str | None
    view_sha256: str | None
    retrieval_strategy: str
    entries: tuple[Revision, ...]
    status: LoadStatus
    reason: str


class _BindingError(ValueError):
    pass


def _view_path(view_id: str) -> str:
    if not _VIEW_ID.fullmatch(view_id):
        raise _BindingError(f"invalid view id {view_id!r}")
    return f"views/{view_id}.json"


def _parse_frozen_view(
    record: dict[str, object], view_id: str, registry: FactRegistry
) -> FrozenView:
    kind_raw = record.get("kind")
    if not isinstance(kind_raw, str) or kind_raw not in _KINDS:
        raise _BindingError("view kind is invalid")
    kind = cast(ViewKind, kind_raw)
    source_id = record.get("source_snapshot_id")
    source_sha = record.get("source_snapshot_sha256")
    policy_version = record.get("policy_version")
    visible_sha = record.get("visible_sha256")
    if (
        not isinstance(source_id, str)
        or not isinstance(source_sha, str)
        or not isinstance(policy_version, str)
        or not policy_version
        or not isinstance(visible_sha, str)
    ):
        raise _BindingError("view lacks source snapshot, policy, or content digest")
    raw_permitted = record.get("permitted_revisions")
    if not isinstance(raw_permitted, list):
        raise _BindingError("view permitted revisions must be an array")
    permitted: list[tuple[str, int]] = []
    for item in cast(list[object], raw_permitted):
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not isinstance(item[0], str)
            or type(item[1]) is not int
        ):
            raise _BindingError("view permitted revision is invalid")
        permitted.append((item[0], item[1]))
    raw_whitelist = record.get("skill_whitelist")
    if not isinstance(raw_whitelist, list) or any(
        not isinstance(item, str) for item in cast(list[object], raw_whitelist)
    ):
        raise _BindingError("view skill whitelist is invalid")
    whitelist = tuple(cast(list[str], raw_whitelist))
    if whitelist:
        raise _BindingError("text view must not whitelist skills")
    raw_entries = record.get("entries")
    if not isinstance(raw_entries, list):
        raise _BindingError("view entries must be an array")
    entries: list[Revision] = []
    for item in cast(list[object], raw_entries):
        if not isinstance(item, dict):
            raise _BindingError("view entry must be an object")
        try:
            entries.append(
                validate_revision(cast(dict[str, object], item), registry)
            )
        except ValueError as exc:
            raise _BindingError(f"invalid view entry: {exc}") from exc
    raw_excluded = record.get("excluded")
    if not isinstance(raw_excluded, list):
        raise _BindingError("view excluded audit must be an array")
    excluded: list[ExcludedEntry] = []
    for item in cast(list[object], raw_excluded):
        if not isinstance(item, dict):
            raise _BindingError("excluded audit entry must be an object")
        excluded_entry = cast(dict[str, object], item)
        experience_id = excluded_entry.get("experience_id")
        revision = excluded_entry.get("revision")
        reason = excluded_entry.get("reason")
        if (
            not isinstance(experience_id, str)
            or type(revision) is not int
            or not isinstance(reason, str)
        ):
            raise _BindingError("excluded audit entry fields are invalid")
        excluded.append(
            ExcludedEntry(
                experience_id=experience_id, revision=revision, reason=reason
            )
        )
    view = FrozenView(
        view_id=view_id,
        kind=kind,
        source_snapshot_id=source_id,
        source_snapshot_sha256=source_sha,
        policy_version=policy_version,
        permitted_revisions=tuple(permitted),
        entries=tuple(entries),
        visible_sha256=visible_sha,
        skill_whitelist=whitelist,
        excluded=tuple(excluded),
    )
    try:
        verify_frozen_view(view)
    except ViewError as exc:
        raise _BindingError(f"frozen view verification failed: {exc}") from exc
    return view


def _verify_snapshot(
    store: ObjectStore, ref: SnapshotRef, registry: FactRegistry
) -> Snapshot:
    try:
        return verify_snapshot(store, ref, registry)
    except SnapshotError as exc:
        raise _BindingError(str(exc)) from exc


def _check_view_members(view: FrozenView, snapshot: Snapshot) -> None:
    by_key = {
        (entry.experience_id, entry.revision): entry.value
        for entry in snapshot.entries
    }
    if len(by_key) != len(snapshot.entries):
        raise _BindingError("source snapshot has duplicate entries")
    visible: set[tuple[str, int]] = set()
    for entry in view.entries:
        key = (entry.experience_id, entry.revision)
        if key in visible:
            raise _BindingError("view lists a member more than once")
        visible.add(key)
        source = by_key.get(key)
        if source is None:
            raise _BindingError(
                "view entry is not a member of the source snapshot"
            )
        if source != entry:
            raise _BindingError(
                "view entry does not match the source snapshot"
            )
    excluded: set[tuple[str, int]] = set()
    for item in view.excluded:
        key = (item.experience_id, item.revision)
        if key in excluded or key in visible:
            raise _BindingError("view excluded audit overlaps its entries")
        excluded.add(key)
        if key not in by_key:
            raise _BindingError(
                "view excluded entry is not a member of the source snapshot"
            )
    if visible | excluded != set(by_key):
        raise _BindingError("view does not cover the source snapshot entries")


def _check_commit(
    store: ObjectStore,
    commit_id: str | None,
    snapshot_id: str,
    snapshot_sha: str,
) -> str | None:
    if commit_id is None:
        return None
    try:
        commit = load_commit(store, commit_id)
    except HistoryError as exc:
        raise _BindingError(f"commit not readable: {exc}") from exc
    if commit.snapshot_id != snapshot_id or commit.snapshot_sha256 != snapshot_sha:
        raise _BindingError("commit does not point to the expected snapshot")
    return commit_id


def _clock(snapshot: Snapshot) -> tuple[Revision, ...]:
    return tuple(
        sorted(
            (entry.value for entry in snapshot.entries),
            key=lambda item: item.experience_id,
        )
    )


def _load_frozen(request: BindingRequest, store: ObjectStore) -> Binding:
    if request.view_id is None or request.view_sha256 is None:
        raise _BindingError(
            "frozen task requires an explicit view id and expected view digest"
        )
    if request.expected_commit is None or request.snapshot_ref is None:
        raise _BindingError(
            "frozen task requires an expected commit and snapshot manifest"
        )
    try:
        raw = store.read_path(_view_path(request.view_id))
    except (ObjectError, _BindingError) as exc:
        raise _BindingError(f"view not readable: {exc}") from exc
    if sha256(raw).hexdigest() != request.view_sha256:
        raise _BindingError("view digest does not match the expected digest")
    try:
        parsed = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise _BindingError(f"invalid view JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise _BindingError("view must be an object")
    record = cast(dict[str, object], parsed)
    if record.get("view_id") != request.view_id:
        raise _BindingError("view id does not match its file name")
    view = _parse_frozen_view(record, request.view_id, request.registry)
    if (
        view.source_snapshot_id != request.snapshot_ref.snapshot_id
        or view.source_snapshot_sha256 != request.snapshot_ref.sha256
    ):
        raise _BindingError(
            "view source snapshot does not match the expected manifest"
        )
    snapshot = _verify_snapshot(store, request.snapshot_ref, request.registry)
    _check_view_members(view, snapshot)
    commit_id = _check_commit(
        store,
        request.expected_commit,
        view.source_snapshot_id,
        view.source_snapshot_sha256,
    )
    return Binding(
        mode=request.mode,
        commit_id=commit_id,
        snapshot_id=view.source_snapshot_id,
        snapshot_sha256=view.source_snapshot_sha256,
        view_id=view.view_id,
        view_sha256=request.view_sha256,
        retrieval_strategy=request.retrieval_strategy,
        entries=view.entries,
        status="LOADED",
        reason="",
    )


def _load_repair(request: BindingRequest, store: ObjectStore) -> Binding:
    commit_id = request.expected_commit
    if request.snapshot_ref is not None:
        snapshot = _verify_snapshot(store, request.snapshot_ref, request.registry)
        snapshot_id = request.snapshot_ref.snapshot_id
        snapshot_sha = request.snapshot_ref.sha256
    else:
        try:
            pointer = read_pointer(store)
            chain = read_history(store, pointer)
        except HistoryError as exc:
            raise _BindingError(f"history not readable: {exc}") from exc
        head = chain.head
        snapshot_id = head.snapshot_id
        snapshot_sha = head.snapshot_sha256
        snapshot = _verify_snapshot(
            store, SnapshotRef(snapshot_id, snapshot_sha), request.registry
        )
        commit_id = head.commit_id
    commit_id = _check_commit(store, commit_id, snapshot_id, snapshot_sha)
    return Binding(
        mode=request.mode,
        commit_id=commit_id,
        snapshot_id=snapshot_id,
        snapshot_sha256=snapshot_sha,
        view_id=None,
        view_sha256=None,
        retrieval_strategy=request.retrieval_strategy,
        entries=_clock(snapshot),
        status="LOADED",
        reason="",
    )


def _restore(
    request: BindingRequest, store: ObjectStore, previous: Binding
) -> Binding:
    if previous.status in ("INVALID", "DEGRADED"):
        return previous
    if previous.view_id is not None:
        if previous.view_sha256 is None:
            raise _BindingError("bound view digest is missing")
        try:
            raw = store.read_path(_view_path(previous.view_id))
        except (ObjectError, _BindingError) as exc:
            raise _BindingError(f"view not readable: {exc}") from exc
        if sha256(raw).hexdigest() != previous.view_sha256:
            raise _BindingError("view digest does not match the bound digest")
        try:
            parsed = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise _BindingError(f"invalid view JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise _BindingError("view must be an object")
        record = cast(dict[str, object], parsed)
        if record.get("view_id") != previous.view_id:
            raise _BindingError("view id does not match its file name")
        view = _parse_frozen_view(record, previous.view_id, request.registry)
        if (
            previous.snapshot_id != view.source_snapshot_id
            or previous.snapshot_sha256 != view.source_snapshot_sha256
        ):
            raise _BindingError("view source snapshot does not match the binding")
        snapshot = _verify_snapshot(
            store,
            SnapshotRef(view.source_snapshot_id, view.source_snapshot_sha256),
            request.registry,
        )
        _check_view_members(view, snapshot)
        _check_commit(
            store,
            previous.commit_id,
            view.source_snapshot_id,
            view.source_snapshot_sha256,
        )
        return Binding(
            mode=previous.mode,
            commit_id=previous.commit_id,
            snapshot_id=view.source_snapshot_id,
            snapshot_sha256=view.source_snapshot_sha256,
            view_id=previous.view_id,
            view_sha256=previous.view_sha256,
            retrieval_strategy=previous.retrieval_strategy,
            entries=view.entries,
            status="LOADED",
            reason="",
        )
    if previous.snapshot_id is None or previous.snapshot_sha256 is None:
        raise _BindingError("bound snapshot identity is missing")
    snapshot = _verify_snapshot(
        store,
        SnapshotRef(previous.snapshot_id, previous.snapshot_sha256),
        request.registry,
    )
    _check_commit(
        store, previous.commit_id, previous.snapshot_id, previous.snapshot_sha256
    )
    return Binding(
        mode=previous.mode,
        commit_id=previous.commit_id,
        snapshot_id=previous.snapshot_id,
        snapshot_sha256=previous.snapshot_sha256,
        view_id=None,
        view_sha256=None,
        retrieval_strategy=previous.retrieval_strategy,
        entries=_clock(snapshot),
        status="LOADED",
        reason="",
    )


def _invalid(mode: BindingMode, request: BindingRequest, reason: str) -> Binding:
    return Binding(
        mode=mode,
        commit_id=None,
        snapshot_id=None,
        snapshot_sha256=None,
        view_id=None,
        view_sha256=None,
        retrieval_strategy=request.retrieval_strategy,
        entries=(),
        status="INVALID",
        reason=reason,
    )


def bind(
    request: BindingRequest,
    store: ObjectStore,
    previous: Binding | None,
) -> Binding:
    mode = previous.mode if previous is not None else request.mode
    try:
        if previous is not None:
            return _restore(request, store, previous)
        if request.mode in ("acceptance", "evaluation"):
            return _load_frozen(request, store)
        return _load_repair(request, store)
    except _BindingError as exc:
        if (
            previous is None
            and request.mode == "repair"
            and request.allow_empty_fallback
        ):
            return Binding(
                mode=request.mode,
                commit_id=None,
                snapshot_id=None,
                snapshot_sha256=None,
                view_id=None,
                view_sha256=None,
                retrieval_strategy=request.retrieval_strategy,
                entries=(),
                status="DEGRADED",
                reason=str(exc),
            )
        return _invalid(mode, request, str(exc))
