"""L22: export a minimal empty or text-only frozen view."""

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

from rsi_eda.memory.evidence import EvidenceReview
from rsi_eda.memory.objects import ObjectIdentity, ObjectPathError, identity_path
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.revision import (
    Revision,
    Status,
    revision_to_bytes,
    revision_to_json,
)
from rsi_eda.memory.snapshot import Snapshot, manifest_bytes, snapshot_manifest

ViewKind = Literal["empty", "text"]


class ViewError(ValueError):
    """The snapshot cannot be frozen into a healthy view."""


@dataclass(frozen=True)
class ViewPolicy:
    kind: ViewKind
    permitted_statuses: tuple[Status, ...] = ("recommended",)
    policy_version: str = "1"


@dataclass(frozen=True)
class ExcludedEntry:
    experience_id: str
    revision: int
    reason: str


@dataclass(frozen=True)
class FrozenView:
    view_id: str
    kind: ViewKind
    source_snapshot_id: str
    source_snapshot_sha256: str
    policy_version: str
    permitted_revisions: tuple[tuple[str, int], ...]
    entries: tuple[Revision, ...]
    visible_sha256: str
    skill_whitelist: tuple[str, ...]
    excluded: tuple[ExcludedEntry, ...]


def _visible_digest(entries: Sequence[Revision]) -> str:
    return canonical_digest([revision_to_json(entry) for entry in entries])


def _excluded_digest(excluded: Sequence[ExcludedEntry]) -> str:
    return canonical_digest(
        [
            [item.experience_id, item.revision, item.reason]
            for item in excluded
        ]
    )


def _view_identity(
    *,
    kind: ViewKind,
    snapshot_id: str,
    snapshot_sha256: str,
    policy_version: str,
    permitted_revisions: tuple[tuple[str, int], ...],
    visible_sha256: str,
    skill_whitelist: tuple[str, ...],
    excluded_sha256: str,
) -> str:
    return canonical_digest(
        {
            "kind": kind,
            "snapshot_id": snapshot_id,
            "snapshot_sha256": snapshot_sha256,
            "policy_version": policy_version,
            "permitted_revisions": [
                [experience_id, revision]
                for experience_id, revision in permitted_revisions
            ],
            "visible_sha256": visible_sha256,
            "skill_whitelist": list(skill_whitelist),
            "excluded_sha256": excluded_sha256,
        }
    )


def _check_snapshot_source(snapshot: Snapshot) -> None:
    if snapshot.format_version != 1:
        raise ViewError("unsupported snapshot format version")
    if snapshot.skills:
        raise ViewError("snapshot lists skill dependencies; text view requires none")
    try:
        expected_path = identity_path(
            ObjectIdentity("snapshot", snapshot.snapshot_id)
        )
    except ObjectPathError as exc:
        raise ViewError(f"invalid snapshot identity: {exc}") from exc
    if snapshot.path != expected_path:
        raise ViewError("snapshot path does not match its identity")
    seen: set[str] = set()
    manifest_entries: list[dict[str, object]] = []
    for entry in snapshot.entries:
        if entry.experience_id in seen:
            raise ViewError("snapshot has duplicate experience id")
        seen.add(entry.experience_id)
        try:
            entry_path = identity_path(
                ObjectIdentity("experience", entry.experience_id, entry.revision)
            )
        except ObjectPathError as exc:
            raise ViewError(f"invalid snapshot entry identity: {exc}") from exc
        if entry.path != entry_path:
            raise ViewError("snapshot entry path does not match its identity")
        value = entry.value
        if (
            value.experience_id != entry.experience_id
            or value.revision != entry.revision
        ):
            raise ViewError("snapshot entry identity does not match its revision")
        if sha256(revision_to_bytes(value)).hexdigest() != entry.sha256:
            raise ViewError("snapshot entry content digest does not match its bytes")
        manifest_entries.append(
            {
                "experience_id": entry.experience_id,
                "revision": entry.revision,
                "path": entry.path,
                "sha256": entry.sha256,
            }
        )
    manifest = snapshot_manifest(
        parent_snapshot_id=snapshot.parent_snapshot_id,
        entries=manifest_entries,
    )
    if manifest["snapshot_id"] != snapshot.snapshot_id:
        raise ViewError("snapshot entries do not match its snapshot id")
    if sha256(manifest_bytes(manifest)).hexdigest() != snapshot.sha256:
        raise ViewError("snapshot manifest digest does not match the source snapshot")


def _check_evidence(snapshot: Snapshot, evidence: EvidenceReview) -> None:
    if evidence.problems:
        first = evidence.problems[0]
        raise ViewError(f"{first.ref}: {first.code}: {first.detail}")
    referenced = any(entry.value.evidence_refs for entry in snapshot.entries)
    if referenced and not evidence.publishable:
        raise ViewError("evidence review is not publishable for this snapshot")
    by_id = {fact.evidence_id: fact for fact in evidence.facts}
    for entry in snapshot.entries:
        revision = entry.value
        for ref in revision.evidence_refs:
            fact = by_id.get(ref)
            if fact is None:
                raise ViewError(
                    f"{revision.experience_id}: missing evidence {ref}"
                )
            if fact.rule_bundle != revision.match.rule_bundle:
                raise ViewError(
                    f"{revision.experience_id}: evidence {ref} belongs to an "
                    "incompatible rule bundle"
                )


def export_view(
    snapshot: Snapshot,
    policy: ViewPolicy,
    evidence: EvidenceReview,
) -> FrozenView:
    _check_snapshot_source(snapshot)
    ordered = sorted(
        snapshot.entries, key=lambda item: (item.experience_id, item.revision)
    )
    visible: list[Revision] = []
    excluded: list[ExcludedEntry] = []
    for entry in ordered:
        value = entry.value
        if policy.kind == "empty":
            excluded.append(
                ExcludedEntry(
                    entry.experience_id,
                    entry.revision,
                    "empty view policy excludes all experiences",
                )
            )
        elif value.status in policy.permitted_statuses:
            visible.append(value)
        else:
            excluded.append(
                ExcludedEntry(
                    entry.experience_id,
                    entry.revision,
                    f"status {value.status} is not permitted in this view",
                )
            )
    _check_evidence(snapshot, evidence)
    entries = tuple(visible)
    permitted = tuple((value.experience_id, value.revision) for value in entries)
    visible_sha = _visible_digest(entries)
    whitelist: tuple[str, ...] = ()
    view_id = _view_identity(
        kind=policy.kind,
        snapshot_id=snapshot.snapshot_id,
        snapshot_sha256=snapshot.sha256,
        policy_version=policy.policy_version,
        permitted_revisions=permitted,
        visible_sha256=visible_sha,
        skill_whitelist=whitelist,
        excluded_sha256=_excluded_digest(excluded),
    )
    return FrozenView(
        view_id=view_id,
        kind=policy.kind,
        source_snapshot_id=snapshot.snapshot_id,
        source_snapshot_sha256=snapshot.sha256,
        policy_version=policy.policy_version,
        permitted_revisions=permitted,
        entries=entries,
        visible_sha256=visible_sha,
        skill_whitelist=whitelist,
        excluded=tuple(excluded),
    )


def verify_frozen_view(view: FrozenView) -> FrozenView:
    if _visible_digest(view.entries) != view.visible_sha256:
        raise ViewError("visible content digest does not match the frozen view")
    permitted = tuple(
        (entry.experience_id, entry.revision) for entry in view.entries
    )
    if permitted != view.permitted_revisions:
        raise ViewError("permitted revisions do not match the visible entries")
    expected = _view_identity(
        kind=view.kind,
        snapshot_id=view.source_snapshot_id,
        snapshot_sha256=view.source_snapshot_sha256,
        policy_version=view.policy_version,
        permitted_revisions=view.permitted_revisions,
        visible_sha256=view.visible_sha256,
        skill_whitelist=view.skill_whitelist,
        excluded_sha256=_excluded_digest(view.excluded),
    )
    if expected != view.view_id:
        raise ViewError("view identity digest does not match the frozen view")
    return view
