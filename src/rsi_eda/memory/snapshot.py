"""L08: verify complete snapshot manifests and their referenced revisions."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import cast

from rsi_eda.memory.objects import (
    ObjectError,
    ObjectIdentity,
    ObjectPathError,
    ObjectStore,
    identity_path,
)
from rsi_eda.memory.request import canonical_bytes
from rsi_eda.memory.revision import (
    FactRegistry,
    Revision,
    validate_revision,
)

_SNAPSHOT_SCHEMA = 1


@dataclass(frozen=True)
class SnapshotRef:
    snapshot_id: str
    sha256: str


@dataclass(frozen=True)
class SnapshotEntry:
    experience_id: str
    revision: int
    path: str
    sha256: str
    value: Revision


@dataclass(frozen=True)
class Snapshot:
    format_version: int
    snapshot_id: str
    parent_snapshot_id: str | None
    entries: tuple[SnapshotEntry, ...]
    skills: tuple[str, ...]
    path: str
    sha256: str

    def revision_for(self, experience_id: str) -> Revision | None:
        for entry in self.entries:
            if entry.experience_id == experience_id:
                return entry.value
        return None


@dataclass(frozen=True)
class SnapshotProblem:
    ref: str
    reason: str


class SnapshotError(ValueError):
    def __init__(self, problems: Sequence[SnapshotProblem]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(f"{p.ref}: {p.reason}" for p in self.problems))


def snapshot_id_for(body: Mapping[str, object], /) -> str:
    return sha256(canonical_bytes(body)).hexdigest()


def snapshot_manifest(
    *,
    parent_snapshot_id: str | None,
    entries: Sequence[Mapping[str, object]],
    skills: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    body: dict[str, object] = {
        "format_version": _SNAPSHOT_SCHEMA,
        "parent_snapshot_id": parent_snapshot_id,
        "entries": [dict(entry) for entry in entries],
        "skills": [dict(skill) for skill in skills],
    }
    manifest = dict(body)
    manifest["snapshot_id"] = snapshot_id_for(body)
    return manifest


def manifest_bytes(manifest: Mapping[str, object]) -> bytes:
    return canonical_bytes(manifest)


_MANIFEST_KEYS = frozenset(
    {"format_version", "snapshot_id", "parent_snapshot_id", "entries", "skills"}
)


def check_snapshot_ref(
    store: ObjectStore, snapshot_ref: SnapshotRef
) -> dict[str, object]:
    snapshot_ref = SnapshotRef(snapshot_ref.snapshot_id, snapshot_ref.sha256)
    try:
        path = identity_path(ObjectIdentity("snapshot", snapshot_ref.snapshot_id))
    except ObjectPathError as exc:
        raise SnapshotError(
            [SnapshotProblem(snapshot_ref.snapshot_id, str(exc))]
        ) from exc
    try:
        raw = store.read_path(path, snapshot_ref.sha256)
    except ObjectError as exc:
        raise SnapshotError(
            [SnapshotProblem(snapshot_ref.snapshot_id, str(exc))]
        ) from exc
    try:
        parsed = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise SnapshotError(
            [SnapshotProblem(snapshot_ref.snapshot_id, f"invalid manifest JSON: {exc}")]
        ) from exc
    if not isinstance(parsed, dict):
        raise SnapshotError(
            [SnapshotProblem(snapshot_ref.snapshot_id, "manifest must be an object")]
        )
    manifest = cast(dict[str, object], parsed)
    problems: list[SnapshotProblem] = []
    for key in manifest:
        if key not in _MANIFEST_KEYS:
            problems.append(
                SnapshotProblem(snapshot_ref.snapshot_id, f"unknown field {key}")
            )
    fmt = manifest.get("format_version")
    if type(fmt) is not int or fmt != _SNAPSHOT_SCHEMA:
        problems.append(
            SnapshotProblem(snapshot_ref.snapshot_id, "unsupported format version")
        )
    if manifest.get("snapshot_id") != snapshot_ref.snapshot_id:
        problems.append(
            SnapshotProblem(snapshot_ref.snapshot_id, "snapshot id does not match reference")
        )
    parent = manifest.get("parent_snapshot_id")
    if parent is not None:
        if not isinstance(parent, str):
            problems.append(
                SnapshotProblem(snapshot_ref.snapshot_id, "parent snapshot id must be a string")
            )
        else:
            try:
                identity_path(ObjectIdentity("snapshot", parent))
            except ObjectPathError:
                problems.append(
                    SnapshotProblem(snapshot_ref.snapshot_id, "invalid parent snapshot id")
                )
    if not isinstance(manifest.get("entries"), list):
        problems.append(SnapshotProblem(snapshot_ref.snapshot_id, "entries must be an array"))
    skills_raw = manifest.get("skills")
    if not isinstance(skills_raw, list):
        problems.append(SnapshotProblem(snapshot_ref.snapshot_id, "skills must be an array"))
    else:
        for index, raw_skill in enumerate(cast(list[object], skills_raw)):
            label = f"skills[{index}]"
            if isinstance(raw_skill, dict):
                skill_id = cast(dict[str, object], raw_skill).get("skill_id")
                if isinstance(skill_id, str) and skill_id.strip():
                    label = skill_id
            problems.append(
                SnapshotProblem(label, "unsupported skill dependency must not be silently dropped")
            )
    body = {key: value for key, value in manifest.items() if key != "snapshot_id"}
    if isinstance(manifest.get("snapshot_id"), str) and (
        snapshot_id_for(body) != manifest["snapshot_id"]
    ):
        problems.append(
            SnapshotProblem(snapshot_ref.snapshot_id, "manifest identity digest mismatch")
        )
    if problems:
        raise SnapshotError(problems)
    return manifest


def verify_snapshot(
    store: ObjectStore, snapshot_ref: SnapshotRef, registry: FactRegistry
) -> Snapshot:
    manifest = check_snapshot_ref(store, snapshot_ref)
    entries_raw = cast(list[object], manifest["entries"])
    problems: list[SnapshotProblem] = []
    entries: list[SnapshotEntry] = []
    seen_ids: set[str] = set()
    for index, raw_entry in enumerate(entries_raw):
        base_ref = f"entries[{index}]"
        if not isinstance(raw_entry, dict):
            problems.append(SnapshotProblem(base_ref, "entry must be an object"))
            continue
        data = cast(dict[str, object], raw_entry)
        experience_id = data.get("experience_id")
        revision = data.get("revision")
        path = data.get("path")
        digest = data.get("sha256")
        if (
            not isinstance(experience_id, str)
            or type(revision) is not int
            or not isinstance(path, str)
            or not isinstance(digest, str)
        ):
            problems.append(SnapshotProblem(base_ref, "entry fields are invalid"))
            continue
        if experience_id in seen_ids:
            problems.append(
                SnapshotProblem(experience_id, "duplicate experience id in snapshot")
            )
            continue
        seen_ids.add(experience_id)
        try:
            expected_path = identity_path(
                ObjectIdentity("experience", experience_id, revision)
            )
        except ObjectPathError as exc:
            problems.append(SnapshotProblem(experience_id, str(exc)))
            continue
        if path != expected_path:
            problems.append(
                SnapshotProblem(
                    experience_id, "entry path does not match its identity"
                )
            )
            continue
        try:
            blob = store.read_path(path, digest)
        except ObjectError as exc:
            problems.append(SnapshotProblem(experience_id, str(exc)))
            continue
        try:
            parsed = json.loads(blob)
            value = validate_revision(parsed, registry, None)
        except (ValueError, UnicodeDecodeError) as exc:
            problems.append(
                SnapshotProblem(experience_id, f"invalid revision: {exc}")
            )
            continue
        if value.experience_id != experience_id or value.revision != revision:
            problems.append(
                SnapshotProblem(experience_id, "revision identity does not match entry")
            )
            continue
        entries.append(
            SnapshotEntry(
                experience_id=experience_id,
                revision=revision,
                path=path,
                sha256=digest,
                value=value,
            )
        )
    if problems:
        raise SnapshotError(problems)
    parent_raw = manifest["parent_snapshot_id"]
    parent = cast(str | None, parent_raw) if isinstance(parent_raw, str) else None
    return Snapshot(
        format_version=_SNAPSHOT_SCHEMA,
        snapshot_id=snapshot_ref.snapshot_id,
        parent_snapshot_id=parent,
        entries=tuple(entries),
        skills=(),
        path=identity_path(ObjectIdentity("snapshot", snapshot_ref.snapshot_id)),
        sha256=snapshot_ref.sha256,
    )
