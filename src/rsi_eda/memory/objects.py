"""L07: immutable object addressing, exclusive storage and safe reads."""

import os
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

IdKind = Literal["experience", "skill", "skill_blob", "snapshot", "commit"]

_EXPERIENCE_ID = re.compile(r"exp-[0-9]{6}")
_SKILL_ID = re.compile(r"skill-[0-9]{6}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_TOKEN_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


@dataclass(frozen=True)
class ObjectIdentity:
    kind: IdKind
    key: str
    revision: int | None = None


@dataclass(frozen=True)
class ObjectRef:
    relative_path: str
    sha256: str
    size: int


class ObjectError(ValueError):
    """Storage error for immutable objects."""


class ObjectPathError(ObjectError):
    """Invalid identity, escaping path or symlink detected."""


class ObjectConflict(ObjectError):
    """An immutable object path already holds different bytes."""


class ObjectIntegrityError(ObjectError):
    """Read-back or digest verification failed."""


class ObjectMissing(ObjectError):
    """Requested object does not exist."""


def _require_revision(identity: ObjectIdentity) -> int:
    if type(identity.revision) is not int or identity.revision < 1:
        raise ObjectPathError(
            f"object {identity.key!r} requires a positive revision number"
        )
    return identity.revision


def identity_path(identity: ObjectIdentity) -> str:
    """Derive the relative path from a validated identity only."""
    if not isinstance(identity, ObjectIdentity):
        raise ObjectPathError("expected an ObjectIdentity")
    if identity.kind == "experience":
        if not _EXPERIENCE_ID.fullmatch(identity.key):
            raise ObjectPathError(f"invalid experience id {identity.key!r}")
        revision = _require_revision(identity)
        return f"experiences/{identity.key}/rev-{revision}.json"
    if identity.kind == "skill":
        if not _SKILL_ID.fullmatch(identity.key):
            raise ObjectPathError(f"invalid skill id {identity.key!r}")
        revision = _require_revision(identity)
        return f"skills/{identity.key}/rev-{revision}.json"
    if identity.kind == "skill_blob":
        if identity.revision is not None or not _DIGEST.fullmatch(identity.key):
            raise ObjectPathError(f"invalid skill blob identity {identity.key!r}")
        return f"skill_blobs/{identity.key}"
    if identity.kind == "snapshot":
        if identity.revision is not None or not _TOKEN_ID.fullmatch(identity.key):
            raise ObjectPathError(f"invalid snapshot id {identity.key!r}")
        return f"snapshots/{identity.key}.json"
    if identity.kind == "commit":
        if identity.revision is not None or not _TOKEN_ID.fullmatch(identity.key):
            raise ObjectPathError(f"invalid commit id {identity.key!r}")
        return f"commits/{identity.key}.json"
    raise ObjectPathError(f"unknown object kind {identity.kind!r}")


def _validate_relative(relative_path: str) -> list[str]:
    if not isinstance(relative_path, str) or not relative_path:
        raise ObjectPathError("relative path must be a non-empty string")
    if relative_path.startswith("/") or "\\" in relative_path:
        raise ObjectPathError(f"invalid relative path {relative_path!r}")
    parts = relative_path.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise ObjectPathError(f"invalid relative path {relative_path!r}")
    return parts


def safe_path(root: Path, relative_path: str) -> Path:
    """Resolve a relative path under root, rejecting escapes and symlinks."""
    parts = _validate_relative(relative_path)
    root_resolved = root.resolve()
    probe = root
    for index, part in enumerate(parts):
        probe = probe / part
        if probe.is_symlink():
            raise ObjectPathError(f"symlink not allowed in path {relative_path!r}")
        try:
            probe.lstat()
        except FileNotFoundError:
            break
        except OSError as exc:
            raise ObjectPathError(f"cannot inspect {relative_path!r}: {exc}") from exc
        if index < len(parts) - 1 and not probe.is_dir():
            raise ObjectPathError(
                f"non-directory component in path {relative_path!r}"
            )
    full = root / relative_path
    resolved = full.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ObjectPathError(f"path escapes store root: {relative_path!r}")
    return full


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class ObjectStore:
    """Immutable content store rooted at a memory directory."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    def store(self, identity: ObjectIdentity, payload: bytes) -> ObjectRef:
        if not isinstance(payload, (bytes, bytearray)):
            raise ObjectError("payload must be bytes")
        data = bytes(payload)
        relative = identity_path(identity)
        digest = sha256(data).hexdigest()
        self._root.mkdir(parents=True, exist_ok=True)
        target = safe_path(self._root, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target = safe_path(self._root, relative)
        if target.is_symlink():
            raise ObjectPathError(f"symlink not allowed: {relative!r}")
        if target.exists():
            if not target.is_file():
                raise ObjectPathError(f"object path is not a file: {relative!r}")
            existing = target.read_bytes()
            if sha256(existing).hexdigest() == digest:
                return ObjectRef(relative, digest, len(data))
            raise ObjectConflict(
                f"immutable object {relative!r} already holds different bytes"
            )
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(target, flags, 0o600)
        except FileExistsError:
            if target.is_file() and not target.is_symlink():
                existing = target.read_bytes()
                if sha256(existing).hexdigest() == digest:
                    return ObjectRef(relative, digest, len(data))
            raise ObjectConflict(
                f"immutable object {relative!r} already holds different bytes"
            ) from None
        except OSError as exc:
            raise ObjectPathError(f"cannot create {relative!r}: {exc}") from exc
        written_ok = False
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fsync(fd)
            written_ok = True
        finally:
            os.close(fd)
            if not written_ok:
                try:
                    target.unlink()
                except OSError:
                    pass
        readback = safe_path(self._root, relative).read_bytes()
        if sha256(readback).hexdigest() != digest or len(readback) != len(data):
            try:
                target.unlink()
            except OSError:
                pass
            raise ObjectIntegrityError(f"read-back mismatch for {relative!r}")
        _fsync_dir(target.parent)
        return ObjectRef(relative, digest, len(data))

    def read_path(
        self, relative_path: str, expected_sha256: str | None = None
    ) -> bytes:
        target = safe_path(self._root, relative_path)
        if target.is_symlink() or not target.is_file():
            raise ObjectMissing(f"missing object {relative_path!r}")
        try:
            data = target.read_bytes()
        except FileNotFoundError as exc:
            raise ObjectMissing(f"missing object {relative_path!r}") from exc
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str) or not _DIGEST.fullmatch(
                expected_sha256
            ):
                raise ObjectError("invalid expected sha256")
            if sha256(data).hexdigest() != expected_sha256:
                raise ObjectIntegrityError(
                    f"sha256 mismatch for {relative_path!r}"
                )
        return data

    def read(self, ref: ObjectRef) -> bytes:
        return self.read_path(ref.relative_path, ref.sha256)


def store_immutable(root: Path, identity: ObjectIdentity, payload: bytes) -> ObjectRef:
    """Store payload bytes exclusively and verify the bytes read back."""
    return ObjectStore(root).store(identity, payload)
