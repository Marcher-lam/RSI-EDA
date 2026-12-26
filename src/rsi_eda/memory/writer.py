"""L10: exclusive single-writer lock for one local memory library."""

import errno
import fcntl
import json
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

LeaseStatus = Literal["ACQUIRED", "BUSY", "DENIED"]


@dataclass(frozen=True)
class WriterPolicy:
    registered: tuple[str, ...] = ()
    lock_timeout_ms: int = 2000


class WriterLease:
    def __init__(
        self,
        root: Path,
        principal: str,
        status: LeaseStatus,
        reason: str,
        fd: int | None = None,
    ) -> None:
        self.root = root
        self.principal = principal
        self.status = status
        self.reason = reason
        self._fd = fd

    @property
    def held(self) -> bool:
        return self.status == "ACQUIRED" and self._fd is not None

    def release(self) -> None:
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def acquire_writer(root: Path, principal: str, policy: WriterPolicy) -> WriterLease:
    root_path = Path(root)
    if not isinstance(principal, str) or not principal.strip():
        return WriterLease(root_path, "", "DENIED", "principal is required")
    if principal not in policy.registered:
        return WriterLease(
            root_path,
            principal,
            "DENIED",
            "principal is not a registered publisher",
        )
    if not root_path.is_dir():
        raise ValueError(f"memory root must be an existing directory: {root_path}")
    binding_path = root_path / "binding.json"
    if binding_path.exists() or binding_path.is_symlink():
        try:
            if binding_path.is_symlink() or not binding_path.is_file():
                raise ValueError("library binding is not a regular file")
            binding = json.loads(binding_path.read_bytes())
        except (OSError, ValueError) as exc:
            return WriterLease(
                root_path,
                principal,
                "DENIED",
                f"cannot verify library binding: {exc}",
            )
        owner = binding.get("publisher") if isinstance(binding, dict) else None
        if not isinstance(owner, str) or not owner.strip():
            return WriterLease(
                root_path,
                principal,
                "DENIED",
                "library binding lacks a publisher",
            )
        if owner != principal:
            return WriterLease(
                root_path,
                principal,
                "DENIED",
                "principal does not own this library binding",
            )
    lock_path = root_path / "publish.lock"
    try:
        existing_stat = os.lstat(lock_path)
    except FileNotFoundError:
        existing_stat = None
    except OSError as exc:
        return WriterLease(
            root_path, principal, "DENIED", f"cannot inspect publish.lock: {exc}"
        )
    if existing_stat is not None:
        if stat.S_ISLNK(existing_stat.st_mode):
            return WriterLease(
                root_path, principal, "DENIED", "publish.lock must not be a symlink"
            )
        if not stat.S_ISREG(existing_stat.st_mode):
            return WriterLease(
                root_path,
                principal,
                "DENIED",
                "publish.lock must be a regular file",
            )
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(lock_path, flags | os.O_CREAT | os.O_EXCL, 0o600)
        os.fchmod(fd, 0o600)
    except FileExistsError:
        try:
            fd = os.open(lock_path, flags)
        except OSError as exc:
            return WriterLease(
                root_path, principal, "DENIED", f"cannot open publish.lock: {exc}"
            )
    except OSError as exc:
        return WriterLease(
            root_path, principal, "DENIED", f"cannot create publish.lock: {exc}"
        )
    try:
        opened_stat = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        return WriterLease(
            root_path, principal, "DENIED", f"cannot stat publish.lock: {exc}"
        )
    if not stat.S_ISREG(opened_stat.st_mode):
        os.close(fd)
        return WriterLease(
            root_path, principal, "DENIED", "publish.lock must be a regular file"
        )
    deadline = time.monotonic() + max(policy.lock_timeout_ms, 0) / 1000.0
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return WriterLease(root_path, principal, "ACQUIRED", "", fd)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                os.close(fd)
                return WriterLease(
                    root_path, principal, "DENIED", f"lock failed: {exc}"
                )
            now = time.monotonic()
            if now >= deadline:
                os.close(fd)
                return WriterLease(
                    root_path,
                    principal,
                    "BUSY",
                    "publish lock is held by another writer",
                )
            time.sleep(min(0.01, max(deadline - now, 0.0)))
