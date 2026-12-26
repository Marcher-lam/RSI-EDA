"""Finalize the last accepted verified bytes, or the verified original image."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from rsi_eda.runtime.commit import Accepted, Failure, LayoutState, file_digest

Status = Literal["DELIVERED", "ORIGINAL", "NO_REPAIR_NEEDED", "INVALID"]
Outcome = Literal["REPAIRED", "NOT_ACCEPTED", "NO_REPAIR_NEEDED", "INVALID"]


@dataclass(frozen=True)
class Delivery:
    """An artifact with a separate task result.

    The legacy outcome identifies the delivered artifact. Task scoring must
    use task_outcome, since an accepted layout may only be a partial repair.
    """

    status: Status
    task_outcome: Outcome | Literal["PARTIAL"]
    reason: str
    recorded_success: bool
    parent_digest: str
    accepted_event_id: str | None
    accepted: Accepted | None
    gds_path: str | None
    gds_sha256: str | None
    report_path: str | None
    report_sha256: str | None
    failures: tuple[Failure, ...]

    @property
    def outcome(self) -> Outcome:
        """Legacy file classification for the pre-migration M99 caller."""
        return "REPAIRED" if self.task_outcome == "PARTIAL" else self.task_outcome


def _copy_verified(source: Path, target: Path, expected: str) -> str:
    """Copy exact verified bytes; return an empty string on success."""
    digest = file_digest(source)
    if digest is None:
        return "missing artifact"
    if digest != expected:
        return "artifact changed"
    try:
        raw = source.read_bytes()
        if sha256(raw).hexdigest() != expected:
            return "artifact changed"
        with target.open("xb") as stream:
            stream.write(raw)
        if sha256(target.read_bytes()).hexdigest() != expected:
            target.unlink(missing_ok=True)
            return "copied artifact mismatch"
    except OSError:
        target.unlink(missing_ok=True)
        return "artifact copy failed"
    return ""


def _invalid(
    state: LayoutState,
    reason: str,
    *,
    accepted: Accepted | None = None,
    event_id: str | None = None,
) -> Delivery:
    return Delivery(
        status="INVALID",
        task_outcome="INVALID",
        reason=reason,
        recorded_success=False,
        parent_digest=state.parent_digest,
        accepted_event_id=event_id,
        accepted=accepted,
        gds_path=None,
        gds_sha256=None,
        report_path=None,
        report_sha256=None,
        failures=state.failures,
    )


def finalize(state: LayoutState, out: Path) -> Delivery:
    """Copy the most recent accepted bytes, or the verified original image."""
    if not isinstance(state, LayoutState) or not isinstance(out, Path):
        raise ValueError("expected LayoutState and Path")
    if state.mode != "repair":
        raise ValueError("finalize requires a repair state")
    out = out.absolute()
    out.mkdir(mode=0o700, parents=True)
    final_dir = out / "final"
    final_dir.mkdir(mode=0o700)
    latest = state.accepted[-1] if state.accepted else None
    original = state.original
    event_id = latest.event_id if latest else None
    label = "accepted" if latest else "original"
    source = latest.candidate_path if latest else original.gds_path
    digest = latest.candidate_digest if latest else original.gds_sha256
    record = latest or original
    if not record.report_path or not record.report_sha256:
        return _invalid(
            state, f"incomplete {label} report binding", accepted=latest, event_id=event_id,
        )

    gds = final_dir / "layout.gds"
    report = final_dir / "report.lyrdb"
    for artifact, path, target, expected in (
        ("artifact", source, gds, digest),
        ("report", record.report_path, report, record.report_sha256),
    ):
        problem = _copy_verified(Path(path), target, expected)
        if problem:
            if target == report:
                gds.unlink(missing_ok=True)
            return _invalid(
                state, f"{label} {artifact} invalid: {problem}", accepted=latest, event_id=event_id,
            )

    status: Status
    task_outcome: Outcome | Literal["PARTIAL"]
    if latest:
        status = "DELIVERED"
        task_outcome = "REPAIRED" if latest.task_complete else "PARTIAL"
        reason = latest.verdict_reason
    elif original.needs_repair:
        status, task_outcome, reason = "ORIGINAL", "NOT_ACCEPTED", "no accepted candidate"
    else:
        status, task_outcome = "NO_REPAIR_NEEDED", "NO_REPAIR_NEEDED"
        reason = "original image needs no repair"
    return Delivery(
        status=status,
        task_outcome=task_outcome,
        reason=reason,
        recorded_success=task_outcome == "REPAIRED",
        parent_digest=state.parent_digest,
        accepted_event_id=event_id,
        accepted=latest,
        gds_path=str(gds),
        gds_sha256=digest,
        report_path=str(report),
        report_sha256=record.report_sha256,
        failures=state.failures,
    )
