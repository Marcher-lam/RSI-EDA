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
    """Copied, re-verified delivery bytes plus the retained settlement records."""

    status: Status
    outcome: Outcome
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
        outcome="INVALID",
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


def _discard(*paths: Path) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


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
    if state.accepted:
        latest = state.accepted[-1]
        if (latest.report_path is None) != (latest.report_sha256 is None):
            return _invalid(
                state,
                "incomplete accepted report binding",
                accepted=latest,
                event_id=latest.event_id,
            )
        problem = _copy_verified(
            Path(latest.candidate_path),
            final_dir / "layout.gds",
            latest.candidate_digest,
        )
        if problem:
            return _invalid(
                state,
                f"accepted artifact invalid: {problem}",
                accepted=latest,
                event_id=latest.event_id,
            )
        report_copy: str | None = None
        report_sha: str | None = None
        if latest.report_path is not None and latest.report_sha256 is not None:
            report_problem = _copy_verified(
                Path(latest.report_path),
                final_dir / "report.lyrdb",
                latest.report_sha256,
            )
            if report_problem:
                _discard(final_dir / "layout.gds", final_dir / "report.lyrdb")
                return _invalid(
                    state,
                    f"accepted report invalid: {report_problem}",
                    accepted=latest,
                    event_id=latest.event_id,
                )
            report_copy = str(final_dir / "report.lyrdb")
            report_sha = latest.report_sha256
        return Delivery(
            status="DELIVERED",
            outcome="REPAIRED",
            reason=latest.verdict_reason,
            recorded_success=True,
            parent_digest=state.parent_digest,
            accepted_event_id=latest.event_id,
            accepted=latest,
            gds_path=str(final_dir / "layout.gds"),
            gds_sha256=latest.candidate_digest,
            report_path=report_copy,
            report_sha256=report_sha,
            failures=state.failures,
        )
    original = state.original
    if (original.report_path is None) != (original.report_sha256 is None):
        return _invalid(state, "incomplete original report binding")
    problem = _copy_verified(
        Path(original.gds_path), final_dir / "layout.gds", original.gds_sha256
    )
    if problem:
        return _invalid(state, f"original artifact invalid: {problem}")
    report_copy = None
    report_sha = None
    if original.report_path is not None and original.report_sha256 is not None:
        report_problem = _copy_verified(
            Path(original.report_path),
            final_dir / "report.lyrdb",
            original.report_sha256,
        )
        if report_problem:
            _discard(final_dir / "layout.gds", final_dir / "report.lyrdb")
            return _invalid(state, f"original report invalid: {report_problem}")
        report_copy = str(final_dir / "report.lyrdb")
        report_sha = original.report_sha256
    if original.needs_repair:
        return Delivery(
            status="ORIGINAL",
            outcome="NOT_ACCEPTED",
            reason="no accepted candidate",
            recorded_success=False,
            parent_digest=state.parent_digest,
            accepted_event_id=None,
            accepted=None,
            gds_path=str(final_dir / "layout.gds"),
            gds_sha256=original.gds_sha256,
            report_path=report_copy,
            report_sha256=report_sha,
            failures=state.failures,
        )
    return Delivery(
        status="NO_REPAIR_NEEDED",
        outcome="NO_REPAIR_NEEDED",
        reason="original image needs no repair",
        recorded_success=False,
        parent_digest=state.parent_digest,
        accepted_event_id=None,
        accepted=None,
        gds_path=str(final_dir / "layout.gds"),
        gds_sha256=original.gds_sha256,
        report_path=report_copy,
        report_sha256=report_sha,
        failures=state.failures,
    )
