"""D12: bind the actual starting point and the registered fallback policy."""

from dataclasses import dataclass
from typing import Callable, Literal

from rsi_eda.block.roundtrip import Calibration
from rsi_eda.runtime.budget import BudgetExhausted, Charge, Ledger, reserve

FallbackMode = Literal["script_reexport", "original_bytes"]


@dataclass(frozen=True)
class FallbackPolicy:
    mode: FallbackMode = "script_reexport"
    pair_id: str | None = None
    arm: str | None = None


@dataclass(frozen=True)
class StartRequest:
    case: str
    run_id: str
    task_id: str
    revision: int
    attempt_id: int
    policy: FallbackPolicy
    calibration_id: str | None = None
    pair_policies: tuple[FallbackPolicy, ...] = ()


@dataclass(frozen=True)
class InitialEvidence:
    status: Literal["VERIFIED", "UNVERIFIED", "INVALID"]
    verification_id: str
    report_sha256: str
    positions: tuple[tuple[str, str, int], ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class LaunchBudget:
    ledger: Ledger
    charge: Charge
    check: Callable[[str], InitialEvidence] | None = None


@dataclass(frozen=True)
class VerifiedBaseline:
    status: Literal["VERIFIED_BASELINE", "CONFLICT", "REFUSED", "UNVERIFIED"]
    reason: str
    location: str | None
    verified_baseline: str | None
    verification_id: str | None
    parent_digest: str | None
    gds_sha256: str | None
    mode: FallbackMode | None
    calibration_id: str | None
    initial: InitialEvidence | None
    charged: int
    positions: tuple[tuple[str, str, int], ...] = ()


def begin_block(
    calibration: Calibration, run: StartRequest, budget: LaunchBudget
) -> VerifiedBaseline:
    ledger = budget.ledger

    def result(
        status: Literal["VERIFIED_BASELINE", "CONFLICT", "REFUSED", "UNVERIFIED"],
        reason: str,
        *,
        mode: FallbackMode | None = None,
        calibration_id: str | None = None,
        initial: InitialEvidence | None = None,
        location: str | None = None,
        verification_id: str | None = None,
        digest: str | None = None,
    ) -> VerifiedBaseline:
        return VerifiedBaseline(
            status,
            reason,
            location,
            location,
            verification_id,
            digest,
            digest,
            mode,
            calibration_id,
            initial,
            ledger.balance("drc").charged,
            () if initial is None else initial.positions,
        )

    modes = {policy.mode for policy in run.pair_policies}
    if len(modes) > 1:
        return result(
            "CONFLICT",
            "fallback_policy_conflict: " + ",".join(sorted(modes)),
        )
    if modes and run.policy.mode not in modes:
        return result(
            "CONFLICT",
            "fallback_policy_conflict: "
            + ",".join(sorted(modes | {run.policy.mode})),
        )
    if (
        calibration.status != "QUALIFIED"
        or not calibration.calibration_id
        or not calibration.original_gds_sha256
        or not calibration.rendered_gds_sha256
    ):
        return result("REFUSED", "calibration not qualified")
    if calibration.case != run.case:
        return result("REFUSED", "calibration case mismatch")
    if (
        run.calibration_id is not None
        and run.calibration_id != calibration.calibration_id
    ):
        return result("REFUSED", "calibration identity mismatch")
    if run.policy.mode not in ("script_reexport", "original_bytes"):
        return result("REFUSED", "unknown fallback policy")
    digest = (
        calibration.rendered_gds_sha256
        if run.policy.mode == "script_reexport"
        else calibration.original_gds_sha256
    )
    mode = run.policy.mode
    calibration_id = calibration.calibration_id
    if budget.charge.resource != "drc":
        return result("REFUSED", "initial check requires a DRC charge")
    if budget.check is None:
        return result(
            "UNVERIFIED",
            "missing initial check",
            mode=mode,
            calibration_id=calibration_id,
            digest=digest,
        )
    try:
        permit = reserve(ledger, budget.charge)
    except BudgetExhausted as exc:
        return result(
            "UNVERIFIED",
            f"budget exhausted: {exc}",
            mode=mode,
            calibration_id=calibration_id,
            digest=digest,
        )
    check = budget.check
    try:
        evidence = permit.start(lambda timeout: check(digest))
    except Exception as exc:
        return result(
            "UNVERIFIED",
            f"initial check failed: {exc}",
            mode=mode,
            calibration_id=calibration_id,
            digest=digest,
        )
    if evidence.status != "VERIFIED":
        permit.fail(evidence.reason or evidence.status.lower())
        return result(
            "UNVERIFIED" if evidence.status == "UNVERIFIED" else "REFUSED",
            f"initial check failed: {evidence.reason or evidence.status}",
            mode=mode,
            calibration_id=calibration_id,
            initial=evidence,
            digest=digest,
        )
    permit.complete()
    location = f"verified_baseline:{evidence.verification_id}"
    return result(
        "VERIFIED_BASELINE",
        "",
        mode=mode,
        calibration_id=calibration_id,
        initial=evidence,
        location=location,
        verification_id=evidence.verification_id,
        digest=digest,
    )
