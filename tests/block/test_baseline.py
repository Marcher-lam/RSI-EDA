"""D12: bind the actual starting point and the registered fallback policy."""

from types import MappingProxyType
from typing import Literal

from rsi_eda.block.baseline import (
    FallbackPolicy,
    InitialEvidence,
    LaunchBudget,
    StartRequest,
    VerifiedBaseline,
    begin_block,
)
from rsi_eda.block.roundtrip import Calibration
from rsi_eda.runtime.budget import Charge, Ledger

_CASE = "Block2"
_ORIGINAL = "o" * 64
_RENDERED = "r" * 64


def _calibration(status: str = "QUALIFIED") -> Calibration:
    return Calibration(
        status,  # type: ignore[arg-type]
        "" if status == "QUALIFIED" else "not calibrated",
        "cal-1" if status == "QUALIFIED" else None,
        _CASE,
        _ORIGINAL,
        _RENDERED,
        "s1" * 32,
        "s2" * 32,
        MappingProxyType({"deck": "d" * 64}),
        MappingProxyType({"M1.S.1": 1}),
        (("M1.S.1", "T", 1),),
        (),
        "/tmp/calibration.json" if status == "QUALIFIED" else None,
    )


def _charge(event_id: str, attempt: int, digest: str = _RENDERED) -> Charge:
    return Charge(
        resource="drc",
        run_id="run1",
        task_id="task1",
        revision=1,
        attempt_id=attempt,
        event_id=event_id,
        purpose="initial-drc",
        input_digest=digest,
    )


def _request(
    mode: Literal["script_reexport", "original_bytes"] = "script_reexport",
    *,
    pair: tuple[FallbackPolicy, ...] = (),
    calibration_id: str | None = "cal-1",
) -> StartRequest:
    return StartRequest(
        case=_CASE,
        run_id="run1",
        task_id="task1",
        revision=1,
        attempt_id=1,
        policy=FallbackPolicy(mode=mode, pair_id="p1" if pair else None),
        calibration_id=calibration_id,
        pair_policies=pair,
    )


def test_dac_initial_charged() -> None:
    ledger = Ledger("run", {"drc": 2})
    seen: list[str] = []

    def check(digest: str) -> InitialEvidence:
        seen.append(digest)
        return InitialEvidence(
            "VERIFIED",
            f"v-init-{len(seen):03d}",
            "a" * 64,
            (("M1.S.1", "T", 1),),
        )

    first = begin_block(
        _calibration(),
        _request(),
        LaunchBudget(ledger, _charge("e-1", 1), check),
    )
    assert isinstance(first, VerifiedBaseline)
    assert first.status == "VERIFIED_BASELINE"
    assert first.reason == ""
    assert first.verification_id == "v-init-001"
    assert first.verified_baseline == "verified_baseline:v-init-001"
    assert first.parent_digest == _RENDERED
    assert first.gds_sha256 == _RENDERED
    assert first.mode == "script_reexport"
    assert first.calibration_id == "cal-1"
    assert first.positions == (("M1.S.1", "T", 1),)
    assert seen == [_RENDERED]
    assert ledger.balance("drc").charged == 1
    assert ledger.balance("drc").completed == 1

    second = begin_block(
        _calibration(),
        _request(),
        LaunchBudget(ledger, _charge("e-2", 2), check),
    )
    assert second.status == "VERIFIED_BASELINE"
    assert ledger.balance("drc").charged == 2
    assert seen == [_RENDERED, _RENDERED]

    ledger_original = Ledger("run-original", {"drc": 1})
    original_seen: list[str] = []

    def check_original(digest: str) -> InitialEvidence:
        original_seen.append(digest)
        return InitialEvidence("VERIFIED", "v-orig-001", "b" * 64, ())

    original = begin_block(
        _calibration(),
        _request("original_bytes"),
        LaunchBudget(
            ledger_original,
            _charge("e-3", 1, _ORIGINAL),
            check_original,
        ),
    )
    assert original.status == "VERIFIED_BASELINE"
    assert original.parent_digest == _ORIGINAL
    assert original.gds_sha256 == _ORIGINAL
    assert original.mode == "original_bytes"
    assert original_seen == [_ORIGINAL]
    assert ledger_original.balance("drc").charged == 1


def test_dac_fallback_split() -> None:
    ledger = Ledger("run-split", {"drc": 1})
    calls: list[str] = []

    def check(digest: str) -> InitialEvidence:
        calls.append(digest)
        return InitialEvidence("VERIFIED", "v-should-not-run", "c" * 64, ())

    split = begin_block(
        _calibration(),
        _request(
            "original_bytes",
            pair=(
                FallbackPolicy("original_bytes", pair_id="p1", arm="continue_wide"),
                FallbackPolicy("script_reexport", pair_id="p1", arm="paired_drs"),
            ),
        ),
        LaunchBudget(ledger, _charge("e-split", 1), check),
    )
    assert split.status == "CONFLICT"
    assert "fallback_policy_conflict" in split.reason
    assert split.verified_baseline is None
    assert split.parent_digest is None
    assert split.initial is None
    assert calls == []
    assert ledger.balance("drc").charged == 0

    mismatched_ledger = Ledger("run-mismatch", {"drc": 1})
    mismatched_calls: list[str] = []

    def mismatched_check(digest: str) -> InitialEvidence:
        mismatched_calls.append(digest)
        return InitialEvidence("VERIFIED", "v-mismatch", "e" * 64, ())

    mismatched = begin_block(
        _calibration(),
        _request(
            "original_bytes",
            pair=(
                FallbackPolicy("script_reexport", pair_id="p3", arm="continue_wide"),
                FallbackPolicy("script_reexport", pair_id="p3", arm="paired_drs"),
            ),
        ),
        LaunchBudget(mismatched_ledger, _charge("e-mm", 1), mismatched_check),
    )
    assert mismatched.status == "CONFLICT"
    assert "fallback_policy_conflict" in mismatched.reason
    assert mismatched.verified_baseline is None and mismatched.initial is None
    assert mismatched_calls == []
    assert mismatched_ledger.balance("drc").charged == 0

    consistent_ledger = Ledger("run-ok", {"drc": 1})
    consistent = begin_block(
        _calibration(),
        _request(
            "script_reexport",
            pair=(
                FallbackPolicy("script_reexport", pair_id="p2", arm="continue_wide"),
                FallbackPolicy("script_reexport", pair_id="p2", arm="paired_drs"),
            ),
        ),
        LaunchBudget(
            consistent_ledger,
            _charge("e-ok", 1),
            lambda digest: InitialEvidence("VERIFIED", "v-ok-001", "d" * 64, ()),
        ),
    )
    assert consistent.status == "VERIFIED_BASELINE"
    assert consistent_ledger.balance("drc").charged == 1
