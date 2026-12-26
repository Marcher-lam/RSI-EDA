"""D99: E0 interface calibration across real B and H on an approved dev block."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, Mapping, Protocol

from rsi_eda.block.baseline_replay import FixedAction


@dataclass(frozen=True)
class BlockPreflight:
    case: str
    status: Literal["supported", "missing", "unsupported"]
    reason: str
    missing: tuple[str, ...] = ()
    unsupported: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArmRecord:
    positions: tuple[tuple[str, str, int], ...]
    counts: Mapping[str, int]
    geometry_sha256: str | None
    hard_status: str
    verdict: str
    score: Mapping[str, object]
    duration_seconds: float
    evidence_sha256: str | None = None
    handoff_ref: str | None = None
    gaps: tuple[str, ...] = ()


class E0Backend(Protocol):
    def preflight(self, case: str) -> BlockPreflight: ...
    def run(
        self,
        system: str,
        case: str,
        action: str,
        actions: tuple[FixedAction, ...],
        out: Path,
    ) -> ArmRecord: ...
    def rescore(self, handoff_ref: str, out: Path) -> Mapping[str, object]: ...


@dataclass(frozen=True)
class E0Profile:
    backend: E0Backend
    workdir: Path


@dataclass(frozen=True)
class E0Actions:
    no_change: tuple[FixedAction, ...] = ()
    legal: tuple[FixedAction, ...] = ()
    illegal: tuple[FixedAction, ...] = ()
    remote_damage: tuple[FixedAction, ...] = ()


@dataclass(frozen=True)
class ArmEvidence:
    system: str
    action: str
    out_dir: str
    record: ArmRecord


@dataclass(frozen=True)
class Difference:
    field: str
    left: object
    right: object
    detail: str


@dataclass(frozen=True)
class RescoreRecord:
    system: str
    action: str
    handoff_ref: str
    score_equal: bool
    original: Mapping[str, object]
    rescored: Mapping[str, object]


@dataclass(frozen=True)
class CalibrationReport:
    development_case: str
    preflight: tuple[BlockPreflight, ...]
    arms: tuple[ArmEvidence, ...]
    qualified: bool
    reason: str
    first_difference: Difference | None
    rescores: tuple[RescoreRecord, ...]
    report_path: str | None
    report_sha256: str | None


def _position_list(
    positions: tuple[tuple[str, str, int], ...],
) -> list[list[object]]:
    merged: dict[tuple[str, str], int] = {}
    for rule, key, multiplicity in positions:
        merged[(rule, key)] = merged.get((rule, key), 0) + multiplicity
    return [
        [rule, key, multiplicity]
        for (rule, key), multiplicity in sorted(merged.items())
    ]


def _seal_report(
    workdir: Path,
    development_case: str,
    preflights: tuple[BlockPreflight, ...],
    arms: tuple[ArmEvidence, ...],
    rescores: tuple[RescoreRecord, ...],
    qualified: bool,
    reason: str,
    first: Difference | None,
) -> CalibrationReport:
    payload: dict[str, object] = {
        "format_version": 1,
        "development_case": development_case,
        "counts_for_end_to_end": False,
        "qualified": qualified,
        "reason": reason,
        "first_difference": (
            None
            if first is None
            else {
                "field": first.field,
                "left": first.left,
                "right": first.right,
                "detail": first.detail,
            }
        ),
        "preflight": [
            {
                "case": item.case,
                "status": item.status,
                "reason": item.reason,
                "missing": list(item.missing),
                "unsupported": list(item.unsupported),
            }
            for item in preflights
        ],
        "arms": [
            {
                "system": arm.system,
                "action": arm.action,
                "out_dir": arm.out_dir,
                "positions": _position_list(arm.record.positions),
                "counts": dict(arm.record.counts),
                "geometry_sha256": arm.record.geometry_sha256,
                "hard_status": arm.record.hard_status,
                "verdict": arm.record.verdict,
                "score": dict(arm.record.score),
                "duration_seconds": arm.record.duration_seconds,
                "evidence_sha256": arm.record.evidence_sha256,
                "handoff_ref": arm.record.handoff_ref,
                "gaps": list(arm.record.gaps),
            }
            for arm in arms
        ],
        "rescores": [
            {
                "system": item.system,
                "action": item.action,
                "handoff_ref": item.handoff_ref,
                "score_equal": item.score_equal,
                "original": dict(item.original),
                "rescored": dict(item.rescored),
            }
            for item in rescores
        ],
    }
    path = workdir / f"{development_case}-e0.json"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
    digest = sha256(path.read_bytes()).hexdigest()
    return CalibrationReport(
        development_case,
        preflights,
        arms,
        qualified,
        reason,
        first,
        rescores,
        str(path),
        digest,
    )


def run_e0(
    development_case: str,
    planned_cases: tuple[str, ...],
    profile: E0Profile,
    actions: E0Actions,
) -> CalibrationReport:
    workdir = Path(profile.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    cases = list(dict.fromkeys([*planned_cases, development_case]))
    preflights = tuple(profile.backend.preflight(case) for case in cases)
    dev = next((item for item in preflights if item.case == development_case), None)
    if dev is None or dev.status != "supported":
        reason = "development case not supported: " + (
            "missing" if dev is None else dev.reason or dev.status
        )
        preflight_first = Difference(
            "preflight",
            None,
            None if dev is None else dev.status,
            reason,
        )
        return _seal_report(
            workdir,
            development_case,
            preflights,
            (),
            (),
            False,
            reason,
            preflight_first,
        )

    action_sets = {
        "no_change": actions.no_change,
        "legal": actions.legal,
        "illegal": actions.illegal,
        "remote_damage": actions.remote_damage,
    }
    arm_list: list[ArmEvidence] = []
    for system in ("B", "H"):
        for action_name in ("no_change", "legal", "illegal", "remote_damage"):
            out = workdir / f"{system}-{action_name}"
            out.mkdir(parents=True, exist_ok=False)
            record = profile.backend.run(
                system, development_case, action_name, action_sets[action_name], out
            )
            arm_list.append(ArmEvidence(system, action_name, str(out), record))
    arms = tuple(arm_list)
    by_key = {(arm.system, arm.action): arm for arm in arms}
    differences: list[Difference] = []
    rescore_list: list[RescoreRecord] = []

    for action_name in ("no_change", "legal"):
        b = by_key.get(("B", action_name))
        h = by_key.get(("H", action_name))
        if b is None or h is None:
            differences.append(
                Difference(
                    "evidence",
                    None if b is None else "present",
                    None if h is None else "present",
                    f"{action_name}: missing arm",
                )
            )
            continue
        missing = []
        if b.record.gaps or b.record.evidence_sha256 is None:
            missing.append("B")
        if h.record.gaps or h.record.evidence_sha256 is None:
            missing.append("H")
        if missing:
            differences.append(
                Difference(
                    "evidence",
                    list(b.record.gaps),
                    list(h.record.gaps),
                    f"{action_name}: missing evidence for {'/'.join(missing)}",
                )
            )
            continue
        checks: tuple[tuple[str, object, object], ...] = (
            ("geometry", b.record.geometry_sha256, h.record.geometry_sha256),
            ("counts", dict(b.record.counts), dict(h.record.counts)),
            (
                "positions",
                _position_list(b.record.positions),
                _position_list(h.record.positions),
            ),
            ("hard", b.record.hard_status, h.record.hard_status),
            ("verdict", b.record.verdict, h.record.verdict),
        )
        for field, left, right in checks:
            if left != right:
                differences.append(
                    Difference(
                        field,
                        left,
                        right,
                        f"{action_name}: {field} differs between B and H",
                    )
                )
        for arm in (b, h):
            if arm.record.handoff_ref is None:
                differences.append(
                    Difference(
                        "rescore",
                        arm.system,
                        None,
                        f"{action_name}: missing handoff for {arm.system}",
                    )
                )
                continue
            rescore_out = workdir / f"rescore-{arm.system}-{action_name}"
            rescore_out.mkdir(parents=True, exist_ok=False)
            rescored = dict(
                profile.backend.rescore(arm.record.handoff_ref, rescore_out)
            )
            original = dict(arm.record.score)
            equal = rescored == original
            rescore_list.append(
                RescoreRecord(
                    arm.system,
                    action_name,
                    arm.record.handoff_ref,
                    equal,
                    original,
                    rescored,
                )
            )
            if not equal:
                differences.append(
                    Difference(
                        "rescore",
                        original,
                        rescored,
                        f"{action_name}: rescore mismatch for {arm.system}",
                    )
                )
    for action_name in ("illegal", "remote_damage"):
        for system in ("B", "H"):
            intercept_arm = by_key.get((system, action_name))
            if intercept_arm is None or intercept_arm.record.verdict != "REJECTED":
                differences.append(
                    Difference(
                        "intercept",
                        system,
                        None if intercept_arm is None else intercept_arm.record.verdict,
                        f"{action_name}: not intercepted for {system}",
                    )
                )
            elif (
                intercept_arm.record.gaps
                or intercept_arm.record.evidence_sha256 is None
            ):
                differences.append(
                    Difference(
                        "evidence",
                        list(intercept_arm.record.gaps),
                        None,
                        f"{action_name}: missing evidence for {system}",
                    )
                )
    qualified = not differences
    first_diff: Difference | None = differences[0] if differences else None
    reason = (
        ""
        if first_diff is None
        else f"first difference: {first_diff.field}: {first_diff.detail}"
    )
    return _seal_report(
        workdir,
        development_case,
        preflights,
        arms,
        tuple(rescore_list),
        qualified,
        reason,
        first_diff,
    )
