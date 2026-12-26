"""D16: drive the read-only B baseline with empty experience and fixed actions."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, Mapping, Protocol

from rsi_eda.block.assets import AssetSet

EMPTY_MEMORY: dict[str, object] = {"version": "v0", "entries": []}


@dataclass(frozen=True)
class FixedAction:
    name: str
    op: str
    target: str
    axis: Literal["x", "y"] = "x"
    delta: int = 0


@dataclass(frozen=True)
class BackendRun:
    status: Literal["COMPLETE", "INCOMPLETE"]
    candidate_script: str | None
    candidate_gds: str | None
    verdict_record: Mapping[str, object] | None
    checks: Mapping[str, object] | None
    costs: Mapping[str, object]
    model_calls: int
    raw_conclusion: Mapping[str, object] | None = None
    gaps: tuple[str, ...] = ()


class BaselineBackend(Protocol):
    def source_digests(self) -> Mapping[str, str]: ...
    def history_digests(self) -> Mapping[str, str]: ...
    def run(
        self,
        case: str,
        actions: tuple[FixedAction, ...],
        memory_path: Path,
        out: Path,
    ) -> BackendRun: ...


@dataclass(frozen=True)
class BaselineProfile:
    case: str
    backend: BaselineBackend
    expected_source: Mapping[str, str]
    expected_history: Mapping[str, str]


@dataclass(frozen=True)
class CalibrationTrace:
    status: Literal["COMPARABLE", "INCOMPLETE", "INVALID"]
    reason: str
    case: str
    actions: tuple[FixedAction, ...]
    model_calls: int
    source_unchanged: bool
    history_unchanged: bool
    candidate_script_path: str | None
    candidate_script_sha256: str | None
    candidate_gds_path: str | None
    candidate_gds_sha256: str | None
    checks: Mapping[str, object] | None
    costs: Mapping[str, object]
    conclusion: Mapping[str, object] | None
    gaps: tuple[str, ...]
    memory_path: str
    memory_sha256: str
    trace_path: str
    trace_sha256: str

    @property
    def comparable(self) -> bool:
        return self.status == "COMPARABLE"


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _action_rows(actions: tuple[FixedAction, ...]) -> list[dict[str, object]]:
    return [
        {
            "name": action.name,
            "op": action.op,
            "target": action.target,
            "axis": action.axis,
            "delta": action.delta,
        }
        for action in actions
    ]


def replay_b(
    assets: AssetSet,
    actions: tuple[FixedAction, ...],
    profile: BaselineProfile,
    out: Path,
) -> CalibrationTrace:
    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=False)
    memory_path = out_path / "memory.json"
    memory_bytes = (json.dumps(EMPTY_MEMORY, sort_keys=True) + "\n").encode()
    memory_path.write_bytes(memory_bytes)
    memory_sha = sha256(memory_bytes).hexdigest()

    source_before = dict(profile.backend.source_digests())
    history_before = dict(profile.backend.history_digests())
    asset_problem: str | None = None
    if assets.case != profile.case:
        asset_problem = f"assets case mismatch: {assets.case} != {profile.case}"
    elif not assets.runnable:
        asset_problem = "missing assets: " + ", ".join(assets.missing)
    if asset_problem is not None:
        asset_gaps = ("assets",)
        early_payload: dict[str, object] = {
            "format_version": 1,
            "case": profile.case,
            "status": "INVALID",
            "reason": asset_problem,
            "actions": _action_rows(actions),
            "model_calls": 0,
            "source_digests": source_before,
            "history_digests": history_before,
            "source_unchanged": True,
            "history_unchanged": True,
            "memory_path": str(memory_path),
            "memory_sha256": memory_sha,
            "candidate_script": None,
            "candidate_gds": None,
            "checks": None,
            "costs": {},
            "conclusion": None,
            "raw_conclusion": None,
            "gaps": list(asset_gaps),
        }
        early_path = out_path / "trace.json"
        early_bytes = (
            json.dumps(early_payload, sort_keys=True, indent=2) + "\n"
        ).encode()
        early_path.write_bytes(early_bytes)
        return CalibrationTrace(
            "INVALID",
            asset_problem,
            profile.case,
            tuple(actions),
            0,
            True,
            True,
            None,
            None,
            None,
            None,
            None,
            {},
            None,
            asset_gaps,
            str(memory_path),
            memory_sha,
            str(early_path),
            sha256(early_bytes).hexdigest(),
        )
    run = profile.backend.run(profile.case, actions, memory_path, out_path)
    source_after = dict(profile.backend.source_digests())
    history_after = dict(profile.backend.history_digests())
    source_unchanged = source_before == source_after
    history_unchanged = history_before == history_after
    source_match = source_before == dict(profile.expected_source)
    history_match = history_before == dict(profile.expected_history)

    gap_list: list[str] = list(run.gaps)
    script_path: Path | None = None
    gds_path: Path | None = None
    if run.candidate_script and Path(run.candidate_script).is_file():
        script_path = Path(run.candidate_script)
    else:
        gap_list.append("candidate_script")
    if run.candidate_gds and Path(run.candidate_gds).is_file():
        gds_path = Path(run.candidate_gds)
    else:
        gap_list.append("candidate_gds")
    if not run.verdict_record:
        gap_list.append("verdict")
    if run.checks is None:
        gap_list.append("checks")
    if run.status != "COMPLETE" and not gap_list:
        gap_list.append("backend_incomplete")
    script_sha = _digest(script_path) if script_path is not None else None
    gds_sha = _digest(gds_path) if gds_path is not None else None
    gaps = tuple(dict.fromkeys(gap_list))

    status: Literal["COMPARABLE", "INCOMPLETE", "INVALID"] = "COMPARABLE"
    reason = ""
    if (
        run.model_calls != 0
        or not source_unchanged
        or not history_unchanged
        or not source_match
        or not history_match
    ):
        status = "INVALID"
        reason = "B source/history changed or model calls were not zero"
    elif gaps:
        status = "INCOMPLETE"
        reason = "missing evidence: " + ", ".join(gaps)

    payload: dict[str, object] = {
        "format_version": 1,
        "case": profile.case,
        "status": status,
        "reason": reason,
        "actions": _action_rows(actions),
        "model_calls": run.model_calls,
        "source_digests": source_before,
        "history_digests": history_before,
        "source_unchanged": source_unchanged,
        "history_unchanged": history_unchanged,
        "memory_path": str(memory_path),
        "memory_sha256": memory_sha,
        "candidate_script": (
            {"path": str(script_path), "sha256": script_sha}
            if script_path is not None
            else None
        ),
        "candidate_gds": (
            {"path": str(gds_path), "sha256": gds_sha}
            if gds_path is not None
            else None
        ),
        "checks": dict(run.checks) if run.checks is not None else None,
        "costs": dict(run.costs),
        "conclusion": (
            dict(run.verdict_record) if run.verdict_record is not None else None
        ),
        "raw_conclusion": (
            dict(run.raw_conclusion) if run.raw_conclusion is not None else None
        ),
        "gaps": list(gaps),
    }
    trace_path = out_path / "trace.json"
    trace_bytes = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode()
    trace_path.write_bytes(trace_bytes)
    trace_sha = sha256(trace_bytes).hexdigest()
    return CalibrationTrace(
        status,
        reason,
        profile.case,
        tuple(actions),
        run.model_calls,
        source_unchanged,
        history_unchanged,
        str(script_path) if script_path is not None else None,
        script_sha,
        str(gds_path) if gds_path is not None else None,
        gds_sha,
        dict(run.checks) if run.checks is not None else None,
        dict(run.costs),
        dict(run.verdict_record) if run.verdict_record is not None else None,
        gaps,
        str(memory_path),
        memory_sha,
        str(trace_path),
        trace_sha,
    )
