"""D15: isolated official scoring and independent re-scoring."""

import json
import subprocess
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Literal, Mapping

from rsi_eda.block.assets import AssetSet
from rsi_eda.block.handoff import SealedHandoff


@dataclass(frozen=True)
class ScoreProcess:
    exit_code: int
    log: str


ScoreRunner = Callable[[tuple[str, ...]], ScoreProcess]


@dataclass(frozen=True)
class ScoreAudit:
    status: Literal["SCORED", "INVALID", "UNVERIFIED"]
    reason: str
    destination: str
    command: tuple[str, ...]
    exit_code: int | None
    inputs: Mapping[str, str]
    official_score_path: str | None
    official_score_sha256: str | None
    official_score: Mapping[str, object] | None
    audit_path: str | None
    result_path: str | None
    result: Mapping[str, object]
    changes: tuple[str, ...]


def _default_run(command: tuple[str, ...]) -> ScoreProcess:
    process = subprocess.run(command, capture_output=True, text=True, timeout=600)
    return ScoreProcess(process.returncode, process.stdout + process.stderr)


def _digest(path: str | Path) -> str | None:
    try:
        return sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _runtime(meta_path: Path | None) -> float | None:
    if meta_path is None:
        return None
    try:
        data = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("agent_runtime_seconds")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


_DEP_KEYS = {
    "agent_meta": "agent_meta_sha256",
    "frozen": "frozen_sha256",
    "script": "script_sha256",
    "raw_report": "raw_report_sha256",
    "sanity_json": "sanity_json_sha256",
}


def score_handoff(
    assets: AssetSet,
    handoff: SealedHandoff,
    destination: Path,
    *,
    run: ScoreRunner | None = None,
) -> ScoreAudit:
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)

    def invalid(
        reason: str,
        changes: tuple[str, ...],
        *,
        command: tuple[str, ...] = (),
        inputs: Mapping[str, str] | None = None,
        stage: str = "verify_seal",
        exit_code: int | None = None,
    ) -> ScoreAudit:
        root: Path | None = None
        meta_path: Path | None = None
        if handoff.handoff_path:
            hp = Path(handoff.handoff_path)
            root = hp.parent.parent
            try:
                raw = json.loads(hp.read_text())
            except (OSError, json.JSONDecodeError):
                raw = None
            if isinstance(raw, dict):
                refs = raw.get("references")
                if isinstance(refs, dict):
                    entry = refs.get("agent_meta")
                    if isinstance(entry, dict) and isinstance(entry.get("path"), str):
                        meta_path = Path(entry["path"])
        runtime = _runtime(meta_path)
        result_payload: dict[str, object] = {
            "run_valid": False,
            "invalid_stage": stage,
            "invalid_reason": reason,
            "changes": list(changes),
            "costs": {"scoring_calls": 0, "agent_runtime_seconds": runtime},
            "anomalies": [reason],
            "score_ref": None,
        }
        result_path: str | None = None
        if root is not None:
            root_result = root / "result.json"
            if not root_result.exists():
                try:
                    with root_result.open("x", encoding="utf-8") as stream:
                        stream.write(
                            json.dumps(result_payload, sort_keys=True, indent=2) + "\n"
                        )
                except OSError:
                    pass
            if root_result.exists():
                result_path = str(root_result)
        dest_result = dest / "result.json"
        try:
            with dest_result.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(result_payload, sort_keys=True, indent=2) + "\n")
            if result_path is None:
                result_path = str(dest_result)
        except OSError:
            pass
        return ScoreAudit(
            "INVALID",
            reason,
            str(dest),
            command,
            exit_code,
            MappingProxyType(dict(inputs or {})),
            None,
            None,
            None,
            None,
            result_path,
            MappingProxyType(result_payload),
            changes,
        )

    if handoff.status != "SEALED" or not handoff.handoff_path:
        return invalid("handoff is not sealed", ("handoff",))
    hp = Path(handoff.handoff_path)
    if not hp.is_file() or _digest(hp) != handoff.handoff_sha256:
        return invalid("sealed handoff changed", ("handoff",))
    try:
        payload = json.loads(hp.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return invalid(f"unreadable handoff: {exc}", ("handoff",))
    if not isinstance(payload, dict):
        return invalid("invalid handoff structure", ("handoff",))
    dependencies = payload.get("dependencies")
    references = payload.get("references")
    if not isinstance(dependencies, dict) or not isinstance(references, dict):
        return invalid("handoff missing dependencies or references", ("handoff",))
    if (
        payload.get("final_gds_sha256") != handoff.final_gds_sha256
        or payload.get("final_drc_sha256") != handoff.final_drc_sha256
    ):
        return invalid("handoff digest binding mismatch", ("handoff",))

    changes: list[str] = []
    reasons: list[str] = []
    for name in ("final_gds", "final_drc", "agent_meta"):
        if name not in references:
            changes.append(name)
            reasons.append(f"missing reference: {name}")
    for name, spec in references.items():
        if (
            not isinstance(spec, dict)
            or not isinstance(spec.get("path"), str)
            or not isinstance(spec.get("sha256"), str)
        ):
            changes.append(name)
            reasons.append(f"invalid reference: {name}")
            continue
        actual = _digest(spec["path"])
        if actual is None or actual != spec["sha256"]:
            changes.append(name)
            reasons.append(f"reference changed: {name} ({spec['path']})")
            continue
        if name == "final_gds":
            if spec["sha256"] != handoff.final_gds_sha256 or spec["path"] != handoff.final_gds_path:
                changes.append(name)
                reasons.append(f"handoff reference mismatch: {name}")
        elif name == "final_drc":
            if spec["sha256"] != handoff.final_drc_sha256 or spec["path"] != handoff.final_drc_path:
                changes.append(name)
                reasons.append(f"handoff reference mismatch: {name}")
        elif name in _DEP_KEYS:
            if dependencies.get(_DEP_KEYS[name]) != spec["sha256"]:
                changes.append(name)
                reasons.append(f"dependency mismatch: {name}")
    if changes:
        ordered_changes = tuple(dict.fromkeys(changes))
        ordered_reasons = "; ".join(dict.fromkeys(reasons))
        return invalid(ordered_reasons, ordered_changes)

    if not assets.runnable:
        return invalid("missing assets: " + ", ".join(assets.missing), ("assets",))
    for name in ("drc_report", "score_repair"):
        entry = assets.entries.get(name)
        if entry is None or entry.sha256 is None or _digest(entry.path) != entry.sha256:
            return invalid(
                f"official {name} changed", (name,), stage="verify_assets"
            )
    meta_path = Path(references["agent_meta"]["path"])
    new_drc = Path(references["final_drc"]["path"])
    official_original = assets.entries["drc_report"].path
    score_script = assets.entries["score_repair"].path
    output = dest / "official_score.json"
    command = (
        sys.executable,
        str(score_script),
        "--original-drc",
        str(official_original),
        "--new-drc",
        str(new_drc),
        "--agent-meta",
        str(meta_path),
        "--output",
        str(output),
    )
    inputs = {
        "original_drc": assets.entries["drc_report"].sha256 or "",
        "new_drc": str(references["final_drc"]["sha256"]),
        "agent_meta": str(references["agent_meta"]["sha256"]),
        "score_script": assets.entries["score_repair"].sha256 or "",
    }
    outcome = (run or _default_run)(command)
    log_path = dest / "score.log"
    log_path.write_text(outcome.log)
    log_sha = sha256(log_path.read_bytes()).hexdigest()
    if outcome.exit_code != 0:
        return invalid(
            f"scorer exit {outcome.exit_code}",
            (),
            command=command,
            inputs=inputs,
            stage="score",
            exit_code=outcome.exit_code,
        )
    if not output.is_file():
        return invalid(
            "missing official score",
            (),
            command=command,
            inputs=inputs,
            stage="score",
            exit_code=outcome.exit_code,
        )
    score_bytes = output.read_bytes()
    score_sha = sha256(score_bytes).hexdigest()
    try:
        official = json.loads(score_bytes.decode())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return invalid(
            f"unreadable official score: {exc}",
            (),
            command=command,
            inputs=inputs,
            stage="score",
            exit_code=outcome.exit_code,
        )
    if not isinstance(official, dict):
        return invalid(
            "invalid official score",
            (),
            command=command,
            inputs=inputs,
            stage="score",
            exit_code=outcome.exit_code,
        )
    try:
        meta_data = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        meta_data = {}
    if not isinstance(meta_data, dict):
        meta_data = {}
    runtime_seconds = meta_data.get("agent_runtime_seconds")
    first_last = {
        key: official.get(key)
        for key in (
            "original_violations",
            "final_violations",
            "removed_violations",
            "new_violations",
        )
    }
    root = hp.parent.parent
    root_result = root / "result.json"
    score_ref = {"path": str(output), "sha256": score_sha}
    result_payload: dict[str, object] = {
        "run_valid": True,
        "acceptance": {
            "agent_status": meta_data.get("agent_status"),
            "valid_repair": official.get("valid_repair"),
        },
        "first_last_delta": first_last,
        "costs": {"scoring_calls": 1, "agent_runtime_seconds": runtime_seconds},
        "score_ref": score_ref,
        "anomalies": [],
    }
    if root_result.is_file():
        try:
            existing = json.loads(root_result.read_text())
        except (OSError, json.JSONDecodeError):
            existing = None
        if isinstance(existing, dict) and isinstance(existing.get("score_ref"), dict):
            result_payload["score_ref"] = existing["score_ref"]
            result_payload["audit_score_ref"] = score_ref
    else:
        with root_result.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result_payload, sort_keys=True, indent=2) + "\n")
    dest_result = dest / "result.json"
    dest_result.write_text(
        json.dumps(result_payload, sort_keys=True, indent=2) + "\n"
    )
    audit_payload = {
        "destination": str(dest),
        "status": "SCORED",
        "command": list(command),
        "exit_code": outcome.exit_code,
        "inputs": inputs,
        "official_score_path": str(output),
        "official_score_sha256": score_sha,
        "log_path": str(log_path),
        "log_sha256": log_sha,
        "score_ref": result_payload["score_ref"],
    }
    audit_path = dest / "score_audit.json"
    audit_path.write_text(json.dumps(audit_payload, sort_keys=True, indent=2) + "\n")
    return ScoreAudit(
        "SCORED",
        "",
        str(dest),
        command,
        outcome.exit_code,
        MappingProxyType(inputs),
        str(output),
        score_sha,
        MappingProxyType(official),
        str(audit_path),
        str(root_result),
        MappingProxyType(result_payload),
        (),
    )
