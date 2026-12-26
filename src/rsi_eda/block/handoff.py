"""D14: seal the unique delivery for the last accepted event or baseline."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping

from rsi_eda.block.run_files import RunFiles


@dataclass(frozen=True)
class BindingBundle:
    verification_id: str
    gds_path: Path
    gds_sha256: str
    official_report_path: Path
    official_report_sha256: str
    script_sha256: str
    deck_sha256: str
    parser_sha256: str
    raw_report_sha256: str
    sanity_json_sha256: str | None = None
    sanity_log_sha256: str | None = None
    scoring_inputs: tuple[tuple[str, str], ...] = ()
    parent_digest: str = ""
    script_path: Path | None = None
    raw_report_path: Path | None = None
    sanity_json_path: Path | None = None


@dataclass(frozen=True)
class SealedHandoff:
    status: Literal["SEALED", "INVALID", "UNVERIFIED"]
    reason: str
    handoff_path: str | None
    handoff_sha256: str | None
    final_gds_path: str | None
    final_gds_sha256: str | None
    final_drc_path: str | None
    final_drc_sha256: str | None
    verification_id: str | None
    parent_digest: str | None
    accepted_event_id: str | None
    baseline: bool
    damaged: tuple[str, ...]
    dependencies: Mapping[str, str]


def _digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def _read_verified(path: Path, expected: str) -> tuple[bytes | None, str]:
    try:
        if path.is_symlink() or not path.is_file():
            return None, f"missing file: {path}"
        data = path.read_bytes()
    except OSError as exc:
        return None, f"unreadable {path}: {exc}"
    if _digest(data) != expected:
        return None, f"digest mismatch: {path}"
    return data, ""


def _failed(
    status: Literal["INVALID", "UNVERIFIED"],
    reason: str,
    *,
    verification_id: str | None = None,
    event_id: str | None = None,
    parent_digest: str | None = None,
    baseline: bool = False,
    damaged: tuple[str, ...] = (),
) -> SealedHandoff:
    return SealedHandoff(
        status,
        reason,
        None,
        None,
        None,
        None,
        None,
        None,
        verification_id,
        parent_digest,
        event_id,
        baseline,
        damaged,
        MappingProxyType({}),
    )


def _select(
    state: Mapping[str, object],
) -> tuple[dict[str, object] | None, str, str]:
    events = state.get("events", [])
    if not isinstance(events, list):
        return None, "", "invalid layout state events"
    chosen: dict[str, object] | None = None
    for event in events:
        if isinstance(event, dict) and event.get("decision") == "ACCEPTED":
            chosen = event
    if chosen is not None:
        return chosen, "event", ""
    baseline = state.get("baseline")
    if isinstance(baseline, dict) and baseline.get("verification_id"):
        return baseline, "baseline", ""
    return None, "", "no accepted event or baseline"


def _copy_exclusive(target: Path, data: bytes, expected: str) -> str:
    if target.exists():
        return f"delivery target exists: {target}"
    try:
        with target.open("xb") as stream:
            stream.write(data)
        if _digest(target.read_bytes()) != expected:
            target.unlink(missing_ok=True)
            return f"copied bytes mismatch: {target}"
    except OSError as exc:
        target.unlink(missing_ok=True)
        return f"copy failed: {target}: {exc}"
    return ""


def seal_handoff(
    files: RunFiles,
    layout_state: Path,
    bindings: Mapping[str, BindingBundle],
) -> SealedHandoff:
    try:
        raw_state = Path(layout_state).read_text()
        state = json.loads(raw_state)
    except (OSError, json.JSONDecodeError) as exc:
        return _failed("UNVERIFIED", f"unreadable layout state: {exc}")
    if not isinstance(state, dict):
        return _failed("UNVERIFIED", "invalid layout state")
    chosen, kind, reason = _select(state)
    if chosen is None:
        return _failed("UNVERIFIED", reason)
    verification_id = chosen.get("verification_id")
    if not isinstance(verification_id, str) or not verification_id.strip():
        return _failed("UNVERIFIED", "missing verification id")
    event_id: str | None = None
    if kind == "event":
        raw_event = chosen.get("event_id")
        if not isinstance(raw_event, str) or not raw_event.strip():
            return _failed("UNVERIFIED", "missing event id", verification_id=verification_id)
        event_id = raw_event
    parent_value = chosen.get("parent_before")
    parent_digest = parent_value if isinstance(parent_value, str) else None

    try:
        agent_meta_bytes = files.agent_meta_path.read_bytes()
        agent_meta = json.loads(agent_meta_bytes)
    except (OSError, json.JSONDecodeError) as exc:
        return _failed(
            "INVALID",
            f"missing agent metadata: {exc}",
            verification_id=verification_id,
            event_id=event_id,
            parent_digest=parent_digest,
            baseline=kind == "baseline",
        )
    if not isinstance(agent_meta, dict) or "agent_status" not in agent_meta:
        return _failed(
            "INVALID",
            "invalid agent metadata",
            verification_id=verification_id,
            event_id=event_id,
            parent_digest=parent_digest,
            baseline=kind == "baseline",
        )
    try:
        frozen_bytes = files.frozen_path.read_bytes()
    except OSError as exc:
        return _failed(
            "INVALID",
            f"missing frozen view: {exc}",
            verification_id=verification_id,
            event_id=event_id,
            parent_digest=parent_digest,
            baseline=kind == "baseline",
        )

    binding: BindingBundle | None = None
    if kind == "baseline":
        gds_raw = chosen.get("gds_path")
        gds_sha = chosen.get("gds_sha256")
        report_raw = chosen.get("report_path")
        report_sha = chosen.get("report_sha256")
        if not (
            isinstance(gds_raw, str)
            and isinstance(gds_sha, str)
            and isinstance(report_raw, str)
            and isinstance(report_sha, str)
        ):
            return _failed(
                "UNVERIFIED",
                "incomplete baseline binding",
                verification_id=verification_id,
                baseline=True,
            )
        gds_path = Path(gds_raw)
        report_path = Path(report_raw)
        gds_expected = gds_sha
        report_expected = report_sha
        if parent_digest is None:
            parent_digest = f"verified_baseline:{verification_id}"
        extra_deps: dict[str, str] = {}
    else:
        binding = bindings.get(verification_id)
        if binding is None:
            return _failed(
                "UNVERIFIED",
                f"missing binding for {verification_id}",
                verification_id=verification_id,
                event_id=event_id,
                parent_digest=parent_digest,
            )
        if binding.verification_id != verification_id:
            return _failed(
                "INVALID",
                f"binding identity mismatch: {binding.verification_id} != {verification_id}",
                verification_id=verification_id,
                event_id=event_id,
                parent_digest=parent_digest,
            )
        candidate_value = chosen.get("candidate_digest")
        if isinstance(candidate_value, str) and candidate_value != binding.gds_sha256:
            return _failed(
                "INVALID",
                "accepted event digest mismatch",
                verification_id=verification_id,
                event_id=event_id,
                parent_digest=parent_digest,
            )
        report_value = chosen.get("report_sha256")
        if (
            isinstance(report_value, str)
            and report_value != binding.official_report_sha256
        ):
            return _failed(
                "INVALID",
                "accepted event report mismatch",
                verification_id=verification_id,
                event_id=event_id,
                parent_digest=parent_digest,
            )
        if parent_digest is None:
            parent_digest = binding.parent_digest
        gds_path = binding.gds_path
        report_path = binding.official_report_path
        gds_expected = binding.gds_sha256
        report_expected = binding.official_report_sha256
        extra_deps = {
            "script_sha256": binding.script_sha256,
            "deck_sha256": binding.deck_sha256,
            "parser_sha256": binding.parser_sha256,
            "raw_report_sha256": binding.raw_report_sha256,
            "official_report_sha256": binding.official_report_sha256,
        }
        if binding.sanity_json_sha256 is not None:
            extra_deps["sanity_json_sha256"] = binding.sanity_json_sha256
        if binding.sanity_log_sha256 is not None:
            extra_deps["sanity_log_sha256"] = binding.sanity_log_sha256
        for key, value in binding.scoring_inputs:
            extra_deps[f"scoring_{key}"] = value

    gds_bytes, gds_error = _read_verified(gds_path, gds_expected)
    if gds_bytes is None:
        return _failed(
            "INVALID",
            f"accepted artifact damaged: {gds_error}",
            verification_id=verification_id,
            event_id=event_id,
            parent_digest=parent_digest,
            baseline=kind == "baseline",
            damaged=(str(gds_path),),
        )
    report_bytes, report_error = _read_verified(report_path, report_expected)
    if report_bytes is None:
        return _failed(
            "INVALID",
            f"accepted report damaged: {report_error}",
            verification_id=verification_id,
            event_id=event_id,
            parent_digest=parent_digest,
            baseline=kind == "baseline",
            damaged=(str(report_path),),
        )

    final_gds = files.case_dir / "final.gds"
    final_drc = files.root / "final.drc.json"
    handoff_path = files.case_dir / "handoff.json"
    copy_error = _copy_exclusive(final_gds, gds_bytes, gds_expected)
    if copy_error:
        return _failed(
            "INVALID",
            copy_error,
            verification_id=verification_id,
            event_id=event_id,
            parent_digest=parent_digest,
            baseline=kind == "baseline",
            damaged=(str(final_gds),),
        )
    copy_error = _copy_exclusive(final_drc, report_bytes, report_expected)
    if copy_error:
        final_gds.unlink(missing_ok=True)
        return _failed(
            "INVALID",
            copy_error,
            verification_id=verification_id,
            event_id=event_id,
            parent_digest=parent_digest,
            baseline=kind == "baseline",
            damaged=(str(final_drc),),
        )

    dependencies = {
        **extra_deps,
        "agent_meta_sha256": _digest(agent_meta_bytes),
        "frozen_sha256": _digest(frozen_bytes),
    }
    references: dict[str, dict[str, str]] = {
        "final_gds": {"path": str(final_gds), "sha256": gds_expected},
        "final_drc": {"path": str(final_drc), "sha256": report_expected},
        "agent_meta": {
            "path": str(files.agent_meta_path),
            "sha256": dependencies["agent_meta_sha256"],
        },
        "frozen": {
            "path": str(files.frozen_path),
            "sha256": dependencies["frozen_sha256"],
        },
    }
    if binding is not None:
        if binding.script_path is not None:
            references["script"] = {
                "path": str(binding.script_path),
                "sha256": binding.script_sha256,
            }
        if binding.raw_report_path is not None:
            references["raw_report"] = {
                "path": str(binding.raw_report_path),
                "sha256": binding.raw_report_sha256,
            }
        if (
            binding.sanity_json_path is not None
            and binding.sanity_json_sha256 is not None
        ):
            references["sanity_json"] = {
                "path": str(binding.sanity_json_path),
                "sha256": binding.sanity_json_sha256,
            }
    payload: dict[str, object] = {
        "format_version": 1,
        "case": files.case,
        "event_id": event_id,
        "verification_id": verification_id,
        "parent_digest": parent_digest,
        "final_gds_sha256": gds_expected,
        "final_drc_sha256": report_expected,
        "baseline": kind == "baseline",
        "dependencies": dict(sorted(dependencies.items())),
        "references": references,
    }
    try:
        with handoff_path.open("xb") as stream:
            stream.write(
                json.dumps(payload, sort_keys=True, indent=2).encode() + b"\n"
            )
    except OSError as exc:
        final_gds.unlink(missing_ok=True)
        final_drc.unlink(missing_ok=True)
        return _failed(
            "INVALID",
            f"handoff write failed: {exc}",
            verification_id=verification_id,
            event_id=event_id,
            parent_digest=parent_digest,
            baseline=kind == "baseline",
        )
    handoff_sha = _digest(handoff_path.read_bytes())
    return SealedHandoff(
        "SEALED",
        "",
        str(handoff_path),
        handoff_sha,
        str(final_gds),
        gds_expected,
        str(final_drc),
        report_expected,
        verification_id,
        parent_digest,
        event_id,
        kind == "baseline",
        (),
        MappingProxyType(dependencies),
    )
