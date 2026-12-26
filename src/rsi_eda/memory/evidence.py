"""L04: resolve cited evidence against the sealed archive."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from rsi_eda.memory.eligibility import (
    LearningPermit,
    SealedSource,
    admit_learning,
)

_EVIDENCE_ID = re.compile(r"evidence-[0-9]{5,}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ArtifactRef:
    path: str
    sha256: str


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    run_id: str
    task_id: str
    revision: int
    attempt_id: int
    origin: str
    split: str
    formal: bool
    sealed: bool
    input: ArtifactRef
    candidate: ArtifactRef
    report: ArtifactRef | None
    rule_bundle: str
    action: str
    interval: tuple[int, int] | None
    unit: str
    hard_status: str
    outcome: str


@dataclass(frozen=True)
class EvidenceFact:
    """Archived fact visible to review; never exposes raw archive paths."""

    evidence_id: str
    run_id: str
    task_id: str
    revision: int
    attempt_id: int
    outcome: str
    hard_status: str
    action: str
    interval: tuple[int, int] | None
    unit: str
    rule_bundle: str
    input_sha256: str = ""
    candidate_sha256: str = ""
    report_sha256: str | None = None


@dataclass(frozen=True)
class EvidenceProblem:
    ref: str
    code: str
    detail: str


@dataclass(frozen=True)
class EvidenceReview:
    facts: tuple[EvidenceFact, ...]
    problems: tuple[EvidenceProblem, ...]
    publishable: bool


def _artifact_to_json(ref: ArtifactRef | None) -> dict[str, str] | None:
    if ref is None:
        return None
    return {"path": ref.path, "sha256": ref.sha256}


def _artifact_from_json(value: object) -> ArtifactRef | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("artifact reference must be an object or null")
    data = cast(dict[str, Any], value)
    path = data.get("path")
    digest = data.get("sha256")
    if not isinstance(path, str) or not isinstance(digest, str):
        raise ValueError("artifact reference needs path and sha256")
    if not _DIGEST.fullmatch(digest):
        raise ValueError("artifact sha256 must be a digest")
    return ArtifactRef(path=path, sha256=digest)


def record_to_json(record: EvidenceRecord) -> dict[str, object]:
    return {
        "evidence_id": record.evidence_id,
        "run_id": record.run_id,
        "task_id": record.task_id,
        "revision": record.revision,
        "attempt_id": record.attempt_id,
        "origin": record.origin,
        "split": record.split,
        "formal": record.formal,
        "sealed": record.sealed,
        "input": _artifact_to_json(record.input),
        "candidate": _artifact_to_json(record.candidate),
        "report": _artifact_to_json(record.report),
        "rule_bundle": record.rule_bundle,
        "action": record.action,
        "interval": None if record.interval is None else list(record.interval),
        "unit": record.unit,
        "hard_status": record.hard_status,
        "outcome": record.outcome,
    }


def _str(data: Mapping[str, object], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


def _int(data: Mapping[str, object], key: str) -> int:
    value = data.get(key)
    if type(value) is not int:
        raise ValueError(f"{key} must be an integer")
    return value


def _bool(data: Mapping[str, object], key: str) -> bool:
    value = data.get(key)
    if type(value) is not bool:
        raise ValueError(f"{key} must be a boolean")
    return value


def record_from_json(value: object) -> EvidenceRecord:
    if not isinstance(value, dict):
        raise ValueError("evidence record must be an object")
    data = cast(dict[str, object], value)
    raw_interval = data.get("interval")
    interval: tuple[int, int] | None = None
    if raw_interval is not None:
        if (
            not isinstance(raw_interval, list)
            or len(raw_interval) != 2
            or type(raw_interval[0]) is not int
            or type(raw_interval[1]) is not int
        ):
            raise ValueError("interval must be two integers or null")
        interval = (raw_interval[0], raw_interval[1])
    input_ref = _artifact_from_json(data.get("input"))
    candidate_ref = _artifact_from_json(data.get("candidate"))
    if input_ref is None or candidate_ref is None:
        raise ValueError("input and candidate artifacts are required")
    return EvidenceRecord(
        evidence_id=_str(data, "evidence_id"),
        run_id=_str(data, "run_id"),
        task_id=_str(data, "task_id"),
        revision=_int(data, "revision"),
        attempt_id=_int(data, "attempt_id"),
        origin=_str(data, "origin"),
        split=_str(data, "split"),
        formal=_bool(data, "formal"),
        sealed=_bool(data, "sealed"),
        input=input_ref,
        candidate=candidate_ref,
        report=_artifact_from_json(data.get("report")),
        rule_bundle=_str(data, "rule_bundle"),
        action=_str(data, "action"),
        interval=interval,
        unit=_str(data, "unit"),
        hard_status=_str(data, "hard_status"),
        outcome=_str(data, "outcome"),
    )


def _refs(record: EvidenceRecord) -> tuple[ArtifactRef, ...]:
    refs = [record.input, record.candidate]
    if record.report is not None:
        refs.append(record.report)
    return tuple(refs)


def _safe_child(parent: Path, relative: str) -> Path:
    if not relative or relative.startswith("/") or "\\" in relative:
        raise ValueError(f"invalid relative path {relative!r}")
    parts = relative.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"invalid relative path {relative!r}")
    current = parent
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink not allowed in evidence path")
    resolved = current.resolve()
    root = parent.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError("evidence path escapes archive directory")
    return current


class EvidenceArchive:
    """Directory-backed sealed evidence archive (cross-process addressable)."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    def seal(self, record: EvidenceRecord, artifacts: Mapping[str, bytes]) -> None:
        if not _EVIDENCE_ID.fullmatch(record.evidence_id):
            raise ValueError("invalid evidence id")
        for ref in _refs(record):
            payload = artifacts.get(ref.path)
            if payload is None:
                raise ValueError(f"missing artifact bytes for {ref.path}")
            if sha256(payload).hexdigest() != ref.sha256:
                raise ValueError(f"artifact digest mismatch for {ref.path}")
        self._root.mkdir(parents=True, exist_ok=True)
        directory = self._root / record.evidence_id
        directory.mkdir(mode=0o700)
        for ref in _refs(record):
            target = _safe_child(directory, ref.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(artifacts[ref.path])
        record_path = _safe_child(directory, "record.json")
        with record_path.open("xb") as stream:
            stream.write(
                json.dumps(
                    record_to_json(record),
                    sort_keys=True,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode()
            )

    def load_record(self, evidence_id: str) -> EvidenceRecord | None:
        if not _EVIDENCE_ID.fullmatch(evidence_id):
            return None
        directory = self._root / evidence_id
        record_path = directory / "record.json"
        if record_path.is_symlink() or not record_path.is_file():
            return None
        try:
            raw = json.loads(record_path.read_bytes())
            return record_from_json(raw)
        except (OSError, ValueError):
            return None

    def read_artifact(self, record: EvidenceRecord, ref: ArtifactRef) -> bytes | None:
        directory = self._root / record.evidence_id
        try:
            path = _safe_child(directory, ref.path)
        except ValueError:
            return None
        if path.is_symlink() or not path.is_file():
            return None
        try:
            return path.read_bytes()
        except OSError:
            return None


def _fact(record: EvidenceRecord) -> EvidenceFact:
    return EvidenceFact(
        evidence_id=record.evidence_id,
        run_id=record.run_id,
        task_id=record.task_id,
        revision=record.revision,
        attempt_id=record.attempt_id,
        outcome=record.outcome,
        hard_status=record.hard_status,
        action=record.action,
        interval=record.interval,
        unit=record.unit,
        rule_bundle=record.rule_bundle,
        input_sha256=record.input.sha256,
        candidate_sha256=record.candidate.sha256,
        report_sha256=None if record.report is None else record.report.sha256,
    )


def _check_artifacts(
    record: EvidenceRecord, archive: EvidenceArchive, ref: str
) -> list[EvidenceProblem]:
    problems: list[EvidenceProblem] = []
    entries: list[tuple[str, ArtifactRef]] = [
        ("input", record.input),
        ("candidate", record.candidate),
    ]
    if record.report is not None:
        entries.append(("report", record.report))
    for label, artifact in entries:
        payload = archive.read_artifact(record, artifact)
        if payload is None:
            problems.append(
                EvidenceProblem(ref, "missing_artifact", f"{label} artifact is missing")
            )
        elif sha256(payload).hexdigest() != artifact.sha256:
            problems.append(
                EvidenceProblem(ref, "digest_mismatch", f"{label} sha256 mismatch")
            )
    return problems


def resolve_evidence(
    refs: Sequence[str],
    archive: EvidenceArchive,
    permits: Sequence[LearningPermit],
) -> EvidenceReview:
    facts: list[EvidenceFact] = []
    problems: list[EvidenceProblem] = []
    for ref in refs:
        record = archive.load_record(ref)
        if record is None:
            problems.append(
                EvidenceProblem(ref, "missing", "evidence not found in sealed archive")
            )
            continue
        if record.evidence_id != ref:
            problems.append(
                EvidenceProblem(
                    ref, "misbound_record",
                    "record identity does not match the requested evidence",
                )
            )
            continue
        record_problems = _check_artifacts(record, archive, ref)
        if not record.sealed:
            record_problems.append(
                EvidenceProblem(ref, "not_sealed", "evidence record is not sealed")
            )
        if not record.formal:
            record_problems.append(
                EvidenceProblem(
                    ref, "rehearsal", "rehearsal evidence cannot support publication"
                )
            )
        elif record.report is None:
            record_problems.append(
                EvidenceProblem(
                    ref, "missing_report", "formal evidence has no sealed report"
                )
            )
        source = SealedSource(
            seal_id=record.evidence_id,
            origin=record.origin,
            split=record.split,
            sealed=record.sealed,
        )
        decision = admit_learning(source, "learn", permits)
        if not decision.admitted:
            record_problems.append(
                EvidenceProblem(ref, "not_permitted", decision.reason)
            )
        if record_problems:
            problems.extend(record_problems)
            continue
        facts.append(_fact(record))
    return EvidenceReview(
        facts=tuple(facts),
        problems=tuple(problems),
        publishable=bool(facts) and not problems,
    )
