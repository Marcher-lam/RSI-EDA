"""L04: resolve cited evidence against the sealed archive."""

import json
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from rsi_eda.memory.eligibility import LearningPermit
from rsi_eda.memory.evidence import (
    ArtifactRef,
    EvidenceArchive,
    EvidenceFact,
    EvidenceRecord,
    EvidenceReview,
    resolve_evidence,
)


def _artifact(name: str, payload: bytes) -> ArtifactRef:
    return ArtifactRef(path=name, sha256=sha256(payload).hexdigest())


def _record(
    evidence_id: str,
    *,
    attempt_id: int,
    outcome: str,
    hard_status: str,
    report: bytes | None = b"official report",
    formal: bool = True,
    origin: str = "wide",
    split: str = "development",
    sealed: bool = True,
) -> tuple[EvidenceRecord, dict[str, bytes]]:
    input_bytes = b"input layout " + evidence_id.encode()
    candidate_bytes = b"candidate layout " + evidence_id.encode()
    artifacts: dict[str, bytes] = {
        "input.bin": input_bytes,
        "candidate.bin": candidate_bytes,
    }
    report_ref: ArtifactRef | None = None
    if report is not None:
        artifacts["report.bin"] = report + evidence_id.encode()
        report_ref = ArtifactRef(
            path="report.bin", sha256=sha256(artifacts["report.bin"]).hexdigest()
        )
    record = EvidenceRecord(
        evidence_id=evidence_id,
        run_id="run-3",
        task_id="task-7",
        revision=1,
        attempt_id=attempt_id,
        origin=origin,
        split=split,
        formal=formal,
        sealed=sealed,
        input=_artifact("input.bin", input_bytes),
        candidate=_artifact("candidate.bin", candidate_bytes),
        report=report_ref,
        rule_bundle="asap7-config-a",
        action="translate_x",
        interval=(3, 11),
        unit="dbu",
        hard_status=hard_status,
        outcome=outcome,
    )
    return record, artifacts


def _permit(evidence_id: str) -> LearningPermit:
    return LearningPermit(
        seal_id=evidence_id, purposes=("learn",), async_transfer=True
    )


def test_attempt_isolation(tmp_path: Path) -> None:
    archive = EvidenceArchive(tmp_path / "audit" / "evidence")
    first, first_artifacts = _record(
        "evidence-00001", attempt_id=1, outcome="failed", hard_status="REJECTED"
    )
    second, second_artifacts = _record(
        "evidence-00002", attempt_id=2, outcome="succeeded", hard_status="PASSED"
    )
    archive.seal(first, first_artifacts)
    archive.seal(second, second_artifacts)
    permits = (_permit("evidence-00001"), _permit("evidence-00002"))

    review = resolve_evidence(["evidence-00001"], archive, permits)

    assert isinstance(review, EvidenceReview)
    assert review.publishable is True
    assert review.problems == ()
    assert len(review.facts) == 1
    fact = review.facts[0]
    assert isinstance(fact, EvidenceFact)
    assert fact.evidence_id == "evidence-00001"
    assert fact.run_id == "run-3"
    assert fact.task_id == "task-7"
    assert fact.revision == 1
    assert fact.attempt_id == 1
    assert fact.outcome == "failed"
    assert fact.hard_status == "REJECTED"
    assert fact.action == "translate_x"
    assert fact.interval == (3, 11)
    assert fact.unit == "dbu"
    assert fact.rule_bundle == "asap7-config-a"
    assert not hasattr(fact, "report_path")

    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from rsi_eda.memory.eligibility import LearningPermit\n"
        "from rsi_eda.memory.evidence import EvidenceArchive, resolve_evidence\n"
        "archive = EvidenceArchive(Path(sys.argv[1]))\n"
        "permit = LearningPermit(sys.argv[2], ('learn',), True)\n"
        "review = resolve_evidence([sys.argv[2]], archive, (permit,))\n"
        "print(json.dumps([[f.evidence_id, f.attempt_id, f.outcome] for f in review.facts]))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(archive.root), "evidence-00001"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(proc.stdout) == [["evidence-00001", 1, "failed"]]


def test_misbound_report(tmp_path: Path) -> None:
    archive = EvidenceArchive(tmp_path / "audit" / "evidence")
    good, good_artifacts = _record(
        "evidence-00010", attempt_id=1, outcome="failed", hard_status="REJECTED"
    )
    archive.seal(good, good_artifacts)
    permit = _permit("evidence-00010")

    # Replace the candidate report bytes after sealing.
    report_path = archive.root / "evidence-00010" / "report.bin"
    report_path.write_bytes(b"replaced report content")
    replaced = resolve_evidence(["evidence-00010"], archive, (permit,))
    assert replaced.publishable is False
    assert len(replaced.problems) == 1
    problem = replaced.problems[0]
    assert problem.ref == "evidence-00010"
    assert problem.code == "digest_mismatch"
    assert "report" in problem.detail
    assert replaced.facts == ()

    # Remove evidence entirely.
    removed = resolve_evidence(["evidence-00099"], archive, (permit,))
    assert removed.publishable is False
    assert [p.code for p in removed.problems] == ["missing"]
    assert removed.problems[0].ref == "evidence-00099"

    # Rehearsal evidence never supports publication.
    rehearsal, rehearsal_artifacts = _record(
        "evidence-00011",
        attempt_id=1,
        outcome="failed",
        hard_status="REJECTED",
        formal=False,
    )
    archive.seal(rehearsal, rehearsal_artifacts)
    rehearsal_review = resolve_evidence(
        ["evidence-00011"], archive, (_permit("evidence-00011"),)
    )
    assert rehearsal_review.publishable is False
    assert [p.code for p in rehearsal_review.problems] == ["rehearsal"]
    assert rehearsal_review.problems[0].ref == "evidence-00011"
    assert rehearsal_review.facts == ()

    # A record whose own identity differs from its directory cannot be cited.
    failed, failed_artifacts = _record(
        "evidence-00020", attempt_id=1, outcome="failed", hard_status="REJECTED"
    )
    other, other_artifacts = _record(
        "evidence-00021", attempt_id=2, outcome="succeeded", hard_status="PASSED"
    )
    archive.seal(failed, failed_artifacts)
    archive.seal(other, other_artifacts)
    (archive.root / "evidence-00020" / "record.json").write_bytes(
        (archive.root / "evidence-00021" / "record.json").read_bytes()
    )
    misbound = resolve_evidence(
        ["evidence-00020"],
        archive,
        (_permit("evidence-00020"), _permit("evidence-00021")),
    )
    assert misbound.publishable is False
    assert misbound.facts == ()
    assert len(misbound.problems) == 1
    assert misbound.problems[0].ref == "evidence-00020"
    assert misbound.problems[0].code == "misbound_record"
