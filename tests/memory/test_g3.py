"""L05: G3 claim scope adjudication."""

from hashlib import sha256
from pathlib import Path

from rsi_eda.memory.eligibility import LearningPermit
from rsi_eda.memory.evidence import (
    ArtifactRef,
    EvidenceArchive,
    EvidenceRecord,
    EvidenceReview,
    resolve_evidence,
)
from rsi_eda.memory.g3 import (
    ExperimentProtocol,
    G3Decision,
    PairedArm,
    review_claims,
)
from rsi_eda.memory.learn import (
    Claim,
    LearnBinding,
    LearnContext,
    Operation,
    ProposerDecision,
    Proposal,
    SealedTask,
    propose,
)

FIXED = ("rule_bundle=asap7-config-a", "interval=(3,11)")


def _proposal(
    claim: Claim,
    operation: Operation = "add",
    *,
    citations: tuple[str, ...] = ("evidence-00001",),
) -> Proposal:
    binding = LearnBinding(
        task_id="task-1",
        revision=1,
        origin="wide",
        split="development",
        view_id="view-001",
        view=("view:rule-bundle:asap7-config-a",),
    )
    task = SealedTask(
        task_id="task-1",
        run_id="run-1",
        revision=1,
        origin="wide",
        split="development",
        sealed=True,
        terminal="failed",
        inputs=("input:gap_dbu=4",),
        actions=("action:translate_x",),
        evidence=citations,
        scope="same_net_overlapping_metal",
        prohibitions=("禁止整对象删除",),
        recheck=("目标间距", "通孔覆盖"),
    )

    def recorded(context: LearnContext) -> ProposerDecision:
        return ProposerDecision(
            operation=operation,
            reason="提案理由",
            citations=citations,
            claims=(claim,),
        )

    return propose(binding, task, recorded, 1)


def _protocol(
    *,
    registered: bool = True,
    approved: bool = True,
    comparable: bool = True,
) -> ExperimentProtocol:
    control = PairedArm(
        arm="control",
        baseline_sha256="b" * 64,
        action="translate_x",
        variable="via_coverage_margin",
        fixed_conditions=FIXED,
        report_sha256="c" * 64,
        g2_decision="ADVANCE",
    )
    experimental = PairedArm(
        arm="experimental",
        baseline_sha256="b" * 64,
        action="translate_x",
        variable="via_coverage_margin",
        fixed_conditions=FIXED,
        report_sha256="d" * 64,
        g2_decision="REJECTED",
        new_locations=("VIA.ENCLOSURE@(120,40)",),
        new_via=True,
    )
    return ExperimentProtocol(
        protocol_id="proto-1",
        proposition="退让单片金属不会破坏 VIA 覆盖",
        registered=registered,
        approved=approved,
        comparable=comparable,
        scope="同网重叠金属且 VIA 覆盖余量较小",
        active_variable="via_coverage_margin",
        fixed_conditions=FIXED,
        arms=(control, experimental),
    )


def test_scoped_counterexample() -> None:
    claim = Claim(
        text="在 VIA 覆盖余量很小的同网重叠场景，退让单片金属会新增 VIA 覆盖违例",
        kind="counterexample",
        scope="同网重叠金属且 VIA 覆盖余量较小",
    )
    proposal = _proposal(claim)
    protocol = _protocol()

    decision = review_claims(proposal, EvidenceReview((), (), False), protocol)

    assert isinstance(decision, G3Decision)
    assert decision.outcome == "publish"
    assert decision.publishable is True
    assert len(decision.verdicts) == 1
    verdict = decision.verdicts[0]
    assert verdict.status == "verified_counterexample"
    assert verdict.scope == protocol.scope
    assert "VIA" in verdict.reason
    assert ("experimental", "REJECTED") in decision.g2_decisions
    assert ("control", "ADVANCE") in decision.g2_decisions


def _sealed_evidence(
    root: Path,
    evidence_id: str,
    *,
    outcome: str,
    hard_status: str,
    report: bool = True,
) -> EvidenceReview:
    assert isinstance(root, Path)
    archive = EvidenceArchive(root)
    source = b"input bytes"
    candidate = b"candidate bytes"
    artifacts: dict[str, bytes] = {"input.bin": source, "candidate.bin": candidate}
    report_ref: ArtifactRef | None = None
    if report:
        report_bytes = b"formal report bytes"
        artifacts["report.bin"] = report_bytes
        report_ref = ArtifactRef(
            path="report.bin", sha256=sha256(report_bytes).hexdigest()
        )
    record = EvidenceRecord(
        evidence_id=evidence_id,
        run_id="run-9",
        task_id="task-7",
        revision=1,
        attempt_id=1,
        origin="wide",
        split="development",
        formal=True,
        sealed=True,
        input=ArtifactRef(path="input.bin", sha256=sha256(source).hexdigest()),
        candidate=ArtifactRef(
            path="candidate.bin", sha256=sha256(candidate).hexdigest()
        ),
        report=report_ref,
        rule_bundle="asap7-config-a",
        action="translate_x",
        interval=(3, 11),
        unit="dbu",
        hard_status=hard_status,
        outcome=outcome,
    )
    archive.seal(record, artifacts)
    return resolve_evidence(
        [evidence_id],
        archive,
        (LearningPermit(seal_id=evidence_id, purposes=("learn",), async_transfer=True),),
    )


def test_no_broad_claim(tmp_path: Path) -> None:
    failure = _sealed_evidence(
        tmp_path / "failed",
        "evidence-00021",
        outcome="failed",
        hard_status="REJECTED",
    )
    assert failure.publishable is True and len(failure.facts) == 1

    broad = review_claims(
        _proposal(
            Claim(
                text="退让同网金属即可清零违例，可推广为通用修法",
                kind="general_fix",
                scope="所有场景",
            ),
            citations=("evidence-00021",),
        ),
        failure,
        None,
    )
    broad_verdict = broad.verdicts[0]
    assert broad_verdict.status == "conditional_negative"
    assert broad_verdict.scope is not None and "task-7" in broad_verdict.scope
    assert "negative" in broad_verdict.reason or "general" in broad_verdict.reason

    positive = review_claims(
        _proposal(
            Claim(text="该动作在所有场景有效", kind="positive", scope="所有场景"),
            citations=("evidence-00021",),
        ),
        failure,
        None,
    )
    assert positive.verdicts[0].status == "rejected"
    assert positive.publishable is False

    missing = _sealed_evidence(
        tmp_path / "missing",
        "evidence-00022",
        outcome="failed",
        hard_status="REJECTED",
        report=False,
    )
    assert missing.facts == () and missing.problems
    audit = review_claims(
        _proposal(
            Claim(text="删除后清零即可", kind="negative"),
            citations=("evidence-00022",),
        ),
        missing,
        None,
    )
    assert audit.verdicts[0].status == "audit_only"
    assert "missing_report" in audit.verdicts[0].reason
    assert audit.publishable is False and audit.outcome == "reject"

    deletion = review_claims(
        _proposal(
            Claim(
                text="删除目标图形使 DRC 清零，可作为通用修法",
                kind="general_fix",
                uses_deletion=True,
            ),
            citations=("evidence-00021",),
        ),
        failure,
        None,
    )
    assert deletion.verdicts[0].status == "rejected"
    assert "deletion" in deletion.verdicts[0].reason
    assert deletion.publishable is False and deletion.outcome == "reject"

    fixed = review_claims(
        _proposal(
            Claim(
                text="在 (120,40) 固定平移 8 DBU 即可修复",
                kind="general_fix",
                uses_fixed_coordinate=True,
            ),
            citations=("evidence-00021",),
        ),
        failure,
        None,
    )
    assert fixed.verdicts[0].status == "rejected"
    assert "coordinate" in fixed.verdicts[0].reason or "fixed" in fixed.verdicts[0].reason
    assert fixed.publishable is False

    causal = review_claims(
        _proposal(
            Claim(
                text="因为覆盖余量小，所以必然新增 VIA 违例",
                kind="causal",
                causal_without_control=True,
            ),
            citations=("evidence-00021",),
        ),
        failure,
        None,
    )
    assert causal.verdicts[0].status == "rejected"
    assert "causal" in causal.verdicts[0].reason
    assert causal.publishable is False and causal.outcome == "reject"

    mixed_root = tmp_path / "mixed"
    _sealed_evidence(
        mixed_root, "evidence-00031", outcome="failed", hard_status="REJECTED"
    )
    _sealed_evidence(
        mixed_root, "evidence-00032", outcome="succeeded", hard_status="PASSED"
    )
    mixed = resolve_evidence(
        ["evidence-00031", "evidence-00032"],
        EvidenceArchive(mixed_root),
        (
            LearningPermit("evidence-00031", ("learn",), True),
            LearningPermit("evidence-00032", ("learn",), True),
        ),
    )
    assert mixed.publishable is True and len(mixed.facts) == 2
    cited_only = review_claims(
        _proposal(
            Claim(text="只有被引用失败证据支撑的命题", kind="positive"),
            citations=("evidence-00031",),
        ),
        mixed,
        None,
    )
    assert cited_only.publishable is False
    assert cited_only.outcome == "reject"
    assert cited_only.verdicts[0].status == "rejected"
