"""L05: G3 adjudicates the reachable scope of textual claims."""

from dataclasses import dataclass
from typing import Literal

from rsi_eda.memory.evidence import EvidenceFact, EvidenceReview
from rsi_eda.memory.learn import Claim, Proposal

VerdictStatus = Literal[
    "supported_positive",
    "conditional_negative",
    "verified_counterexample",
    "audit_only",
    "rejected",
]
Outcome = Literal["publish", "no_update", "reject", "transfer"]
ArmName = Literal["control", "experimental"]


@dataclass(frozen=True)
class PairedArm:
    arm: ArmName
    baseline_sha256: str
    action: str
    variable: str
    fixed_conditions: tuple[str, ...]
    report_sha256: str | None
    g2_decision: str
    new_locations: tuple[str, ...] = ()
    new_via: bool = False


@dataclass(frozen=True)
class ExperimentProtocol:
    protocol_id: str
    proposition: str
    registered: bool
    approved: bool
    comparable: bool
    scope: str
    active_variable: str
    fixed_conditions: tuple[str, ...]
    arms: tuple[PairedArm, ...]


@dataclass(frozen=True)
class ClaimVerdict:
    claim: str
    status: VerdictStatus
    scope: str | None
    reason: str


@dataclass(frozen=True)
class G3Decision:
    outcome: Outcome
    verdicts: tuple[ClaimVerdict, ...]
    publishable: bool
    g2_decisions: tuple[tuple[str, str], ...]
    reasons: tuple[str, ...]


def _protocol_problem(protocol: ExperimentProtocol | None) -> str | None:
    if protocol is None:
        return "counterexample claim requires a registered experiment protocol"
    if not protocol.registered:
        return "experiment protocol is not registered"
    if not protocol.approved:
        return "experiment protocol is not approved"
    if not protocol.comparable:
        return "paired experiment is not comparable"
    if len(protocol.arms) != 2:
        return "paired experiment needs exactly two arms"
    arms = {arm.arm: arm for arm in protocol.arms}
    if set(arms) != {"control", "experimental"}:
        return "paired experiment needs control and experimental arms"
    control = arms["control"]
    experimental = arms["experimental"]
    if control.baseline_sha256 != experimental.baseline_sha256:
        return "paired arms do not share one resolved baseline"
    if not control.action or control.action != experimental.action:
        return "paired arms do not apply the same action"
    if (
        control.variable != protocol.active_variable
        or experimental.variable != protocol.active_variable
    ):
        return "paired arms do not change the single registered variable"
    if (
        control.fixed_conditions != protocol.fixed_conditions
        or experimental.fixed_conditions != protocol.fixed_conditions
    ):
        return "paired arms do not hold the registered fixed conditions"
    if not control.report_sha256 or not experimental.report_sha256:
        return "formal report missing for a paired arm"
    if experimental.g2_decision != "REJECTED":
        return "experimental arm G2 did not reject"
    if not experimental.new_via and not experimental.new_locations:
        return "no new via violation recorded on the experimental arm"
    if not protocol.scope.strip():
        return "registered proposition scope is required"
    return None


def _outcome(proposal: Proposal, verdicts: tuple[ClaimVerdict, ...]) -> Outcome:
    if not proposal.admitted:
        return "reject"
    if proposal.operation == "no_update":
        return "no_update"
    if any(verdict.status == "rejected" for verdict in verdicts):
        return "reject"
    if proposal.operation == "dispute":
        return "transfer"
    if any(
        verdict.status
        in ("supported_positive", "conditional_negative", "verified_counterexample")
        for verdict in verdicts
    ):
        return "publish"
    return "reject"


def _narrow_scope(fact: EvidenceFact) -> str:
    return (
        f"{fact.task_id}:{fact.rule_bundle}:{fact.action}:attempt-{fact.attempt_id}"
    )


def _review_claim(
    claim: Claim,
    evidence: EvidenceReview,
    protocol: ExperimentProtocol | None,
) -> ClaimVerdict:
    if claim.uses_deletion:
        return ClaimVerdict(
            claim.text,
            "rejected",
            None,
            "deletion clearing violates G2 integrity and cannot support a fix",
        )
    if claim.uses_fixed_coordinate:
        return ClaimVerdict(
            claim.text,
            "rejected",
            None,
            "fixed coordinate shift cannot be a general strategy",
        )
    if claim.causal_without_control:
        return ClaimVerdict(
            claim.text,
            "rejected",
            None,
            "causal claim lacks a controlled registered comparison",
        )
    if claim.kind == "counterexample":
        problem = _protocol_problem(protocol)
        if problem is not None:
            return ClaimVerdict(claim.text, "rejected", None, problem)
        assert protocol is not None
        arms = {arm.arm: arm for arm in protocol.arms}
        experimental = arms["experimental"]
        return ClaimVerdict(
            claim.text,
            "verified_counterexample",
            protocol.scope,
            "registered proposition countered within its scope; "
            f"G2 rejection of the {experimental.arm} arm is preserved "
            f"({experimental.g2_decision}, new VIA violation)",
        )
    if evidence.problems:
        summary = "; ".join(f"{item.code}: {item.detail}" for item in evidence.problems)
        return ClaimVerdict(
            claim.text, "audit_only", None, f"evidence has gaps, audit only: {summary}"
        )
    if not evidence.facts:
        return ClaimVerdict(claim.text, "rejected", None, "no sealed evidence facts")
    negative_facts = [
        fact
        for fact in evidence.facts
        if fact.outcome == "failed" or fact.hard_status == "REJECTED"
    ]
    positive_facts = [
        fact
        for fact in evidence.facts
        if fact.hard_status == "PASSED" and fact.outcome != "failed"
    ]
    if claim.kind == "causal":
        return ClaimVerdict(
            claim.text,
            "rejected",
            None,
            "causal generalization requires a registered controlled comparison",
        )
    if claim.kind == "negative":
        if negative_facts:
            fact = negative_facts[0]
            return ClaimVerdict(
                claim.text,
                "conditional_negative",
                _narrow_scope(fact),
                "formal failure supports only the corresponding conditional "
                "negative observation",
            )
        return ClaimVerdict(
            claim.text, "rejected", None, "no formal failure evidence"
        )
    if claim.kind == "general_fix":
        if negative_facts:
            fact = negative_facts[0]
            return ClaimVerdict(
                claim.text,
                "conditional_negative",
                _narrow_scope(fact),
                "single formal failure cannot support a general fix; only a "
                "conditional negative observation is allowed",
            )
        return ClaimVerdict(
            claim.text, "rejected", None, "general fix lacks supporting evidence"
        )
    if positive_facts:
        fact = positive_facts[0]
        return ClaimVerdict(
            claim.text,
            "supported_positive",
            claim.scope or _narrow_scope(fact),
            "formal positive evidence supports the scoped claim",
        )
    return ClaimVerdict(
        claim.text, "rejected", None, "failure evidence cannot support a positive claim"
    )


def review_claims(
    proposal: Proposal,
    evidence: EvidenceReview,
    protocol: ExperimentProtocol | None,
) -> G3Decision:
    verdicts: list[ClaimVerdict] = []
    g2_decisions: tuple[tuple[str, str], ...] = ()
    claims = proposal.claims
    cited = set(proposal.citations)
    scoped = EvidenceReview(
        facts=tuple(fact for fact in evidence.facts if fact.evidence_id in cited),
        problems=tuple(item for item in evidence.problems if item.ref in cited),
        publishable=evidence.publishable,
    )
    if not claims:
        claims = (
            Claim(
                text=proposal.reason,
                kind="negative" if proposal.operation in ("no_update", "dispute") else "positive",
                scope=proposal.scope,
            ),
        )
    for claim in claims:
        verdict = _review_claim(claim, scoped, protocol)
        if verdict.status == "verified_counterexample" and protocol is not None:
            g2_decisions = tuple((arm.arm, arm.g2_decision) for arm in protocol.arms)
        verdicts.append(verdict)
    verdict_tuple = tuple(verdicts)
    outcome = _outcome(proposal, verdict_tuple)
    reasons = tuple(
        f"{verdict.status}: {verdict.reason}"
        for verdict in verdict_tuple
        if verdict.reason
    )
    return G3Decision(
        outcome=outcome,
        verdicts=verdict_tuple,
        publishable=proposal.admitted and outcome == "publish",
        g2_decisions=g2_decisions,
        reasons=reasons,
    )
