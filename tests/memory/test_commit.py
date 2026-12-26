"""L14: persist reviewed decisions through the single-writer protocol."""

from hashlib import sha256
from pathlib import Path

from rsi_eda.memory.commit import CommitRequest, Settlement, commit_decision
from rsi_eda.memory.eligibility import LearningPermit
from rsi_eda.memory.event_lookup import AuditLog, lookup_event
from rsi_eda.memory.evidence import (
    ArtifactRef,
    EvidenceArchive,
    EvidenceRecord,
    EvidenceReview,
    resolve_evidence,
)
from rsi_eda.memory.g3 import G3Decision, review_claims
from rsi_eda.memory.genesis import Binding, initialize
from rsi_eda.memory.history import read_history, read_pointer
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
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.request import identify_request
from rsi_eda.memory.revision import (
    FactRegistry,
    FactSpec,
    Revision,
    revision_to_bytes,
    validate_revision,
)
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot
from rsi_eda.memory.writer import WriterPolicy, acquire_writer

PUBLISHER = "runtime-publisher"
POLICY = WriterPolicy(registered=(PUBLISHER,), lock_timeout_ms=100)


def _registry() -> FactRegistry:
    return FactRegistry(
        facts={
            "gap_dbu": FactSpec(
                fact="gap_dbu",
                value_type="int",
                unit="dbu",
                operators=("eq", "gte"),
                source="measure",
                scope="interval",
            ),
        },
        rule_bundles=frozenset({"asap7-config-a"}),
    )


def _revision(
    experience_id: str,
    *,
    revision: int = 1,
    previous: int | None = None,
    evidence_id: str = "evidence-00001",
    claim: str = "经验命题",
) -> Revision:
    entry: dict[str, object] = {
        "format_version": 1,
        "experience_id": experience_id,
        "revision": revision,
        "previous_revision": previous,
        "status": "recommended",
        "match": {
            "rule_bundle": "asap7-config-a",
            "physical_relation": "spacing",
            "topology": "same_net_overlapping_metal",
            "required_observations": [
                {"fact": "gap_dbu", "operator": "gte", "value": 4, "unit": "dbu"}
            ],
        },
        "guidance": {
            "claim": claim,
            "procedure": ["查询有效边"],
            "recheck": ["目标间距"],
        },
        "skill_refs": [],
        "evidence_refs": [evidence_id],
        "change_reason": "新增经验",
    }
    return validate_revision(entry, _registry())


def _evidence(
    tmp_path: Path,
    *,
    evidence_id: str = "evidence-00001",
    outcome: str = "succeeded",
    hard_status: str = "PASSED",
    report: bool = True,
) -> EvidenceReview:
    archive = EvidenceArchive(tmp_path / "archive")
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
        (
            LearningPermit(
                seal_id=evidence_id, purposes=("learn",), async_transfer=True
            ),
        ),
    )


def _proposal(
    *,
    task_id: str = "task-1",
    operation: Operation = "add",
    claim: Claim | None = None,
    evidence_id: str = "evidence-00001",
    scope: str = "same_net_overlapping_metal",
) -> Proposal:
    binding = LearnBinding(
        task_id=task_id,
        revision=1,
        origin="wide",
        split="development",
        view_id="view-001",
        view=("view:rule-bundle:asap7-config-a",),
    )
    task = SealedTask(
        task_id=task_id,
        run_id="run-1",
        revision=1,
        origin="wide",
        split="development",
        sealed=True,
        terminal="succeeded",
        inputs=("input:gap_dbu=4",),
        actions=("action:translate_x",),
        evidence=(evidence_id,),
        scope=scope,
        prohibitions=("禁止整对象删除",),
        recheck=("目标间距",),
    )
    if claim is None:
        claim = Claim(text="经验命题", kind="positive", scope=scope)

    def recorded(context: LearnContext) -> ProposerDecision:
        return ProposerDecision(
            operation=operation,
            reason="审核通过的新增经验",
            citations=(evidence_id,),
            claims=(claim,),
        )

    return propose(binding, task, recorded, 1)


def _request(
    proposal: Proposal,
    evidence: EvidenceReview,
    revision: Revision | None,
    base: str,
    *,
    event_id: str = "event-0001",
    candidate_digest: str | None = None,
    attempt: int = 1,
) -> CommitRequest:
    identity = identify_request(event_id, proposal, base, evidence)
    digest = candidate_digest
    if digest is None and revision is not None:
        digest = sha256(revision_to_bytes(revision)).hexdigest()
    return CommitRequest(
        identity=identity,
        publisher=PUBLISHER,
        policy=POLICY,
        registry=_registry(),
        proposal=proposal,
        evidence=evidence,
        revision=revision,
        candidate_digest=digest or "",
        attempt=attempt,
    )


def _library(tmp_path: Path) -> tuple[Path, Binding, ObjectStore]:
    root = tmp_path / "memory"
    registry = _registry()
    binding = initialize(root, PUBLISHER, registry)
    return root, binding, ObjectStore(root)


def test_published_once(tmp_path: Path) -> None:
    root, binding, store = _library(tmp_path)
    registry = _registry()
    evidence = _evidence(tmp_path)
    first_claim = Claim(
        text="第一条经验命题", kind="positive", scope="same_net_overlapping_metal"
    )
    bad_proposal = _proposal(claim=first_claim)
    bad_revision = _revision("exp-000001", claim="完全不同的修法，未经提案或核准")
    bad_decision = review_claims(bad_proposal, evidence, None)
    assert bad_decision.outcome == "publish"
    bad_request = _request(
        bad_proposal, evidence, bad_revision, binding.genesis_commit_id,
        event_id="event-bad-claim",
    )
    rejected = commit_decision(
        store, bad_request, binding.genesis_commit_id, bad_decision
    )
    assert rejected.status == "REJECTED"
    assert "claim" in rejected.reason
    assert read_pointer(store).commit_id == binding.genesis_commit_id
    assert not (root / "experiences" / "exp-000001").exists()

    proposal = _proposal(claim=first_claim)
    revision = _revision("exp-000001", claim="第一条经验命题")
    decision = review_claims(proposal, evidence, None)
    assert decision.outcome == "publish"
    assert decision.publishable is True
    request = _request(proposal, evidence, revision, binding.genesis_commit_id)

    settlement = commit_decision(store, request, binding.genesis_commit_id, decision)

    assert isinstance(settlement, Settlement)
    assert settlement.status == "PUBLISHED"
    assert settlement.replayed is False
    assert settlement.commit_id is not None
    assert settlement.commit_id != binding.genesis_commit_id
    assert settlement.snapshot_id is not None
    assert settlement.snapshot_id != binding.snapshot_id
    assert settlement.base_commit == binding.genesis_commit_id

    pointer = read_pointer(store)
    assert pointer.commit_id == settlement.commit_id
    assert pointer.snapshot_id == settlement.snapshot_id
    chain = read_history(store, pointer)
    assert len(chain.commits) == 2
    head = chain.head
    assert head.operation == "publish"
    assert head.parent_commit_id == binding.genesis_commit_id
    assert head.event_id == "event-0001"
    assert head.request_digest == request.identity.request_digest

    snapshot = verify_snapshot(
        store, SnapshotRef(pointer.snapshot_id, pointer.sha256), registry
    )
    assert [entry.experience_id for entry in snapshot.entries] == ["exp-000001"]
    assert snapshot.entries[0].revision == 1
    assert snapshot.entries[0].value.guidance.claim == "第一条经验命题"
    assert snapshot.parent_snapshot_id == binding.snapshot_id

    assert len(list((root / "experiences" / "exp-000001").glob("rev-*.json"))) == 1
    assert len(list((root / "snapshots").glob("*.json"))) == 2
    assert len(list((root / "commits").glob("*.json"))) == 2

    audit = AuditLog(root)
    records = audit.for_event("event-0001")
    assert any(
        record.status == "PUBLISHED"
        and record.base_commit == binding.genesis_commit_id
        and record.candidate_digest == request.candidate_digest
        and record.attempt == 1
        for record in records
    )

    replay = commit_decision(store, request, binding.genesis_commit_id, decision)
    assert replay.status == "PUBLISHED"
    assert replay.replayed is True
    assert replay.commit_id == settlement.commit_id
    assert read_pointer(store).commit_id == settlement.commit_id
    assert len(list((root / "commits").glob("*.json"))) == 2
    assert len(list((root / "snapshots").glob("*.json"))) == 2
    assert len(read_history(store, read_pointer(store)).commits) == 2

    revision2 = _revision("exp-000002", claim="第二条经验命题")
    proposal2 = _proposal(
        task_id="task-2",
        claim=Claim(text="第二条经验命题", kind="positive", scope="same_net_overlapping_metal"),
    )
    decision2 = review_claims(proposal2, evidence, None)
    assert decision2.outcome == "publish"
    request2 = _request(
        proposal2, evidence, revision2, settlement.commit_id, event_id="event-0002"
    )
    settlement2 = commit_decision(store, request2, settlement.commit_id, decision2)
    assert settlement2.status == "PUBLISHED"
    assert settlement2.replayed is False
    pointer2 = read_pointer(store)
    snapshot2 = verify_snapshot(
        store, SnapshotRef(pointer2.snapshot_id, pointer2.sha256), registry
    )
    assert [entry.experience_id for entry in snapshot2.entries] == [
        "exp-000001",
        "exp-000002",
    ]
    assert snapshot2.parent_snapshot_id == settlement.snapshot_id


def _no_evidence() -> EvidenceReview:
    return EvidenceReview(facts=(), problems=(), publishable=False)


def test_settled_without_publish(tmp_path: Path) -> None:
    root, binding, store = _library(tmp_path)
    no_evidence = _no_evidence()

    proposal = _proposal(operation="no_update")
    decision = review_claims(proposal, no_evidence, None)
    assert decision.outcome == "no_update"
    request = _request(
        proposal, no_evidence, None, binding.genesis_commit_id, event_id="event-0002"
    )

    settlement = commit_decision(store, request, binding.genesis_commit_id, decision)

    assert settlement.status == "SETTLED_NOOP"
    assert settlement.replayed is False
    assert settlement.commit_id is not None
    assert settlement.snapshot_id == binding.snapshot_id
    pointer = read_pointer(store)
    assert pointer.commit_id == settlement.commit_id
    assert pointer.snapshot_id == binding.snapshot_id
    chain = read_history(store, pointer)
    assert len(chain.commits) == 2
    assert chain.head.operation == "settle_noop"
    assert chain.head.parent_commit_id == binding.genesis_commit_id
    assert chain.head.snapshot_id == binding.snapshot_id
    assert len(list((root / "snapshots").glob("*.json"))) == 1
    assert not (root / "experiences").exists()
    assert len(list((root / "commits").glob("*.json"))) == 2

    replay = commit_decision(store, request, binding.genesis_commit_id, decision)
    assert replay.status == "SETTLED_NOOP"
    assert replay.replayed is True
    assert replay.commit_id == settlement.commit_id
    assert len(list((root / "commits").glob("*.json"))) == 2
    assert len(read_history(store, read_pointer(store)).commits) == 2
    assert read_pointer(store).commit_id == settlement.commit_id

    reject_proposal = _proposal(
        claim=Claim(
            text="删除图形即可通用修法", kind="general_fix", uses_deletion=True
        )
    )
    reject_decision = review_claims(reject_proposal, no_evidence, None)
    assert reject_decision.outcome == "reject"
    reject_request = _request(
        reject_proposal,
        no_evidence,
        None,
        settlement.commit_id,
        event_id="event-0003",
    )
    rejected = commit_decision(
        store, reject_request, settlement.commit_id, reject_decision
    )
    assert rejected.status == "REJECTED"
    assert rejected.commit_id is None
    assert rejected.snapshot_id is None
    assert rejected.reason != ""
    records = AuditLog(root).for_event("event-0003")
    assert [record.status for record in records] == ["REJECTED"]
    assert records[0].base_commit == settlement.commit_id
    assert records[0].attempt == 1
    assert read_pointer(store).commit_id == settlement.commit_id
    assert len(list((root / "commits").glob("*.json"))) == 2

    transfer_decision = G3Decision(
        outcome="transfer",
        verdicts=(),
        publishable=False,
        g2_decisions=(),
        reasons=("冲突转交 Learn 协调",),
    )
    transfer_proposal = _proposal(operation="dispute")
    transfer_request = _request(
        transfer_proposal,
        no_evidence,
        None,
        settlement.commit_id,
        event_id="event-0004",
    )
    transferred = commit_decision(
        store, transfer_request, settlement.commit_id, transfer_decision
    )
    assert transferred.status == "TRANSFERRED"
    assert transferred.commit_id is None
    transfer_records = AuditLog(root).for_event("event-0004")
    assert [record.status for record in transfer_records] == ["TRANSFERRED"]
    assert read_pointer(store).commit_id == settlement.commit_id
    assert len(list((root / "commits").glob("*.json"))) == 2

    audit = AuditLog(root)
    current = read_history(store, read_pointer(store))
    lookup_reject = lookup_event(current, audit, reject_request.identity)
    assert lookup_reject.published is False
    assert lookup_reject.outcome == "AUDIT_ONLY"
    lookup_transfer = lookup_event(current, audit, transfer_request.identity)
    assert lookup_transfer.published is False
    assert lookup_transfer.outcome == "AUDIT_ONLY"

    stale_proposal = _proposal(operation="no_update")
    stale_decision = review_claims(stale_proposal, no_evidence, None)
    stale_request = _request(
        stale_proposal,
        no_evidence,
        None,
        settlement.commit_id,
        event_id="event-0005",
    )
    stale = commit_decision(
        store, stale_request, binding.genesis_commit_id, stale_decision
    )
    assert stale.status == "STALE"
    assert stale.commit_id is None
    assert read_pointer(store).commit_id == settlement.commit_id
    assert len(list((root / "commits").glob("*.json"))) == 2
    lease_check = acquire_writer(root, PUBLISHER, POLICY)
    assert lease_check.held
    lease_check.release()
