"""L21: coordinate one proposal against the latest commit."""

from hashlib import sha256
from pathlib import Path

from rsi_eda.memory.commit import CommitRequest, Settlement, commit_decision
from rsi_eda.memory.event_lookup import AuditLog, lookup_event
from rsi_eda.memory.coordinator import CoordinatorPolicy, coordinate
from rsi_eda.memory.eligibility import LearningPermit
from rsi_eda.memory.evidence import (
    ArtifactRef,
    EvidenceArchive,
    EvidenceRecord,
    EvidenceReview,
    resolve_evidence,
)
from rsi_eda.memory.g3 import G3Decision, review_claims
from rsi_eda.memory.genesis import Binding, initialize
from rsi_eda.memory.history import (
    Pointer,
    build_commit,
    commit_bytes,
    load_commit,
    pointer_bytes,
    read_history,
    read_pointer,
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
from rsi_eda.memory.objects import ObjectIdentity, ObjectStore
from rsi_eda.memory.request import RequestIdentity, identify_request
from rsi_eda.memory.revision import (
    FactRegistry,
    FactSpec,
    Revision,
    revision_to_bytes,
    validate_revision,
)
from rsi_eda.memory.rollback import RollbackPolicy, rollback
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot
from rsi_eda.memory.view import ViewPolicy, export_view
from rsi_eda.memory.writer import WriterPolicy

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
    min_gap: int = 4,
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
                {"fact": "gap_dbu", "operator": "gte", "value": min_gap, "unit": "dbu"}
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
) -> EvidenceReview:
    archive = EvidenceArchive(tmp_path / "archive")
    source = b"input bytes"
    candidate = b"candidate bytes"
    report_bytes = b"formal report bytes"
    artifacts: dict[str, bytes] = {
        "input.bin": source,
        "candidate.bin": candidate,
        "report.bin": report_bytes,
    }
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
        report=ArtifactRef(
            path="report.bin", sha256=sha256(report_bytes).hexdigest()
        ),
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
    attempt: int = 1,
) -> CommitRequest:
    identity = identify_request(event_id, proposal, base, evidence)
    digest = ""
    if revision is not None:
        digest = sha256(revision_to_bytes(revision)).hexdigest()
    return CommitRequest(
        identity=identity,
        publisher=PUBLISHER,
        policy=POLICY,
        registry=_registry(),
        proposal=proposal,
        evidence=evidence,
        revision=revision,
        candidate_digest=digest,
        attempt=attempt,
    )


def _library(tmp_path: Path) -> tuple[Path, Binding, ObjectStore]:
    root = tmp_path / "memory"
    binding = initialize(root, PUBLISHER, _registry())
    return root, binding, ObjectStore(root)


def _publish(
    store: ObjectStore,
    evidence: EvidenceReview,
    experience_id: str,
    claim: str,
    *,
    parent: str,
    event_id: str,
    task_id: str,
    min_gap: int = 4,
) -> Settlement:
    revision = _revision(experience_id, claim=claim, min_gap=min_gap)
    proposal = _proposal(
        task_id=task_id,
        claim=Claim(text=claim, kind="positive", scope="same_net_overlapping_metal"),
    )
    decision = review_claims(proposal, evidence, None)
    assert decision.outcome == "publish"
    request = _request(proposal, evidence, revision, parent, event_id=event_id)
    settlement = commit_decision(store, request, parent, decision)
    assert settlement.status == "PUBLISHED"
    return settlement


def test_same_snapshot_new_commit(tmp_path: Path) -> None:
    _, binding, store = _library(tmp_path)
    evidence = _evidence(tmp_path)

    baseline = _publish(
        store,
        evidence,
        "exp-000002",
        "基线无关经验",
        parent=binding.genesis_commit_id,
        event_id="event-0002",
        task_id="task-2",
        min_gap=10,
    )
    pointer = read_pointer(store)
    base_snapshot = SnapshotRef(pointer.snapshot_id, pointer.sha256)
    base_commit = baseline.commit_id
    assert base_commit is not None

    _publish(
        store,
        evidence,
        "exp-000003",
        "随后写入的经验",
        parent=base_commit,
        event_id="event-0003",
        task_id="task-3",
        min_gap=12,
    )
    mid_pointer = read_pointer(store)

    rollback_identity = RequestIdentity(
        event_id="event-rb",
        request_digest="c" * 64,
        original_base=mid_pointer.commit_id,
    )
    rollback_settlement = rollback(
        store, rollback_identity, base_snapshot, RollbackPolicy(PUBLISHER, POLICY, _registry())
    )
    assert rollback_settlement.status == "ROLLED_BACK"
    head_commit = rollback_settlement.commit_id
    assert head_commit is not None
    current_pointer = read_pointer(store)
    assert current_pointer.snapshot_id == base_snapshot.snapshot_id
    assert current_pointer.commit_id != base_commit

    revision = _revision("exp-000001", claim="旧请求新增经验")
    proposal = _proposal(
        task_id="task-1",
        claim=Claim(text="旧请求新增经验", kind="positive", scope="same_net_overlapping_metal"),
    )
    decision = review_claims(proposal, evidence, None)
    assert decision.outcome == "publish"
    old_request = _request(proposal, evidence, revision, base_commit, event_id="event-old")

    settlement = coordinate(
        store,
        old_request,
        decision,
        CoordinatorPolicy(max_rebases=2, retry_budget_ms=5000),
    )

    assert settlement.status == "PUBLISHED"
    assert settlement.base_commit == head_commit
    assert settlement.commit_id is not None
    pointer_after = read_pointer(store)
    assert pointer_after.commit_id == settlement.commit_id
    chain = read_history(store, pointer_after)
    head = chain.head
    assert head.commit_id == settlement.commit_id
    assert head.parent_commit_id == head_commit
    assert head.event_id == "event-old"
    snapshot = verify_snapshot(
        store, SnapshotRef(pointer_after.snapshot_id, pointer_after.sha256), _registry()
    )
    ids = [entry.experience_id for entry in snapshot.entries]
    assert "exp-000002" in ids
    assert "exp-000001" in ids
    assert "exp-000003" not in ids
    expected_digest = sha256(revision_to_bytes(revision)).hexdigest()
    assert settlement.candidate_digest == expected_digest
    published = AuditLog(store.root).for_event("event-old")
    assert [record.status for record in published] == ["PUBLISHED"]
    assert published[0].base_commit == head_commit
    assert published[0].candidate_digest == expected_digest

    replay = coordinate(
        store,
        old_request,
        decision,
        CoordinatorPolicy(max_rebases=2, retry_budget_ms=5000),
    )
    assert replay.status == "PUBLISHED"
    assert replay.replayed is True
    assert replay.commit_id == settlement.commit_id


class _RacingStore(ObjectStore):
    """Simulates a concurrent writer advancing the head on every pointer read."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self._base = ObjectStore(root)
        self._counter = 0

    def read_path(
        self, relative_path: str, expected_sha256: str | None = None
    ) -> bytes:
        if relative_path == "current.json":
            self._advance()
        return super().read_path(relative_path, expected_sha256)

    def _advance(self) -> None:
        pointer = read_pointer(self._base)
        head = load_commit(self._base, pointer.commit_id)
        self._counter += 1
        commit = build_commit(
            parent_commit_id=head.commit_id,
            operation="settle_noop",
            snapshot_id=head.snapshot_id,
            snapshot_sha256=head.snapshot_sha256,
            event_id=f"event-racer-{self._counter}",
            request_digest=sha256(f"racer-{self._counter}".encode()).hexdigest(),
            timestamp="2026-12-25T00:00:00+00:00",
            reason="concurrent settle_noop",
        )
        self._base.store(
            ObjectIdentity("commit", commit.commit_id), commit_bytes(commit)
        )
        new_pointer = Pointer(
            format_version=1,
            commit_id=commit.commit_id,
            snapshot_id=commit.snapshot_id,
            sha256=commit.snapshot_sha256,
        )
        (self.root / "current.json").write_bytes(pointer_bytes(new_pointer))


def test_bounded_retry(tmp_path: Path) -> None:
    _, binding, _ = _library(tmp_path)
    root = tmp_path / "memory"
    racing = _RacingStore(root)
    evidence = _evidence(tmp_path)
    revision = _revision("exp-000001", claim="反复失去基线的提案")
    proposal = _proposal(
        task_id="task-m",
        claim=Claim(
            text="反复失去基线的提案",
            kind="positive",
            scope="same_net_overlapping_metal",
        ),
    )
    decision = review_claims(proposal, evidence, None)
    request = _request(
        proposal, evidence, revision, binding.genesis_commit_id, event_id="event-moving"
    )
    policy = CoordinatorPolicy(max_rebases=2, retry_budget_ms=60000)

    settlement = coordinate(racing, request, decision, policy)

    assert settlement.status == "DEFERRED"
    assert settlement.commit_id is None
    assert settlement.snapshot_id is None
    assert settlement.replayed is False
    assert "budget" in settlement.reason
    expected_digest = sha256(revision_to_bytes(revision)).hexdigest()
    assert settlement.candidate_digest == expected_digest
    audit = AuditLog(root)
    records = audit.for_event("event-moving")
    assert len(records) >= 2
    assert all(record.status == "DEFERRED" for record in records)
    assert all(record.candidate_digest == expected_digest for record in records)
    assert all(record.reason for record in records)
    assert len({record.attempt for record in records}) == len(records)
    base_store = ObjectStore(root)
    chain = read_history(base_store, read_pointer(base_store))
    assert all(commit.event_id != "event-moving" for commit in chain.commits)
    assert lookup_event(chain, audit, request.identity).outcome == "RETRYABLE"


def test_conflict_registers_pause(tmp_path: Path) -> None:
    _, binding, store = _library(tmp_path)
    positive = _evidence(tmp_path, evidence_id="evidence-00001")
    negative = _evidence(
        tmp_path,
        evidence_id="evidence-00002",
        outcome="failed",
        hard_status="REJECTED",
    )
    combined = EvidenceReview(
        facts=positive.facts + negative.facts,
        problems=(),
        publishable=True,
    )
    first = _publish(
        store,
        positive,
        "exp-000001",
        "同网重叠多贡献者时先核对有效边",
        parent=binding.genesis_commit_id,
        event_id="event-first",
        task_id="task-1",
        min_gap=4,
    )
    assert first.status == "PUBLISHED"
    revision = _revision(
        "exp-000002",
        evidence_id="evidence-00002",
        claim="在相同动作和区间内本次尝试失败",
        min_gap=4,
    )
    proposal = _proposal(
        task_id="task-2",
        claim=Claim(
            text="在相同动作和区间内本次尝试失败",
            kind="negative",
            scope="same_net_overlapping_metal",
        ),
        evidence_id="evidence-00002",
    )
    decision = review_claims(proposal, combined, None)
    assert decision.outcome == "publish"
    stale_base = binding.genesis_commit_id
    request = _request(
        proposal,
        combined,
        revision,
        stale_base,
        event_id="event-conflict",
    )

    settlement = coordinate(
        store,
        request,
        decision,
        CoordinatorPolicy(max_rebases=2, retry_budget_ms=5000),
    )

    assert settlement.status == "CONFLICT"
    pointer = read_pointer(store)
    snapshot = verify_snapshot(
        store, SnapshotRef(pointer.snapshot_id, pointer.sha256), _registry()
    )
    assert [entry.experience_id for entry in snapshot.entries] == ["exp-000001"]
    paused = snapshot.entries[0].value
    assert paused.status == "pending"
    assert paused.revision == 2
    assert paused.previous_revision == 1
    view = export_view(
        snapshot,
        ViewPolicy(kind="text", permitted_statuses=("recommended",)),
        combined,
    )
    assert view.entries == ()
    assert [item.experience_id for item in view.excluded] == ["exp-000001"]
    records = AuditLog(store.root).for_event("event-conflict")
    assert any(record.status == "CONFLICT" for record in records)
