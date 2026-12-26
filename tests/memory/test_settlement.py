"""L99: settle one textual experience and replay it offline."""

import json
import pickle
import subprocess
import sys
import textwrap
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from rsi_eda.memory.binding import Binding, BindingRequest, bind
from rsi_eda.memory.coordinator import CoordinatorPolicy
from rsi_eda.memory.eligibility import LearningPermit
from rsi_eda.memory.evidence import (
    ArtifactRef,
    EvidenceArchive,
    EvidenceProblem,
    EvidenceRecord,
    EvidenceReview,
    resolve_evidence,
)
from rsi_eda.memory.genesis import initialize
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
from rsi_eda.memory.match import Contributor, LocalFacts, Target
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.request import canonical_bytes
from rsi_eda.memory.retrieval import retrieve
from rsi_eda.memory.revision import (
    FactRegistry,
    FactSpec,
    Revision,
    validate_revision,
)
from rsi_eda.memory.settlement import (
    ReplayContext,
    SettlementPolicy,
    SettlementProposal,
    replay_settlement,
    settle_one,
)
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot
from rsi_eda.memory.view import FrozenView, ViewPolicy, export_view
from rsi_eda.memory.writer import WriterPolicy

PUBLISHER = "runtime-publisher"
WRITER = WriterPolicy(registered=(PUBLISHER,), lock_timeout_ms=100)
COORDINATOR = CoordinatorPolicy(max_rebases=2, retry_budget_ms=60000)


def _registry() -> FactRegistry:
    return FactRegistry(
        facts={
            "gap_dbu": FactSpec(
                fact="gap_dbu",
                value_type="int",
                unit="dbu",
                operators=("eq", "gte", "lte"),
                source="measure",
                scope="interval",
            ),
            "overlapping_source_count_on_interval": FactSpec(
                fact="overlapping_source_count_on_interval",
                value_type="int",
                unit="count",
                operators=("eq", "gte"),
                source="measure",
                scope="interval",
            ),
            "proposed_edit_side_is_editable": FactSpec(
                fact="proposed_edit_side_is_editable",
                value_type="bool",
                unit="bool",
                operators=("eq",),
                source="permission",
                scope="target",
            ),
        },
        rule_bundles=frozenset({"asap7-config-a"}),
    )


def _revision(
    *,
    revision: int = 1,
    previous: int | None = None,
    min_gap: int = 4,
    evidence_refs: tuple[str, ...] = ("evidence-00001",),
    claim: str = "同网重叠多贡献者时先核对有效边",
) -> Revision:
    entry: dict[str, object] = {
        "format_version": 1,
        "experience_id": "exp-000001",
        "revision": revision,
        "previous_revision": previous,
        "status": "recommended",
        "match": {
            "rule_bundle": "asap7-config-a",
            "physical_relation": "spacing",
            "topology": "same_net_overlapping_metal",
            "required_observations": [
                {"fact": "gap_dbu", "operator": "gte", "value": min_gap, "unit": "dbu"},
                {
                    "fact": "overlapping_source_count_on_interval",
                    "operator": "gte",
                    "value": 2,
                    "unit": "count",
                },
                {
                    "fact": "proposed_edit_side_is_editable",
                    "operator": "eq",
                    "value": True,
                    "unit": "bool",
                },
            ],
        },
        "guidance": {
            "claim": claim,
            "procedure": ["查询有效边及其贡献图形", "预演后复测同一区间"],
            "recheck": ["目标间距", "通孔覆盖", "要求保持的连接"],
        },
        "skill_refs": [],
        "evidence_refs": list(evidence_refs),
        "change_reason": "新增经验" if revision == 1 else "收窄适用范围",
    }
    return validate_revision(entry, _registry())


def _seal(
    tmp_path: Path,
    evidence_id: str,
    *,
    task_id: str,
    origin: str = "wide",
    split: str = "development",
    formal: bool = True,
    sealed: bool = True,
) -> EvidenceArchive:
    archive = EvidenceArchive(tmp_path / "archive")
    source = f"input {evidence_id}".encode()
    candidate = f"candidate {evidence_id}".encode()
    report = f"formal report {evidence_id}".encode()
    artifacts = {
        "input.bin": source,
        "candidate.bin": candidate,
        "report.bin": report,
    }
    record = EvidenceRecord(
        evidence_id=evidence_id,
        run_id=f"run-{task_id}",
        task_id=task_id,
        revision=1,
        attempt_id=1,
        origin=origin,
        split=split,
        formal=formal,
        sealed=sealed,
        input=ArtifactRef(path="input.bin", sha256=sha256(source).hexdigest()),
        candidate=ArtifactRef(
            path="candidate.bin", sha256=sha256(candidate).hexdigest()
        ),
        report=ArtifactRef(path="report.bin", sha256=sha256(report).hexdigest()),
        rule_bundle="asap7-config-a",
        action="translate_x",
        interval=(3, 11),
        unit="dbu",
        hard_status="PASSED",
        outcome="succeeded",
    )
    archive.seal(record, artifacts)
    return archive


def _sealed_task(
    task_id: str,
    evidence_id: str,
    *,
    origin: str = "wide",
    split: str = "development",
) -> SealedTask:
    return SealedTask(
        task_id=task_id,
        run_id=f"run-{task_id}",
        revision=1,
        origin=origin,
        split=split,
        sealed=True,
        terminal="succeeded",
        inputs=("input:gap_dbu=4",),
        actions=("action:translate_x",),
        evidence=(evidence_id,),
        scope="same_net_overlapping_metal",
        prohibitions=("禁止整对象删除",),
        recheck=("目标间距",),
    )


def _permits(*task_ids: str) -> tuple[LearningPermit, ...]:
    permits: list[LearningPermit] = [
        LearningPermit(
            seal_id=task_id, purposes=("learn", "dispute"), async_transfer=True
        )
        for task_id in task_ids
    ]
    for suffix in ("00001", "00002", "00009"):
        permits.append(
            LearningPermit(seal_id=f"evidence-{suffix}", purposes=("learn",))
        )
    return tuple(permits)


def _propose(
    task: SealedTask,
    *,
    operation: Operation = "add",
    claim_text: str = "同网重叠多贡献者时先核对有效边",
) -> Proposal:
    learn_binding = LearnBinding(
        task_id=task.task_id,
        revision=task.revision,
        origin=task.origin,
        split=task.split,
        view_id="view-0001",
        view=("view:rule-bundle:asap7-config-a",),
    )

    def recorded(context: LearnContext) -> ProposerDecision:
        return ProposerDecision(
            operation=operation,
            reason="按封存证据提案",
            citations=task.evidence,
            claims=(
                Claim(
                    text=claim_text,
                    kind="positive",
                    scope="same_net_overlapping_metal",
                ),
            ),
        )

    return propose(learn_binding, task, recorded, 1)


def _target() -> Target:
    return Target(
        parent_digest="p" * 64,
        report_digest="r" * 64,
        revision=3,
        marker_role="target",
        interval=(0, 18),
        rule_id="M2.S.1",
    )


def _facts(gap: int) -> LocalFacts:
    return LocalFacts(
        revision=3,
        parent_digest="p" * 64,
        report_digest="r" * 64,
        rule_bundle="asap7-config-a",
        rule_id="M2.S.1",
        dbu=1000,
        registered_dbu={"asap7-config-a": 1000},
        compatible_bundles=frozenset({"asap7-config-a"}),
        source_permitted=True,
        physical_relation="spacing",
        topology="same_net_overlapping_metal",
        target_net="net-a",
        contributors=(
            Contributor("net-a", (0, 18)),
            Contributor("net-a", (10, 18)),
            Contributor("net-b", (0, 18)),
        ),
        protected=False,
        remote_protected=False,
        placements_modifiable=True,
        values={"gap_dbu": gap, "proposed_edit_side_is_editable": True},
        context="hierarchical_block",
    )


def _policy(
    archive: EvidenceArchive, permits: tuple[LearningPermit, ...]
) -> SettlementPolicy:
    return SettlementPolicy(
        publisher=PUBLISHER,
        writer=WRITER,
        coordinator=COORDINATOR,
        registry=_registry(),
        archive=archive,
        permits=permits,
    )


def _bind_view(
    root: Path,
    store: ObjectStore,
    view: FrozenView,
    *,
    commit_id: str,
    snapshot_ref: SnapshotRef,
) -> Binding:
    payload = canonical_bytes(view)
    directory = root / "views"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{view.view_id}.json").write_bytes(payload)
    request = BindingRequest(
        mode="evaluation",
        registry=_registry(),
        retrieval_strategy="rank-v1",
        snapshot_ref=snapshot_ref,
        expected_commit=commit_id,
        view_id=view.view_id,
        view_sha256=sha256(payload).hexdigest(),
    )
    binding = bind(request, store, None)
    assert binding.status == "LOADED"
    return binding


def _empty_binding(
    root: Path, store: ObjectStore, genesis_commit: str, snapshot: SnapshotRef
) -> Binding:
    snapshot_obj = verify_snapshot(store, snapshot, _registry())
    view = export_view(
        snapshot_obj,
        ViewPolicy(kind="empty"),
        EvidenceReview(facts=(), problems=(), publishable=False),
    )
    return _bind_view(root, store, view, commit_id=genesis_commit, snapshot_ref=snapshot)


def _current_binding(
    root: Path,
    store: ObjectStore,
    archive: EvidenceArchive,
    permits: tuple[LearningPermit, ...],
    refs: tuple[str, ...],
) -> Binding:
    pointer = read_pointer(store)
    snapshot_ref = SnapshotRef(pointer.snapshot_id, pointer.sha256)
    snapshot_obj = verify_snapshot(store, snapshot_ref, _registry())
    review = resolve_evidence(refs, archive, permits)
    view = export_view(
        snapshot_obj,
        ViewPolicy(kind="text", permitted_statuses=("recommended",)),
        review,
    )
    return _bind_view(
        root,
        store,
        view,
        commit_id=pointer.commit_id,
        snapshot_ref=snapshot_ref,
    )


def _world(
    tmp_path: Path,
) -> tuple[
    Path,
    ObjectStore,
    EvidenceArchive,
    tuple[LearningPermit, ...],
    SettlementPolicy,
    Binding,
]:
    root = tmp_path / "memory"
    genesis = initialize(root, PUBLISHER, _registry())
    store = ObjectStore(root)
    _seal(tmp_path, "evidence-00001", task_id="task-1")
    _seal(tmp_path, "evidence-00002", task_id="task-2")
    archive = EvidenceArchive(tmp_path / "archive")
    permits = _permits("task-1", "task-2")
    policy = _policy(archive, permits)
    binding = _empty_binding(
        root,
        store,
        genesis.genesis_commit_id,
        SnapshotRef(genesis.snapshot_id, genesis.snapshot_sha256),
    )
    return root, store, archive, permits, policy, binding


def test_ordered_text_loop(tmp_path: Path) -> None:
    root, store, archive, permits, policy, binding0 = _world(tmp_path)

    task1 = _sealed_task("task-1", "evidence-00001")
    proposal1 = _propose(task1)
    assert proposal1.admitted is True
    revision1 = _revision()
    settlement1 = settle_one(
        binding0, task1, SettlementProposal(proposal1, revision1), store, policy
    )

    assert settlement1.status == "PUBLISHED"
    assert settlement1.replayed is False
    commit1 = settlement1.commit_id
    assert commit1 is not None

    binding1 = _current_binding(
        root, store, archive, permits, ("evidence-00001",)
    )
    assert [entry.experience_id for entry in binding1.entries] == ["exp-000001"]
    assert binding1.entries[0].revision == 1

    task2 = _sealed_task("task-2", "evidence-00002")
    proposal2 = _propose(
        task2, operation="refine", claim_text="收窄到更大间距的场景"
    )
    assert proposal2.admitted is True
    revision2 = _revision(
        revision=2,
        previous=1,
        min_gap=8,
        evidence_refs=("evidence-00002",),
        claim="收窄到更大间距的场景",
    )
    settlement2 = settle_one(
        binding1, task2, SettlementProposal(proposal2, revision2), store, policy
    )

    assert settlement2.status == "PUBLISHED"
    commit2 = settlement2.commit_id
    assert commit2 is not None and commit2 != commit1

    old_hit = retrieve(binding1, _target(), _facts(4), budget=5)
    assert old_hit.status == "hit"
    assert old_hit.suggestions[0].revision == 1
    assert old_hit.suggestions[0].claim == "同网重叠多贡献者时先核对有效边"

    binding2 = _current_binding(
        root, store, archive, permits, ("evidence-00002",)
    )
    assert binding2.entries[0].revision == 2
    narrowed = retrieve(binding2, _target(), _facts(4), budget=5)
    assert narrowed.status == "miss"
    assert narrowed.suggestions == ()
    assert narrowed.rejections[0].experience_id == "exp-000001"
    assert "condition not met: gap_dbu" in narrowed.rejections[0].reasons
    new_hit = retrieve(binding2, _target(), _facts(8), budget=5)
    assert new_hit.status == "hit"
    assert new_hit.suggestions[0].revision == 2

    chain_before = read_history(store, read_pointer(store))
    snapshots_before = len(list((root / "snapshots").glob("*.json")))
    commits_before = len(list((root / "commits").glob("*.json")))
    fresh = ObjectStore(root)
    payload = tmp_path / "resend.pkl"
    payload.write_bytes(
        pickle.dumps(
            (
                binding0,
                task1,
                SettlementProposal(proposal1, revision1),
                policy,
                str(root),
            )
        )
    )
    result_file = tmp_path / "resend.json"
    script = textwrap.dedent(
        """
        import json
        import pickle
        import sys
        from pathlib import Path

        from rsi_eda.memory.objects import ObjectStore
        from rsi_eda.memory.settlement import settle_one

        with open(sys.argv[1], "rb") as handle:
            binding, task, proposal, policy, root = pickle.load(handle)
        result = settle_one(binding, task, proposal, ObjectStore(Path(root)), policy)
        with open(sys.argv[2], "w") as handle:
            json.dump(
                {
                    "status": result.status,
                    "replayed": result.replayed,
                    "commit_id": result.commit_id,
                    "event_id": result.event_id,
                },
                handle,
            )
        """
    )
    subprocess.run(
        [sys.executable, "-c", script, str(payload), str(result_file)],
        check=True,
    )
    resent1 = json.loads(result_file.read_text())
    assert resent1["status"] == "PUBLISHED"
    assert resent1["replayed"] is True
    assert resent1["commit_id"] == settlement1.commit_id
    assert resent1["event_id"] == settlement1.event_id
    resent2 = settle_one(
        binding1, task2, SettlementProposal(proposal2, revision2), fresh, policy
    )
    assert resent2.status == "PUBLISHED"
    assert resent2.replayed is True
    assert resent2.commit_id == settlement2.commit_id
    chain_after = read_history(fresh, read_pointer(fresh))
    assert len(chain_after.commits) == len(chain_before.commits) == 3
    assert len(list((root / "commits").glob("*.json"))) == commits_before
    assert len(list((root / "snapshots").glob("*.json"))) == snapshots_before

    context = ReplayContext(
        archive=archive, permits=permits, registry=_registry(), protocol=None
    )
    report1 = replay_settlement(store, settlement1.event_id, context)
    report2 = replay_settlement(store, settlement2.event_id, context)
    assert report1.ok is True
    assert report1.first_mismatch == ""
    assert report1.checked == (
        "source",
        "evidence",
        "protocol",
        "g3",
        "revision",
        "request",
    )
    assert report2.ok is True
    assert report2 == replay_settlement(store, settlement2.event_id, context)

    (tmp_path / "cross").mkdir()
    c_root, c_store, _, _, c_policy, c_binding = _world(tmp_path / "cross")
    foreign_task = _sealed_task("task-1", "evidence-00002")
    foreign_proposal = _propose(foreign_task)
    foreign_revision = _revision(evidence_refs=("evidence-00002",))
    commits_before = len(list((c_root / "commits").glob("*.json")))
    foreign = settle_one(
        c_binding,
        foreign_task,
        SettlementProposal(foreign_proposal, foreign_revision),
        c_store,
        c_policy,
    )
    assert foreign.status == "REJECTED"
    assert "bound" in foreign.reason or "task" in foreign.reason
    assert len(list((c_root / "commits").glob("*.json"))) == commits_before


@pytest.mark.parametrize(
    ("origin", "operation"),
    [
        ("evaluation", "add"),
        ("evaluation", "dispute"),
        ("acceptance", "add"),
        ("acceptance", "dispute"),
    ],
)
def test_blocked_feedback(
    tmp_path: Path, origin: str, operation: Operation
) -> None:
    root = tmp_path / "memory"
    genesis = initialize(root, PUBLISHER, _registry())
    store = ObjectStore(root)
    _seal(tmp_path, "evidence-00001", task_id="task-x", origin=origin, split=origin)
    archive = EvidenceArchive(tmp_path / "archive")
    permits = _permits("task-x")
    policy = _policy(archive, permits)
    binding = _empty_binding(
        root,
        store,
        genesis.genesis_commit_id,
        SnapshotRef(genesis.snapshot_id, genesis.snapshot_sha256),
    )
    task = _sealed_task("task-x", "evidence-00001", origin=origin, split=origin)

    calls = 0

    def recorded(context: LearnContext) -> ProposerDecision:
        nonlocal calls
        calls += 1
        return ProposerDecision(
            operation=operation,
            reason="试图回流",
            citations=("evidence-00001",),
            claims=(Claim(text="评测结论", kind="positive"),),
        )

    learn_binding = LearnBinding(
        task_id=task.task_id,
        revision=task.revision,
        origin=task.origin,
        split=task.split,
        view_id="view-0001",
        view=("view:rule-bundle:asap7-config-a",),
    )
    blocked = propose(learn_binding, task, recorded, 1)
    assert blocked.admitted is False
    assert blocked.calls == 0
    assert calls == 0
    assert "flow back" in blocked.reason

    hand = Proposal(
        admitted=True,
        operation=operation,
        reason="手工放行的评测提案",
        task_id="task-x",
        run_id="run-task-x",
        revision=1,
        scope="same_net_overlapping_metal",
        prohibitions=(),
        recheck=("目标间距",),
        citations=("evidence-00001",),
        claims=(Claim(text="评测结论", kind="positive"),),
        calls=1,
        budget=1,
        view_id="view-0001",
    )
    revision = _revision() if operation == "add" else None
    commits_before = len(list((root / "commits").glob("*.json")))
    snapshots_before = len(list((root / "snapshots").glob("*.json")))
    views_before = sorted(path.name for path in (root / "views").glob("*"))
    pointer_before = read_pointer(store)

    settlement = settle_one(
        binding, task, SettlementProposal(hand, revision), store, policy
    )

    assert settlement.status == "DENIED"
    assert "flow back" in settlement.reason
    assert read_pointer(store) == pointer_before
    assert len(list((root / "commits").glob("*.json"))) == commits_before
    assert len(list((root / "snapshots").glob("*.json"))) == snapshots_before
    assert sorted(path.name for path in (root / "views").glob("*")) == views_before
    assert not (root / "experiences").exists()
    assert not (root / "audit").exists()


def test_tampered_fixture_replay(tmp_path: Path) -> None:
    root, store, archive, permits, policy, binding0 = _world(tmp_path)
    task = _sealed_task("task-1", "evidence-00001")
    proposal = _propose(task)
    revision = _revision()
    settlement = settle_one(
        binding0, task, SettlementProposal(proposal, revision), store, policy
    )
    assert settlement.status == "PUBLISHED"
    context = ReplayContext(
        archive=archive, permits=permits, registry=_registry(), protocol=None
    )
    assert replay_settlement(store, settlement.event_id, context).ok is True

    record = archive.load_record("evidence-00001")
    assert record is not None
    assert record.report is not None
    input_bytes = archive.read_artifact(record, record.input)
    candidate_bytes = archive.read_artifact(record, record.candidate)
    assert input_bytes is not None and candidate_bytes is not None
    alternate_bytes = b"alternate self-consistent report"
    forged_record = replace(
        record,
        report=ArtifactRef(
            path=record.report.path,
            sha256=sha256(alternate_bytes).hexdigest(),
        ),
    )
    alternate = EvidenceArchive(tmp_path / "alternate")
    alternate.seal(
        forged_record,
        {
            record.input.path: input_bytes,
            record.candidate.path: candidate_bytes,
            record.report.path: alternate_bytes,
        },
    )
    alternate_context = ReplayContext(
        archive=alternate, permits=permits, registry=_registry(), protocol=None
    )
    forged = replay_settlement(store, settlement.event_id, alternate_context)
    assert forged.ok is False
    assert forged.first_mismatch.startswith("evidence")
    assert "evidence-00001" in forged.first_mismatch

    report_path = archive.root / "evidence-00001" / "report.bin"
    report_path.write_bytes(b"tampered report bytes")

    report = replay_settlement(store, settlement.event_id, context)

    assert report.ok is False
    assert report.first_mismatch.startswith("evidence evidence-00001")
    assert "digest_mismatch" in report.first_mismatch
    assert "report" in report.first_mismatch
    assert report.checked == ("source", "evidence")
    assert EvidenceProblem(
        "evidence-00001", "digest_mismatch", "report sha256 mismatch"
    ).detail in report.first_mismatch

    missing = replay_settlement(store, "settle-missing", context)
    assert missing.ok is False
    assert "missing" in missing.first_mismatch

    record_path = root / "audit" / "settlements" / f"{settlement.event_id}.json"
    record_path.write_bytes(b"{not json")
    corrupt = replay_settlement(store, settlement.event_id, context)
    assert corrupt.ok is False
    assert "JSON" in corrupt.first_mismatch


def test_unbound_proposal_rejected(tmp_path: Path) -> None:
    root, store, archive, permits, policy, binding0 = _world(tmp_path)
    task = _sealed_task("task-1", "evidence-00001")
    revision = _revision()
    hand = Proposal(
        admitted=True,
        operation="add",
        reason="越界提案",
        task_id="task-2",
        run_id="run-task-2",
        revision=1,
        scope="same_net_overlapping_metal",
        prohibitions=(),
        recheck=("目标间距",),
        citations=("evidence-00009",),
        claims=(Claim(text="越界经验", kind="positive"),),
        calls=1,
        budget=1,
        view_id="view-0001",
    )
    commits_before = len(list((root / "commits").glob("*.json")))

    rejected = settle_one(
        binding0, task, SettlementProposal(hand, revision), store, policy
    )
    assert rejected.status == "REJECTED"
    assert "bound" in rejected.reason or "cites" in rejected.reason
    assert len(list((root / "commits").glob("*.json"))) == commits_before

    unsealed_task = SealedTask(
        task_id="task-1",
        run_id="run-task-1",
        revision=1,
        origin="wide",
        split="development",
        sealed=True,
        terminal=None,
        inputs=("input:gap_dbu=4",),
        actions=("action:translate_x",),
        evidence=("evidence-00001",),
        scope="same_net_overlapping_metal",
        prohibitions=("禁止整对象删除",),
        recheck=("目标间距",),
    )
    proposal = _propose(task)
    unsealed = settle_one(
        binding0,
        unsealed_task,
        SettlementProposal(proposal, revision),
        store,
        policy,
    )
    assert unsealed.status == "REJECTED"
    assert "terminal" in unsealed.reason
