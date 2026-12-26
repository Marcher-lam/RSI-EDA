"""L16: recover interrupted requests along the effective commit chain."""

import json
import pickle
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from rsi_eda.memory.commit import CommitRequest, Settlement, commit_decision
from rsi_eda.memory.evidence import EvidenceFact, EvidenceReview
from rsi_eda.memory.g3 import G3Decision, review_claims
from rsi_eda.memory.genesis import Binding, initialize
from rsi_eda.memory.history import read_history, read_pointer
from rsi_eda.memory.learn import (
    Claim,
    LearnBinding,
    LearnContext,
    ProposerDecision,
    Proposal,
    SealedTask,
    propose,
)
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.recovery import Recovery, recover_event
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
from rsi_eda.memory.writer import WriterPolicy

PUBLISHER = "runtime-publisher"
POLICY = WriterPolicy(registered=(PUBLISHER,), lock_timeout_ms=100)

CRASH_BEFORE_POINTER = """
import os, pickle, sys
import rsi_eda.memory.commit as commit_mod

def crash(lease, expected, prepared):
    os._exit(17)

commit_mod.activate = crash
with open(sys.argv[1], "rb") as stream:
    payload = pickle.load(stream)
commit_mod.commit_decision(
    payload["store"], payload["request"], payload["expected"], payload["decision"]
)
os._exit(0)
"""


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
    claim: str,
    evidence_id: str = "evidence-00001",
) -> Revision:
    entry: dict[str, object] = {
        "format_version": 1,
        "experience_id": experience_id,
        "revision": 1,
        "previous_revision": None,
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


def _review(evidence_id: str = "evidence-00001") -> EvidenceReview:
    fact = EvidenceFact(
        evidence_id=evidence_id,
        run_id="run-9",
        task_id="task-7",
        revision=1,
        attempt_id=1,
        outcome="succeeded",
        hard_status="PASSED",
        action="translate_x",
        interval=(3, 11),
        unit="dbu",
        rule_bundle="asap7-config-a",
    )
    return EvidenceReview(facts=(fact,), problems=(), publishable=True)


def _proposal(
    *,
    task_id: str = "task-1",
    claim_text: str = "经验命题",
    evidence_id: str = "evidence-00001",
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
        scope="same_net_overlapping_metal",
        prohibitions=("禁止整对象删除",),
        recheck=("目标间距",),
    )

    def recorded(context: LearnContext) -> ProposerDecision:
        return ProposerDecision(
            operation="add",
            reason="审核通过的新增经验",
            citations=(evidence_id,),
            claims=(
                Claim(
                    text=claim_text,
                    kind="positive",
                    scope="same_net_overlapping_metal",
                ),
            ),
        )

    return propose(binding, task, recorded, 1)


def _bundle(
    root: Path,
    binding: Binding,
    *,
    event_id: str = "event-0001",
    experience_id: str = "exp-000001",
    claim: str = "第一条经验命题",
) -> dict[str, object]:
    registry = _registry()
    review = _review()
    proposal = _proposal(claim_text=claim)
    revision = _revision(experience_id, claim=claim)
    decision = review_claims(proposal, review, None)
    identity = identify_request(event_id, proposal, binding.genesis_commit_id, review)
    request = CommitRequest(
        identity=identity,
        publisher=PUBLISHER,
        policy=POLICY,
        registry=registry,
        proposal=proposal,
        evidence=review,
        revision=revision,
        candidate_digest=sha256(revision_to_bytes(revision)).hexdigest(),
        attempt=1,
    )
    return {
        "store": ObjectStore(root),
        "request": request,
        "expected": binding.genesis_commit_id,
        "decision": decision,
    }


def _run_script(script: str, payload: dict[str, object], tmp_path: Path) -> int:
    path = tmp_path / "bundle.pkl"
    path.write_bytes(pickle.dumps(payload))
    proc = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        capture_output=True,
        text=True,
    )
    return proc.returncode


def _commit_bundle(bundle: dict[str, object]) -> Settlement:
    store = bundle["store"]
    request = bundle["request"]
    expected = bundle["expected"]
    decision = bundle["decision"]
    assert isinstance(store, ObjectStore)
    assert isinstance(request, CommitRequest)
    assert isinstance(decision, G3Decision)
    assert expected is None or isinstance(expected, str)
    return commit_decision(store, request, expected, decision)


def test_before_pointer(tmp_path: Path) -> None:
    root = tmp_path / "memory"
    binding = initialize(root, PUBLISHER, _registry())
    bundle = _bundle(root, binding)
    request = bundle["request"]
    assert isinstance(request, CommitRequest)
    registry = _registry()

    code = _run_script(CRASH_BEFORE_POINTER, bundle, tmp_path)
    assert code == 17

    store = ObjectStore(root)
    pointer = read_pointer(store)
    assert pointer.commit_id == binding.genesis_commit_id
    chain = read_history(store, pointer)
    assert len(chain.commits) == 1
    old_snapshot = verify_snapshot(
        store, SnapshotRef(pointer.snapshot_id, pointer.sha256), registry
    )
    assert old_snapshot.entries == ()
    commit_files = sorted((root / "commits").glob("*.json"))
    assert len(commit_files) == 2
    orphans = [path for path in commit_files if path.stem != binding.genesis_commit_id]
    assert len(orphans) == 1
    orphan_path = orphans[0]
    orphan_bytes = orphan_path.read_bytes()
    assert (root / "experiences" / "exp-000001" / "rev-1.json").is_file()
    assert len(list((root / "snapshots").glob("*.json"))) == 2

    recovery = recover_event(store, request.identity, PUBLISHER)

    assert isinstance(recovery, Recovery)
    assert recovery.outcome == "UNPUBLISHED"
    assert recovery.published is False
    assert recovery.commit_id is None
    assert recovery.current_commit == binding.genesis_commit_id
    assert recovery.reason != ""
    pointer = read_pointer(store)
    assert pointer.commit_id == binding.genesis_commit_id
    assert (
        verify_snapshot(
            store, SnapshotRef(pointer.snapshot_id, pointer.sha256), registry
        ).entries
        == ()
    )

    followup = _bundle(
        root,
        binding,
        event_id="event-0009",
        experience_id="exp-000002",
        claim="第二条经验命题",
    )
    settlement = _commit_bundle(followup)
    assert settlement.status == "PUBLISHED"
    assert orphan_path.read_bytes() == orphan_bytes
    new_pointer = read_pointer(store)
    new_chain = read_history(store, new_pointer)
    assert len(new_chain.commits) == 2
    assert all(commit.commit_id != orphan_path.stem for commit in new_chain.commits)


AFTER_POINTER = """
import os, pickle, sys
import rsi_eda.memory.commit as commit_mod

with open(sys.argv[1], "rb") as stream:
    payload = pickle.load(stream)
commit_mod.commit_decision(
    payload["store"], payload["request"], payload["expected"], payload["decision"]
)
os._exit(0)
"""


def test_after_pointer(tmp_path: Path) -> None:
    root = tmp_path / "memory"
    binding = initialize(root, PUBLISHER, _registry())
    bundle = _bundle(root, binding)
    request = bundle["request"]
    assert isinstance(request, CommitRequest)

    code = _run_script(AFTER_POINTER, bundle, tmp_path)
    assert code == 0
    store = ObjectStore(root)
    pointer = read_pointer(store)
    chain = read_history(store, pointer)
    assert len(chain.commits) == 2
    committed = chain.head
    assert committed.operation == "publish"
    assert committed.event_id == "event-0001"

    recovery = recover_event(store, request.identity, PUBLISHER)

    assert recovery.outcome == "SETTLED"
    assert recovery.published is True
    assert recovery.commit_id == committed.commit_id
    assert recovery.snapshot_id == committed.snapshot_id
    assert recovery.operation == "publish"
    assert recovery.current_commit == committed.commit_id
    assert recovery.reason == committed.reason

    registry = _registry()
    target = SnapshotRef(binding.snapshot_id, binding.snapshot_sha256)
    rb_identity = RequestIdentity(
        event_id="event-0008",
        request_digest="8" * 64,
        original_base=committed.commit_id,
    )
    rb_policy = RollbackPolicy(publisher=PUBLISHER, writer=POLICY, registry=registry)
    rolled = rollback(store, rb_identity, target, rb_policy)
    assert rolled.status == "ROLLED_BACK"
    assert rolled.commit_id is not None
    assert read_pointer(store).commit_id == rolled.commit_id

    after_rollback = recover_event(store, request.identity, PUBLISHER)
    assert after_rollback.outcome == "SETTLED"
    assert after_rollback.published is True
    assert after_rollback.commit_id == committed.commit_id
    assert after_rollback.operation == "publish"

    resent = _commit_bundle(bundle)
    assert resent.status == "PUBLISHED"
    assert resent.replayed is True
    assert resent.commit_id == committed.commit_id
    assert len(read_history(store, read_pointer(store)).commits) == 3
    assert read_pointer(store).commit_id == rolled.commit_id

    broken_root = tmp_path / "broken"
    broken_binding = initialize(broken_root, PUBLISHER, _registry())
    broken_store = ObjectStore(broken_root)
    genesis_path = broken_root / "commits" / f"{broken_binding.genesis_commit_id}.json"
    genesis_path.unlink()
    pointer_bytes_before = (broken_root / "current.json").read_bytes()
    broken_recovery = recover_event(
        broken_store,
        RequestIdentity(
            event_id="event-0007",
            request_digest="7" * 64,
            original_base=broken_binding.genesis_commit_id,
        ),
        PUBLISHER,
    )
    assert broken_recovery.outcome == "NEEDS_ATTENTION"
    assert broken_recovery.published is False
    assert broken_recovery.commit_id is None
    assert broken_recovery.current_commit is None
    assert "storage" in broken_recovery.reason
    assert (broken_root / "current.json").read_bytes() == pointer_bytes_before
    assert list((broken_root / "commits").glob("*.json")) == []

    tamper_root = tmp_path / "tampered"
    tamper_binding = initialize(tamper_root, PUBLISHER, _registry())
    tamper_store = ObjectStore(tamper_root)
    tamper_bundle = _bundle(
        tamper_root, tamper_binding, event_id="event-0006", claim="篡改链"
    )
    assert _commit_bundle(tamper_bundle).status == "PUBLISHED"
    tamper_pointer = read_pointer(tamper_store)
    head_path = tamper_root / "commits" / f"{tamper_pointer.commit_id}.json"
    raw = json.loads(head_path.read_bytes())
    raw["parent_commit_id"] = None
    head_path.write_text(json.dumps(raw))
    pointer_bytes_before = (tamper_root / "current.json").read_bytes()
    commits_before = sorted(path.name for path in (tamper_root / "commits").glob("*.json"))
    tamper_request = tamper_bundle["request"]
    assert isinstance(tamper_request, CommitRequest)
    tamper_recovery = recover_event(tamper_store, tamper_request.identity, PUBLISHER)
    assert tamper_recovery.outcome == "NEEDS_ATTENTION"
    assert tamper_recovery.published is False
    assert tamper_recovery.commit_id is None
    assert tamper_recovery.current_commit is None
    assert "storage" in tamper_recovery.reason
    assert (tamper_root / "current.json").read_bytes() == pointer_bytes_before
    assert sorted(path.name for path in (tamper_root / "commits").glob("*.json")) == commits_before
