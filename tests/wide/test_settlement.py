from dataclasses import replace
from pathlib import Path

from rsi_eda.memory.binding import BindingRequest
from rsi_eda.memory.coordinator import CoordinatorPolicy
from rsi_eda.memory.eligibility import LearningPermit
from rsi_eda.memory.evidence import EvidenceArchive
from rsi_eda.memory.genesis import initialize
from rsi_eda.memory.history import read_pointer
from rsi_eda.memory.learn import LearnContext, ProposerDecision
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.revision import FactRegistry
from rsi_eda.memory.settlement import SettlementPolicy
from rsi_eda.memory.snapshot import SnapshotRef
from rsi_eda.memory.writer import WriterPolicy
from rsi_eda.wide import settlement
from rsi_eda.wide.allocation import BatchPlan
from rsi_eda.wide.workers import TaskArchive
from .test_admission import cases
from .test_coverage import archived, stage


def world(root: Path, seen: list[LearnContext]) -> tuple[BatchPlan, tuple[TaskArchive, ...], settlement.Publisher]:
    plan, _, _ = cases(root)
    facts = FactRegistry({}, frozenset())
    genesis = initialize(root / "store", "publisher", facts)
    request = BindingRequest("repair", facts, expected_commit=genesis.genesis_commit_id,
                             snapshot_ref=SnapshotRef(genesis.snapshot_id, genesis.snapshot_sha256))
    plan = replace(plan, previous=replace(plan.previous, commit=genesis.genesis_commit_id,
                                         snapshot_digest=genesis.snapshot_sha256))
    ids = [s.seed.task_id for s in plan.selected]
    permits = tuple(LearningPermit(t, ("learn",), True) for t in ids)
    policy = SettlementPolicy("publisher", WriterPolicy(("publisher",), 0), CoordinatorPolicy(),
                              facts, EvidenceArchive(root / "proofs"), permits)

    def decide(context: LearnContext) -> ProposerDecision:
        seen.append(context)
        return ProposerDecision("no_update", "no candidate", ())

    archives = tuple(archived(root, plan, i, (stage(ids[i], 0),), snapshot_id=genesis.snapshot_id)
                     for i in (1, 0))
    return plan, archives, settlement.Publisher(ObjectStore(root / "store"), request, policy, decide)


def test_wide_settle_order(tmp_path: Path) -> None:
    seen: list[LearnContext] = []
    plan, archives, pub = world(tmp_path, seen)
    result = settlement.settle_batch(plan, archives, pub, settlement.BatchLedger())
    assert result.settled
    assert [c.task_id for c in seen] == ["w-000001", "w-000002"]
    assert [c.view_id for c in seen] == [plan.previous.snapshot_digest] * 2
    assert [r.status for r in result.receipts] == ["SETTLED_NOOP", "SETTLED_NOOP"]
    assert result.receipts[0].commit_id == result.receipts[1].base_commit
    assert result.receipts[1].commit_id == read_pointer(pub.store).commit_id
    assert result.calls == (1, 1)


def test_wide_unsettled(tmp_path: Path) -> None:
    from rsi_eda.memory.writer import acquire_writer

    seen: list[LearnContext] = []
    plan, archives, pub = world(tmp_path, seen)
    ledger = settlement.BatchLedger()
    assert not settlement.settle_batch(plan, archives[:1], pub, ledger).settled
    assert not seen
    leases = []

    def defer_second(ctx: LearnContext) -> ProposerDecision:
        if ctx.task_id == "w-000002":
            leases.append(acquire_writer(pub.store.root, "publisher", pub.policy.writer))
        return pub.proposer(ctx)

    retrying = replace(pub, proposer=defer_second)
    try:
        pending = settlement.settle_batch(plan, archives, retrying, ledger)
        assert not pending.settled and pending.receipts[-1].status in ("BUSY", "DEFERRED")
        assert read_pointer(pub.store).commit_id == pending.receipts[0].commit_id
    finally:
        for lease in leases:
            lease.release()
    ledger = settlement.BatchLedger()
    done = settlement.settle_batch(plan, archives, pub, ledger)
    assert done.settled and done.receipts[0].replayed
    assert done.receipts[0].commit_id == pending.receipts[0].commit_id
    assert done.receipts[0].event_id == pending.receipts[0].event_id
    assert done.receipts[1].event_id == pending.receipts[1].event_id
    assert settlement.settle_batch(plan, archives, pub, ledger) == done
    assert len(seen) == 2 and done.calls == (1, 1)


def test_restart_and_refused_proposals(tmp_path: Path) -> None:
    seen: list[LearnContext] = []
    plan, archives, pub = world(tmp_path, seen)

    def invalid(ctx: LearnContext) -> ProposerDecision:
        seen.append(ctx)
        return ProposerDecision("add", "invalid evidence", ("unrelated",))

    pub = replace(pub, proposer=invalid)
    rejected = settlement.settle_batch(plan, archives, pub, settlement.BatchLedger())
    again = settlement.settle_batch(plan, archives, pub, settlement.BatchLedger())
    assert len(seen) == 2
    assert rejected.calls == again.calls == (1, 1)
    assert all(r.status == "REJECTED" for r in again.receipts)


def test_explicitly_unsealed(tmp_path: Path) -> None:
    seen: list[LearnContext] = []
    plan, (b, a), pub = world(tmp_path, seen)
    bad = replace(b, status="UNSEALED", digest="")
    assert not settlement.settle_batch(plan, (bad, a), pub, settlement.BatchLedger()).settled
    assert not seen


def test_rejected_has_terminal_proof(tmp_path: Path) -> None:
    plan, archives, pub = world(tmp_path, [])
    denied = replace(pub, policy=replace(pub.policy, permits=()))
    done = settlement.settle_batch(plan, archives, denied, settlement.BatchLedger())
    assert done.settled and done.receipts[0].status == "DENIED"
    assert len(done.proofs) == 2
    assert done.proofs[0].path.is_file()


def test_reused_slot_in_new_batch(tmp_path: Path) -> None:
    plan, archives, pub = world(tmp_path, [])
    first = settlement.settle_batch(plan, archives, pub, settlement.BatchLedger())
    latest = read_pointer(pub.store)
    updated = replace(plan, previous=replace(plan.previous, commit=latest.commit_id),
                      policy=replace(plan.policy, batch_id="next"))
    new = tuple(archived(tmp_path / "next", updated, i, (stage(p.seed.task_id, 0),),
                         snapshot_id=latest.snapshot_id) for i, p in enumerate(updated.selected))
    pub = replace(pub, request=replace(pub.request, expected_commit=latest.commit_id))
    second = settlement.settle_batch(updated, new, pub, settlement.BatchLedger())
    assert second.settled and first.receipts[0].event_id != second.receipts[0].event_id


def test_nonterminal_sibling_blocks_all_learning(tmp_path: Path) -> None:
    import pytest

    seen: list[LearnContext] = []
    plan, (b, a), pub = world(tmp_path, seen)
    snapshot = pub.request.snapshot_ref
    assert snapshot
    running = archived(tmp_path, plan, 1, (stage(b.task_id, 0),), status="RUNNING",
                       snapshot_id=snapshot.snapshot_id)
    with pytest.raises(ValueError, match="terminal"):
        settlement.settle_batch(plan, (a, running), pub, settlement.BatchLedger())
    assert not seen


def test_denied_restart_cannot_publish(tmp_path: Path) -> None:
    plan, archives, pub = world(tmp_path, [])
    blocked = replace(pub, policy=replace(pub.policy, permits=()))
    settlement.settle_batch(plan, archives, blocked, settlement.BatchLedger())
    pointer = read_pointer(pub.store)
    again = settlement.settle_batch(plan, archives, pub, settlement.BatchLedger())
    assert read_pointer(pub.store) == pointer
    assert all(r.status == "DENIED" for r in again.receipts)


def test_evidence_id_must_match_directory(tmp_path: Path) -> None:
    from hashlib import sha256
    from shutil import copytree

    import pytest
    from rsi_eda.memory.evidence import ArtifactRef, EvidenceRecord

    plan, archives, pub = world(tmp_path, [])
    ref = ArtifactRef("test.bin", sha256(b"test").hexdigest())
    item = EvidenceRecord("evidence-00001", "controlled", "w-000001", 0, 0, "wide",
                          "development", True, True, ref, replace(ref, path="c.bin"), None,
                          "bundle", "translate", (1, 3), "dbu", "PASSED", "succeeded")
    archive = pub.policy.archive
    archive.seal(item, {"test.bin": b"test", "c.bin": b"test"})
    copytree(archive.root / item.evidence_id, archive.root / "evidence-00002")
    pub = replace(pub, evidence=((item.task_id, ("evidence-00002",)),))
    with pytest.raises(ValueError, match="evidence"):
        settlement.settle_batch(plan, archives, pub, settlement.BatchLedger())


def test_partial_settlement_cannot_relearn(tmp_path: Path) -> None:
    import pytest

    seen: list[LearnContext] = []
    plan, rows, pub = world(tmp_path, seen)
    done = settlement.settle_batch(plan, rows, pub, settlement.BatchLedger())
    head = read_pointer(pub.store)
    path = done.proofs[0].path
    path.with_suffix("").unlink()
    path.with_suffix(".started").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        settlement.settle_batch(plan, rows, pub, settlement.BatchLedger())
    assert len(seen) == 2 and head == read_pointer(pub.store)


def test_lost_denial_cannot_publish(tmp_path: Path) -> None:
    import pytest

    seen: list[LearnContext] = []
    plan, rows, pub = world(tmp_path, seen)
    blocked = replace(pub, policy=replace(pub.policy, permits=()))
    done = settlement.settle_batch(plan, rows, blocked, settlement.BatchLedger())
    head = read_pointer(pub.store)
    done.proofs[0].path.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        settlement.settle_batch(plan, rows, pub, settlement.BatchLedger())
    assert len(seen) == 2 and head == read_pointer(pub.store)


def test_terminal_retains_l99_original(tmp_path: Path) -> None:
    import json
    from hashlib import sha256
    import pytest

    seen: list[LearnContext] = []
    plan, rows, pub = world(tmp_path, seen)
    ledger = settlement.BatchLedger()
    done = settlement.settle_batch(plan, rows, pub, ledger)
    head = read_pointer(pub.store)
    audit = pub.store.root / "audit" / "settlements" / (done.receipts[0].event_id + ".json")
    raw = audit.read_bytes()
    proof = json.loads(done.proofs[0].path.read_bytes())
    assert proof["evidence"].get(str(audit)) == sha256(raw).hexdigest()
    for changed in (raw + b" ", json.dumps(dict(json.loads(raw), sealed_task={})).encode()):
        audit.write_bytes(changed)
        for state in (ledger, settlement.BatchLedger()):
            with pytest.raises(ValueError, match="digest|audit"):
                settlement.settle_batch(plan, rows, pub, state)
        assert len(seen) == 2 and read_pointer(pub.store) == head


def test_missing_task_directory_blocks_relearning(tmp_path: Path) -> None:
    import pytest

    seen: list[LearnContext] = []
    plan, rows, pub = world(tmp_path, seen)
    done = settlement.settle_batch(plan, rows, pub, settlement.BatchLedger())
    head = read_pointer(pub.store)
    path = done.proofs[0].path
    for item in path.parent.glob(path.stem + "*"):
        item.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        settlement.settle_batch(plan, rows, pub, settlement.BatchLedger())
    assert len(seen) == 2 and head == read_pointer(pub.store)
