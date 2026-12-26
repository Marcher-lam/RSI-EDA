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
