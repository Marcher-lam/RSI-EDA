"""Single-publisher Wide settlement."""
import json
import os
from pathlib import Path
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from rsi_eda.memory.binding import BindingRequest, bind
from rsi_eda.memory.commit import Settlement
from rsi_eda.memory.learn import Claim, LearnBinding, LearnContext, Proposal, Proposer, ProposerDecision, SealedTask, propose
from rsi_eda.memory.request import canonical_bytes, canonical_digest
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.revision import Revision
from rsi_eda.memory.settlement import SettlementPolicy, SettlementProposal, settle_one
from rsi_eda.wide.allocation import BatchPlan
from rsi_eda.wide.coverage import read_archive, read_proof, summarize_batch
from rsi_eda.wide.workers import TaskArchive


@dataclass(frozen=True)
class Publisher:
    store: ObjectStore
    request: BindingRequest
    policy: SettlementPolicy
    proposer: Proposer
    evidence: tuple[tuple[str, tuple[str, ...]], ...] = ()
    revision: Callable[[Proposal], Revision | None] = lambda _: None


@dataclass(frozen=True)
class BatchSettlement:
    plan: BatchPlan
    archives: tuple[TaskArchive, ...]
    receipts: tuple[Settlement, ...]
    calls: tuple[int, ...]

    @property
    def settled(self) -> bool:
        return (len(self.receipts) == len(self.plan.selected) and all(r.status not in PENDING for r in self.receipts))


PENDING = {"STALE", "BUSY", "DEFERRED", "NEEDS_RECOVERY"}


@dataclass
class BatchLedger:
    """Retain across calls. L99 owns persistent event lookup and publication."""
    binding: tuple[object, ...] | None = None
    calls: dict[str, int] = field(default_factory=dict)
    proposals: dict[str, SettlementProposal] = field(default_factory=dict)
    receipts: dict[str, Settlement] = field(default_factory=dict)


def _write(path: Path, data: object) -> None:
    with path.open("xb") as stream:
        stream.write(canonical_bytes(data))
        stream.flush()
        os.fsync(stream.fileno())


def _proposal(pub: Publisher, batch: str, task: SealedTask, binding: LearnBinding,
              budget: int, ledger: BatchLedger) -> SettlementProposal:
    # Reserve before calling Learn. An incomplete intent blocks another call.
    key = canonical_digest((batch, task.run_id, task.task_id))
    root = pub.store.root / "audit" / "wide"
    for folder in (root.parent, root):
        if folder.is_symlink():
            raise ValueError("linked audit directory")
        folder.mkdir(exist_ok=True)
    path = root / key
    expected = canonical_digest((task, binding, budget, pub.request.expected_commit))
    if path.is_symlink():
        raise ValueError("linked proposal")
    if path.exists():
        envelope = json.loads(path.read_bytes())
        payload = envelope["payload"]
        if (canonical_digest(payload) != envelope["digest"] or payload["binding"] != expected):
            raise ValueError("changed proposal or binding")
        cached = payload["decision"]
        revision_digest = payload["revision"]
    else:
        cached = None
        revision_digest = None
        _write(root / (key + ".started"), expected)

    def once(context: LearnContext) -> ProposerDecision:
        nonlocal cached
        if cached is not None:
            return ProposerDecision(cached["operation"], cached["reason"], tuple(cached["citations"]),
                                    tuple(Claim(**c) for c in cached["claims"]))
        ledger.calls[task.task_id] = 1
        result = pub.proposer(context)
        cached = asdict(result)
        return result

    intent = propose(binding, task, once, budget)
    candidate = pub.revision(intent) if intent.admitted else None
    payload = dict(binding=expected, decision=cached, revision=canonical_digest(candidate))
    if revision_digest is None:
        _write(path, dict(payload=payload, digest=canonical_digest(payload)))
    elif revision_digest != payload["revision"]:
        raise ValueError("revision builder changed during recovery")
    ledger.calls[task.task_id] = int(cached is not None)
    return SettlementProposal(intent, candidate)


def settle_batch(plan: BatchPlan, archives: tuple[TaskArchive, ...],
                 publisher: Publisher, ledger: BatchLedger) -> BatchSettlement:
    if len(archives) < len(plan.selected) or any(a.status == "UNSEALED" or not a.path.is_file() for a in archives):
        return BatchSettlement(plan, archives, (), ())
    report = summarize_batch(plan, archives)
    ordered = tuple(t.archive for t in report.tasks)
    key = (plan, ordered, publisher.store.root, publisher.request, publisher.policy, publisher.evidence)
    if ledger.binding is not None and ledger.binding != key:
        raise ValueError("changed settlement binding")
    ledger.binding = key
    opening = bind(publisher.request, publisher.store, None)
    if (opening.status != "LOADED" or opening.mode != "repair"
            or opening.commit_id != plan.previous.commit or publisher.request.snapshot_ref is None
            or opening.snapshot_sha256 != plan.previous.snapshot_digest):
        raise ValueError("wrong opening snapshot")
    view = tuple(json.dumps(dict(id=x.experience_id, revision=x.revision, guidance=asdict(x.guidance)),
                            sort_keys=True) for x in opening.entries)
    receipts = []
    calls = []
    for facts, pick in zip(report.tasks, plan.selected):
        row = read_archive(facts.archive)
        if row["snapshot_id"] != opening.snapshot_id:
            raise ValueError("wrong task snapshot")
        last = facts.steps[-1]
        task = facts.task_id
        run_ids = {c.run_id for step in facts.steps for c in step.charges}
        if not run_ids:
            path = facts.archive.path.parent.parent / f"admission-v{last.revision}-t{last.attempt_id}.json"
            source = json.loads(read_proof(path, row["artifacts"][str(path)]))
            run_ids.add(source["slot"]["binding"]["charge"]["run_id"])
        if len(run_ids) != 1 or not all(run_ids):
            raise ValueError("unknown run identity")
        run_id = run_ids.pop()
        actions = (json.dumps(row["action"], sort_keys=True),) if "action" in row else ()
        sealed = SealedTask(task, run_id, last.revision, "wide", "development", True,
                            facts.archive.status, (facts.archive.digest, last.signature), actions,
                            dict(publisher.evidence).get(task, ()), facts.cell, (), ())
        intent = LearnBinding(task, last.revision, sealed.origin, sealed.split, plan.previous.snapshot_digest, view)
        for ref in sealed.evidence:
            proof = publisher.policy.archive.load_record(ref)
            if proof is None or (proof.run_id, proof.task_id, proof.revision, proof.attempt_id) != (
                    run_id, task, last.revision, last.attempt_id):
                raise ValueError("evidence belongs to another attempt")
        if task not in ledger.proposals:
            ledger.proposals[task] = _proposal(publisher, plan.policy.batch_id, sealed, intent,
                                               pick.reserved.settlement, ledger)
        candidate = ledger.proposals[task]
        if task not in ledger.receipts:
            result = settle_one(opening, sealed, candidate, publisher.store, publisher.policy)
            if result.status not in PENDING:
                ledger.receipts[task] = result
        else:
            result = ledger.receipts[task]
        receipts.append(result)
        calls.append(ledger.calls[task])
        if result.status in PENDING:
            break
    return BatchSettlement(plan, ordered, tuple(receipts), tuple(calls))
