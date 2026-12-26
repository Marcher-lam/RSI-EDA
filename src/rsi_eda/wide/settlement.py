"""Single-publisher Wide settlement."""
import json
import os
from hashlib import sha256
from pathlib import Path
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace

from rsi_eda.memory.binding import BindingRequest, bind
from rsi_eda.memory.commit import Settlement
from rsi_eda.memory.history import read_history, read_pointer
from rsi_eda.memory.learn import Claim, LearnBinding, LearnContext, Proposal, Proposer, ProposerDecision, SealedTask, propose
from rsi_eda.memory.request import canonical_bytes, canonical_digest
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.revision import Revision, revision_to_json
from rsi_eda.memory.settlement import ReplayContext, SettlementPolicy, SettlementProposal, replay_settlement, settle_one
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
class TerminalProof:
    path: Path
    digest: str


@dataclass(frozen=True)
class BatchSettlement:
    plan: BatchPlan
    archives: tuple[TaskArchive, ...]
    receipts: tuple[Settlement, ...]
    calls: tuple[int, ...]
    proofs: tuple[TerminalProof, ...] = ()

    @property
    def settled(self) -> bool:
        return (len(self.receipts) == len(self.plan.selected) and all(r.status not in PENDING for r in self.receipts))


PENDING = {"STALE", "BUSY", "DEFERRED", "NEEDS_RECOVERY"}


@dataclass
class BatchLedger:
    """Retain across calls. L99 owns persistent event lookup and publication."""
    binding: tuple[object, ...] | None = None
    calls: dict[str, int] = field(default_factory=dict)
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
    # L99 includes the decision reason, but not batch_id, in the event identity.
    # Scope the Runtime reason to the batch. Keep the original proposer reply intact.
    intent = replace(intent, reason=json.dumps([batch, intent.reason], ensure_ascii=False))
    candidate = pub.revision(intent) if intent.admitted else None
    payload = dict(binding=expected, decision=cached, revision=canonical_digest(candidate))
    if revision_digest is None:
        _write(path, dict(payload=payload, digest=canonical_digest(payload)))
    elif revision_digest != payload["revision"]:
        raise ValueError("revision builder changed during recovery")
    ledger.calls[task.task_id] = int(cached is not None)
    return SettlementProposal(intent, candidate)


def receipt_identity(result: Settlement) -> dict[str, object]:
    """L99 replay can change reason, attempt, and current base without a new effect."""
    return dict(event=result.event_id, request=result.request_digest, commit=result.commit_id,
                snapshot=result.snapshot_id, status=result.status)


def _audit(pub: Publisher, sealed: SealedTask, candidate: SettlementProposal, receipt: Settlement,
           evidence: dict[str, str]) -> None:
    if not receipt.request_digest:
        if receipt.status not in {"DENIED", "REJECTED"} or receipt.commit_id is not None:
            raise ValueError("missing settlement audit")
        return
    name = f"audit/settlements/{receipt.event_id}.json"
    raw = pub.store.read_path(name)
    audit = json.loads(raw)
    keys = ("task_id", "run_id", "revision", "origin", "split", "sealed", "evidence")
    task = {key: getattr(sealed, key) for key in keys}
    proposal = asdict(candidate.proposal)
    del proposal["publish_request"]
    policy = pub.policy
    context = ReplayContext(policy.archive, policy.permits, policy.registry, policy.protocol)
    revision = revision_to_json(candidate.revision) if candidate.revision is not None else None
    if (raw != canonical_bytes(audit) or audit["event_id"] != receipt.event_id
            or audit["request_digest"] != receipt.request_digest
            or audit["original_base"] != pub.request.expected_commit
            or audit["sealed_task"] != json.loads(canonical_bytes(task))
            or audit["proposal"] != json.loads(canonical_bytes(proposal))
            or audit["revision"] != revision or not replay_settlement(pub.store, receipt.event_id, context).ok
            or pub.store.read_path(name) != raw):
        raise ValueError("settlement audit mismatch")
    evidence[str(pub.store.root / name)] = sha256(raw).hexdigest()


def _terminal(pub: Publisher, batch: str, sealed: SealedTask, binding: LearnBinding,
              budget: int, result: Settlement, calls: int, evidence: dict[str, str]) -> TerminalProof:
    key = canonical_digest((batch, sealed.run_id, sealed.task_id))
    directory = pub.store.root / "audit" / "wide"
    path = directory / (key + ".terminal")
    identity = canonical_digest((sealed, binding, budget, pub.request.expected_commit))
    # A replay changes the delivery flag. The original event and commit stay fixed.
    data = dict(batch=batch, task=sealed, binding=identity, budget=budget, calls=calls,
                receipt=receipt_identity(result), original=replace(result, replayed=False), evidence=evidence,
                intent=sha256((directory / key).read_bytes()).hexdigest())
    if not path.exists():
        _write(path, data)
    digest = canonical_digest(data)
    read_proof(path, digest)
    return TerminalProof(path, digest)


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
    for item in report.tasks:
        valid = ({"STOPPED", "SIMULATED_PASS", "UNVERIFIED", "INVALID", "REJECTED"}
                 if item.admitted else {"NOT_ADMITTED", "UNVERIFIED"})
        if item.archive.status not in valid or read_archive(item.archive)["snapshot_id"] != opening.snapshot_id:
            raise ValueError("invalid terminal status or task snapshot")
    proofs = []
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
        evidence = {}
        for ref in sealed.evidence:
            proof = publisher.policy.archive.load_record(ref)
            if proof is None or proof.evidence_id != ref or (proof.run_id, proof.task_id, proof.revision, proof.attempt_id) != (
                    run_id, task, last.revision, last.attempt_id):
                raise ValueError("evidence belongs to another attempt")
            directory = publisher.policy.archive.root / ref
            record = directory / "record.json"
            evidence[str(record)] = sha256(record.read_bytes()).hexdigest()
            for artifact in (proof.input, proof.candidate, proof.report):
                if artifact:
                    raw = publisher.policy.archive.read_artifact(proof, artifact)
                    if raw is None or sha256(raw).hexdigest() != artifact.sha256:
                        raise ValueError("missing or corrupt settlement evidence")
                    evidence[str(directory / artifact.path)] = artifact.sha256
        token = canonical_digest((plan.policy.batch_id, run_id, task))
        path = publisher.store.root / "audit" / "wide" / token
        started, pending, saved, closed = (path.with_suffix(s) for s in (
            ".started", ".pending", ".terminal", ".closed"))
        parts = (path, started, pending, saved, closed)
        if any(p.is_symlink() for p in (*parts, path.parent, path.parent.parent)):
            raise ValueError("linked settlement")
        prior = any(p.exists() for p in parts)
        budget = pick.reserved.settlement
        identity = canonical_digest((sealed, intent, budget, publisher.request.expected_commit))
        # Keep an independent per-batch start record outside the proposal directory.
        batch_root = path.parent.parent / "wide-batches"
        if batch_root.is_symlink():
            raise ValueError("linked batch ledger")
        batch_root.mkdir(parents=True, exist_ok=True)
        guard = batch_root / token
        if prior != guard.exists() or guard.is_symlink():
            raise ValueError("incomplete batch ledger")
        if not prior:
            _write(guard, identity)
        evidence[str(guard)] = canonical_digest(identity)
        read_proof(guard, evidence[str(guard)])
        if prior:
            if (not path.is_file() or not started.is_file() or saved.is_file() != closed.is_file()
                    or saved.is_file() == pending.is_file()):
                raise ValueError("incomplete settlement history")
            read_proof(started, canonical_digest(identity))
        if saved.is_file():
            stamp = json.loads(closed.read_bytes())
            raw = read_proof(saved, stamp["terminal"])
            record = json.loads(raw)
            read_proof(path, record["intent"])
            result = Settlement(**record["original"])
            if result.request_digest:
                name = str(publisher.store.root / "audit" / "settlements" / f"{result.event_id}.json")
                evidence[name] = record["evidence"][name]
                read_proof(Path(name), evidence[name])
            ledger.calls[task] = record["calls"]
            if task not in ledger.receipts or ledger.receipts[task].replayed:
                result = replace(result, replayed=True)
            if result.commit_id is not None:
                history = read_history(publisher.store, read_pointer(publisher.store))
                if not any((c.commit_id, c.event_id, c.request_digest) ==
                           (result.commit_id, result.event_id, result.request_digest) for c in history.commits):
                    raise ValueError("settlement missing from committed history")
        else:
            if prior:
                waiting = json.loads(pending.read_bytes())
                if waiting["status"] not in PENDING or waiting["binding"] != identity:
                    raise ValueError("invalid pending settlement")
                read_proof(path, waiting["intent"])
                for name, digest in waiting["evidence"].items():
                    read_proof(Path(name), digest)
            candidate = _proposal(publisher, plan.policy.batch_id, sealed, intent, budget, ledger)
            if prior:
                # Consume permission before dispatch. Uncertain outcomes must be reconciled offline.
                pending.unlink()
            result = settle_one(opening, sealed, candidate, publisher.store, publisher.policy)
            _audit(publisher, sealed, candidate, result, evidence)
        receipts.append(result)
        calls.append(ledger.calls[task])
        if result.status in PENDING:
            _write(pending, dict(status=result.status, binding=identity, evidence=evidence,
                                 intent=sha256(path.read_bytes()).hexdigest()))
            break
        proof_ref = _terminal(publisher, plan.policy.batch_id, sealed, intent, budget,
                              result, ledger.calls[task], evidence)
        if not closed.exists():
            _write(closed, dict(terminal=proof_ref.digest))
        read_proof(closed, canonical_digest(dict(terminal=proof_ref.digest)))
        proofs.append(proof_ref)
        ledger.receipts[task] = result
    return BatchSettlement(plan, ordered, tuple(receipts), tuple(calls), tuple(proofs))
