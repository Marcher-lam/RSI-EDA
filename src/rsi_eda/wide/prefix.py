"""Seal an ordered sequence of Wide batches before branching. No live pointer reads."""
import json
import os
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from rsi_eda.memory.binding import BindingRequest
from rsi_eda.memory.request import canonical_digest
from rsi_eda.memory.history import Pointer, load_commit, read_history
from rsi_eda.memory.objects import ObjectStore
from rsi_eda.memory.revision import FactRegistry
from rsi_eda.memory.snapshot import SnapshotRef, verify_snapshot
from rsi_eda.wide.coverage import read_archive, read_proof
from rsi_eda.wide.settlement import receipt_identity
from rsi_eda.wide.stopping import Progress, WideDecision, next_batch


@dataclass(frozen=True)
class Prefix:
    ref: Path
    digest: str
    raw: bytes

    @property
    def state(self) -> dict[str, Any]:
        state: dict[str, Any] = json.loads(self.raw)
        return state

    def binding(self, registry: FactRegistry) -> BindingRequest:
        state = self.state
        return BindingRequest("repair", registry, snapshot_ref=SnapshotRef(**state["snapshot"]),
                              expected_commit=state["commit"])


def _memory(store: ObjectStore, commit_id: str, registry: FactRegistry,
            index: dict[str, str]) -> SnapshotRef:
    commit = load_commit(store, commit_id)
    tip = Pointer(1, commit_id, commit.snapshot_id, commit.snapshot_sha256)
    history = read_history(store, tip)
    for item in history.commits:
        path = store.root / "commits" / f"{item.commit_id}.json"
        index[str(path)] = sha256(path.read_bytes()).hexdigest()
        ref = SnapshotRef(item.snapshot_id, item.snapshot_sha256)
        snapshot = verify_snapshot(store, ref, registry)
        index[str(store.root / snapshot.path)] = snapshot.sha256
        for entry in snapshot.entries:
            index[str(store.root / entry.path)] = entry.sha256
    return SnapshotRef(tip.snapshot_id, tip.sha256)


def _index(index: dict[str, str], path: Path, expected: str) -> None:
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError(f"non-canonical evidence: {path}")
    if index.setdefault(str(path), expected) != expected:
        raise ValueError(f"conflicting evidence: {path}")


def _batch(decision: WideDecision, index: dict[str, str]) -> dict[str, Any]:
    samples = []
    visible = []
    for task in decision.report.tasks:
        archive = task.archive
        row = read_archive(archive)
        _index(index, archive.path, archive.digest)
        for key, digest in row["artifacts"].items():
            _index(index, Path(key), digest)
        step = task.steps[-1]
        path = archive.path.parent.parent / f"admission-v{step.revision}-t{step.attempt_id}.json"
        record = json.loads(read_proof(path, index[str(path)]))
        if task.admitted:
            placement = record["ready"]["sample"]["placement"]
            if placement["split"] != "development" or placement["key"]["digest"] != step.signature:
                raise ValueError(f"sample mismatch: {task.task_id}")
            samples.append(dict(placement, task_id=task.task_id))
        visible.append({k: row[k] for k in ("task_id", "status", "observations", "query", "decision",
                                              "action", "verdict", "events", "spent", "provider_usage")
                        if k in row})
    return dict(plan=asdict(decision.report.plan), samples=samples, decisions=visible,
                tasks=[asdict(t) for t in decision.report.tasks],
                cells=[asdict(c) for c in decision.report.cells],
                queues=asdict(decision.queues), policy=asdict(decision.policy),
                history=asdict(decision.history), reasons=decision.reasons, validations=decision.validations,
                suggestion=decision.suggestion, remaining=asdict(decision.remaining),
                receipts=[asdict(r) for r in decision.settlement.receipts], learn=decision.settlement.calls)


def _settled_commit(d: WideDecision, store: ObjectStore, index: dict[str, str]) -> str:
    plan = d.report.plan
    head = load_commit(store, plan.previous.commit)
    if head.snapshot_sha256 != plan.previous.snapshot_digest:
        raise ValueError("wrong opening snapshot")
    if len(d.settlement.proofs) != len(d.report.tasks):
        raise ValueError("missing settlement proof")
    for task, receipt, calls, proof in zip(d.report.tasks, d.settlement.receipts, d.settlement.calls,
                                          d.settlement.proofs):
        terminal = json.loads(read_proof(proof.path, proof.digest))
        sealed = terminal["task"]
        key = canonical_digest((plan.policy.batch_id, sealed["run_id"], task.task_id))
        intent = store.root / "audit" / "wide" / key
        if (terminal["batch"] != plan.policy.batch_id or proof.path != intent.with_suffix(".terminal")
                or terminal["receipt"] != receipt_identity(receipt) or terminal["calls"] != calls
                or sealed["task_id"] != task.task_id or sealed["terminal"] != task.archive.status
                or sealed["revision"] != task.steps[-1].revision
                or sealed["inputs"] != [task.archive.digest, task.steps[-1].signature]):
            raise ValueError(f"settlement binding: {task.task_id}")
        _index(index, proof.path, proof.digest)
        _index(index, intent, terminal["intent"])
        envelope = json.loads(read_proof(intent, terminal["intent"]))
        started = intent.with_suffix(".started")
        _index(index, started, canonical_digest(terminal["binding"]))
        if (canonical_digest(envelope["payload"]) != envelope["digest"]
                or envelope["payload"]["binding"] != terminal["binding"]
                or int(envelope["payload"]["decision"] is not None) != calls):
            raise ValueError(f"Learn binding: {task.task_id}")
        for key, digest in terminal["evidence"].items():
            _index(index, Path(key), digest)
        if not receipt.request_digest:
            if (receipt.status not in {"DENIED", "REJECTED"} or receipt.commit_id is not None
                    or receipt.base_commit != plan.previous.commit):
                raise ValueError("invalid early settlement")
            continue
        path = f"audit/settlements/{receipt.event_id}.json"
        raw = store.read_path(path)
        _index(index, store.root / path, sha256(raw).hexdigest())
        audit = json.loads(raw)
        if (any(value != sealed[k] for k, value in audit["sealed_task"].items())
                or audit["event_id"] != receipt.event_id or audit["request_digest"] != receipt.request_digest
                or audit["original_base"] != plan.previous.commit):
            raise ValueError(f"settlement identity: {task.task_id}")
        if receipt.commit_id:
            successor = load_commit(store, receipt.commit_id)
            if (successor.parent_commit_id != head.commit_id or successor.event_id != receipt.event_id
                    or successor.snapshot_id != receipt.snapshot_id
                    or successor.request_digest != receipt.request_digest):
                raise ValueError("settlement commit mismatch")
            head = successor
        elif receipt.status not in {"REJECTED", "TRANSFERRED", "CONFLICT", "DENIED"}:
            raise ValueError("missing settlement commit")
    return head.commit_id


def _verify_index(index: dict[str, str]) -> None:
    for name, digest in index.items():
        path = Path(name)
        _index(index, path, digest)
        read_proof(path, digest)


def seal_prefix(ref: Path, decisions: tuple[WideDecision, ...], store: ObjectStore,
                registry: FactRegistry) -> Prefix:
    if not decisions or decisions[-1].open_next:
        raise ValueError("unfinished Wide phase")
    index: dict[str, str] = {}
    progress = Progress()
    commit = decisions[0].report.plan.previous.commit
    for number, decision in enumerate(decisions):
        if (decision.prior != progress or (number and not decisions[number-1].open_next)
                or decision.report.plan.previous.commit != commit):
            raise ValueError("discontinuous history")
        checked = next_batch(decision.settlement, decision.report, decision.queues, decision.policy,
                             decision.remaining, decision.prior, validations=decision.validations,
                             suggestion=decision.suggestion)
        if checked != decision:
            raise ValueError("inconsistent Wide decision")
        progress = decision.history
        commit = _settled_commit(decision, store, index)
    batches = [_batch(decision, index) for decision in decisions]
    snapshot = _memory(store, commit, registry, index)
    state = dict(version=1, batches=batches, commit=commit, snapshot=asdict(snapshot),
                 memory=str(store.root), evidence=index)
    _verify_index(index)
    raw = json.dumps(state, default=str, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    with ref.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return Prefix(ref, sha256(raw).hexdigest(), raw)


def restore_prefix(ref: Path, expected_digest: str) -> Prefix:
    prefix = Prefix(ref, expected_digest, read_proof(ref, expected_digest))
    state = prefix.state
    if state.get("version") != 1 or not state.get("batches") or not state.get("evidence"):
        raise ValueError("incomplete Wide prefix")
    _verify_index(state["evidence"])
    return prefix
