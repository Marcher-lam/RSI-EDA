"""Seal an ordered sequence of Wide batches before branching. No live pointer reads."""
import json
import os
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from rsi_eda.actor.request import decode
from rsi_eda.actor.session import Message, Request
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


def _edit_decision(row: dict[str, Any]) -> None:
    turn = row.get("decision") or {}
    body = turn.get("request") or {}
    asked = turn.get("decision") or {}
    if (turn.get("outcome") != "ANSWERED" or turn.get("state") != "completed"
            or asked.get("kind") != "edit" or body.get("phase") != "act"
            or not body.get("messages") or not row.get("action")):
        raise ValueError("missing edit decision")
    request = Request(frozen=turn["frozen"], phase="act", grammar=body.get("grammar"),
                      messages=tuple(Message(**m) for m in body["messages"]))
    visible = json.loads(request.messages[-1].content)
    choice = decode(json.loads(turn["response"]), "act")
    completed = [e["request"] for e in row["events"] if e["state"] == "completed"]
    if (not choice.program or choice.kind != "edit" or choice.program.source != asked["program"]["source"]
            or visible["task_id"] != row["task_id"] or visible["parent"] != row["action"]["parent"]
            or body["digest"] != request.digest or not any(
                c["resource"] == "api" and c["event_id"] == turn["event_id"]
                and c["purpose"] == "wide-act" and c["input_digest"] == request.digest for c in completed)
            or not any(c["resource"] == "program" and c["input_digest"] ==
                       sha256(asked["program"]["source"].encode()).hexdigest() for c in completed)):
        raise ValueError("edit decision mismatch")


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
        if row["status"] in {"SIMULATED_PASS", "REJECTED"} or row.get("action"):
            _edit_decision(row)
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
        _index(index, intent.with_suffix(".closed"), canonical_digest(dict(terminal=proof.digest)))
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
        pinned = terminal["evidence"].get(str(store.root / path))
        if not pinned:
            raise ValueError("missing original settlement audit")
        audit = json.loads(read_proof(store.root / path, pinned))
        required = ("task_id", "run_id", "revision", "origin", "split", "sealed", "evidence")
        if (audit["sealed_task"] != {key: sealed[key] for key in required}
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


def _balance(d: WideDecision, previous: dict[str, int] | None) -> dict[str, int]:
    plan = d.report.plan
    start, end = asdict(plan.remaining), asdict(d.remaining)
    if (previous is not None and previous != start) or start.keys() != end.keys():
        raise ValueError("discontinuous Wide budget")
    used: Counter[str] = Counter()
    held: Counter[str] = Counter()
    for task, pick, calls in zip(d.report.tasks, plan.selected, d.settlement.calls, strict=True):
        actual: Counter[str] = Counter()
        for step in task.steps:
            charges = Counter(c.purpose for c in step.charges)
            if (step.cost.initial != charges["initial"] or step.cost.baseline != charges["baseline"]
                    or step.cost.generation != int(step.attempt_id == 0)):
                raise ValueError("admission budget mismatch")
            actual.update(asdict(step.cost))
        actual["settlement"] = calls
        actual["candidate"] = task.spent.get("drc", 0) - actual["baseline"] - actual["initial"]
        for key, amount in task.spent.items():
            if (key not in {"drc", "api", "program", "measure", "preview", "sanity"}
                    or type(amount) is not int or amount < 0):
                raise ValueError("invalid worker budget field")
            if key != "drc":
                actual[key] = amount
        reserved = asdict(pick.reserved)
        if any(n < 0 or n > reserved.get(k, 0) for k, n in actual.items()):
            raise ValueError(f"task exceeds budget: {task.task_id}")
        used.update(actual)
        held.update(reserved)
    if (held != Counter(asdict(plan.reserved)) or any(n > start.get(k, 0) for k, n in held.items())
            or any(start[k] - used[k] != end[k] for k in start)):
        raise ValueError("inconsistent Wide budget")
    return end


def seal_prefix(ref: Path, decisions: tuple[WideDecision, ...], store: ObjectStore,
                registry: FactRegistry) -> Prefix:
    if not decisions or decisions[-1].open_next:
        raise ValueError("unfinished Wide phase")
    index: dict[str, str] = {}
    progress = Progress()
    balance = None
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
        balance = _balance(decision, balance)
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


_BATCH_KEYS = frozenset({"plan", "samples", "decisions", "tasks", "cells", "queues",
                         "policy", "history", "reasons", "validations", "suggestion",
                         "remaining", "receipts", "learn"})
_DECISION_KEYS = ("task_id", "status", "observations", "query", "decision", "action",
                  "verdict", "events", "spent", "provider_usage")


def _verify_batches(state: dict[str, Any]) -> None:
    evidence = state.get("evidence")
    batches = state.get("batches")
    if not isinstance(evidence, dict) or not isinstance(batches, list):
        raise ValueError("unbound prefix history")
    previous_batches: list[str] = []
    previous_outcomes: list[list[str]] = []
    consecutive_empty = 0
    for batch in batches:
        if not isinstance(batch, dict) or not _BATCH_KEYS <= set(batch):
            raise ValueError("incomplete prefix history")
        plan = batch["plan"]
        policy = batch["policy"]
        tasks = batch["tasks"]
        decisions = batch["decisions"]
        if (not isinstance(plan, dict) or not isinstance(policy, dict)
                or not isinstance(tasks, list) or not isinstance(decisions, list)):
            raise ValueError("incomplete prefix history")
        try:
            batch_id = plan["policy"]["batch_id"]
            selected = plan["selected"]
        except (KeyError, TypeError) as exc:
            raise ValueError("unbound prefix history") from exc
        if (not isinstance(batch_id, str) or not batch_id or not isinstance(selected, list)
                or len(tasks) != len(decisions) or len(tasks) != len(selected)):
            raise ValueError("unbound prefix history")
        current: list[list[str]] = []
        for task, visible, pick in zip(tasks, decisions, selected):
            if not isinstance(task, dict) or not isinstance(visible, dict) or not isinstance(pick, dict):
                raise ValueError("unbound prefix history")
            try:
                archive = task["archive"]
                path = Path(archive["path"])
                digest = archive["digest"]
                task_id = task["task_id"]
                spent = task["spent"]
                steps = task["steps"]
                completed = task["completed"]
                status = archive["status"]
                seed_task = pick["seed"]["task_id"]
            except (KeyError, TypeError) as exc:
                raise ValueError("unbound prefix history") from exc
            if (not isinstance(task_id, str) or task_id != seed_task or not isinstance(steps, list)
                    or not steps or not isinstance(completed, bool)
                    or evidence.get(str(path)) != digest):
                raise ValueError("unbound prefix history")
            row = json.loads(read_proof(path, digest))
            if not isinstance(row, dict) or (
                row.get("task_id") != task_id or row.get("spent") != spent
                or row.get("status") != status or visible.get("task_id") != task_id
            ):
                raise ValueError("unbound prefix history")
            for key in _DECISION_KEYS:
                if key in row or key in visible:
                    if row.get(key) != visible.get(key):
                        raise ValueError(f"unbound prefix history: {key}")
            last = steps[-1]
            if not isinstance(last, dict):
                raise ValueError("unbound prefix history")
            if last.get("status") == "ADMITTED":
                result = "success" if completed else "failed"
                if status in {"UNVERIFIED", "INVALID"}:
                    result = "unverified"
                current.append([batch_id, task_id, result])
        expected_batches = [*previous_batches, batch_id]
        expected_outcomes = [*previous_outcomes, *current]
        expected_empty = 0 if current else consecutive_empty + 1
        history = batch.get("history")
        if not isinstance(history, dict) or (
            history.get("batches") != expected_batches
            or history.get("outcomes") != expected_outcomes
            or history.get("consecutive_empty") != expected_empty
        ):
            raise ValueError("unbound prefix history")
        if not all(key in policy for key in ("target", "max_batches", "max_empty",
                                             "required", "min_independent")):
            raise ValueError("missing stop policy")
        reasons = batch.get("reasons")
        remaining = batch.get("remaining")
        validations = batch.get("validations")
        if (not isinstance(reasons, list) or not isinstance(remaining, dict)
                or type(validations) is not int):
            raise ValueError("unbound prefix policy")
        try:
            expected_reasons: list[str] = []
            if len(expected_batches) >= policy["max_batches"]:
                expected_reasons.append("max_batches")
            if expected_empty >= policy["max_empty"]:
                expected_reasons.append("empty_limit")
            required = policy["required"]
            if not isinstance(required, dict):
                raise TypeError
            if any(remaining.get(key, 0) < amount for key, amount in required.items()):
                expected_reasons.append("resources")
            if (validations >= policy["min_independent"]
                    and len(expected_outcomes) >= policy["target"]):
                expected_reasons.append("soft_target")
        except (KeyError, TypeError) as exc:
            raise ValueError("missing stop policy") from exc
        if not policy.get("finish_when_stable"):
            if reasons != expected_reasons:
                raise ValueError("inconsistent stop policy reasons")
        elif (not set(expected_reasons) <= set(reasons) or any(
            item not in {"max_batches", "empty_limit", "resources", "soft_target", "stable"}
            for item in reasons
        )):
            raise ValueError("inconsistent stop policy reasons")
        previous_batches = expected_batches
        previous_outcomes = expected_outcomes
        consecutive_empty = expected_empty


def restore_prefix(ref: Path, expected_digest: str) -> Prefix:
    prefix = Prefix(ref, expected_digest, read_proof(ref, expected_digest))
    state = prefix.state
    if state.get("version") != 1 or not state.get("batches") or not state.get("evidence"):
        raise ValueError("incomplete Wide prefix")
    _verify_index(state["evidence"])
    _verify_batches(state)
    return prefix
