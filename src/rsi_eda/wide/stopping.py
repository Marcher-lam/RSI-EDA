"""Decide only after a complete Wide batch, before any branch selection."""
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from rsi_eda.memory.request import canonical_digest

from rsi_eda.wide.allocation import Funds
from rsi_eda.wide.coverage import CoverageReport, read_proof, summarize_batch
from rsi_eda.wide.feedback import WorkQueues, route_feedback
from rsi_eda.wide.settlement import BatchSettlement, receipt_identity


@dataclass(frozen=True)
class StopPolicy:
    target: int
    max_batches: int
    max_empty: int
    required: Funds
    min_independent: int = 0
    finish_when_stable: bool = False

    def __post_init__(self) -> None:
        if (any(type(i) is not int or i <= 0 for i in (self.target, self.max_batches, self.max_empty))
                or type(self.min_independent) is not int or self.min_independent < 0
                or min(self.required.initial, self.required.candidate, self.required.generation,
                       self.required.settlement) < 1):
            raise ValueError("invalid stop policy")


@dataclass(frozen=True)
class Progress:
    batches: tuple[str, ...] = ()
    outcomes: tuple[tuple[str, str, str], ...] = ()
    consecutive_empty: int = 0


@dataclass(frozen=True)
class WideDecision:
    settlement: BatchSettlement
    report: CoverageReport
    queues: WorkQueues
    policy: StopPolicy
    remaining: Funds
    history: Progress
    reasons: tuple[str, ...]
    gain: int
    prior: Progress
    validations: int
    suggestion: str

    @property
    def open_next(self) -> bool:
        return not self.reasons

    @property
    def closed(self) -> int:
        return len(self.history.outcomes)

    @property
    def overshoot(self) -> int:
        return max(self.closed - self.policy.target, 0)

    @property
    def success(self) -> int:
        return sum(r == "success" for _, _, r in self.history.outcomes)

    @property
    def unverified(self) -> int:
        return sum(r == "unverified" for _, _, r in self.history.outcomes)

    @property
    def failed(self) -> int:
        return self.closed - self.unverified - self.success


def _verify_terminals(settlement: BatchSettlement, report: CoverageReport) -> None:
    if len(settlement.proofs) != len(report.tasks):
        raise ValueError("missing settlement proof")
    batch = report.plan.policy.batch_id
    for task, receipt, calls, proof in zip(report.tasks, settlement.receipts, settlement.calls,
                                           settlement.proofs, strict=True):
        path = proof.path
        pending = path.with_suffix(".pending")
        if pending.exists() or pending.is_symlink():
            raise ValueError("pending and closed settlement proof")
        terminal = json.loads(read_proof(path, proof.digest))
        sealed = terminal["task"]
        token = canonical_digest((batch, sealed["run_id"], task.task_id))
        last = task.steps[-1]
        if (terminal["batch"] != batch or path.name != token + ".terminal"
                or sealed["task_id"] != task.task_id or sealed["revision"] != last.revision
                or sealed["inputs"] != [task.archive.digest, last.signature]
                or sealed["terminal"] != task.archive.status or terminal["calls"] != calls
                or terminal["receipt"] != receipt_identity(receipt)
                or terminal["original"] != asdict(replace(receipt, replayed=False))):
            raise ValueError("terminal binding mismatch")
        read_proof(path.with_suffix(".closed"), canonical_digest(dict(terminal=proof.digest)))
        read_proof(path.with_suffix(".started"), canonical_digest(terminal["binding"]))
        intent = json.loads(read_proof(path.with_suffix(""), terminal["intent"]))
        if (intent["digest"] != canonical_digest(intent["payload"])
                or intent["payload"]["binding"] != terminal["binding"]
                or int(intent["payload"]["decision"] is not None) != calls):
            raise ValueError("Learn binding mismatch")
        for name, digest in terminal["evidence"].items():
            read_proof(Path(name), digest)


def next_batch(settlement: BatchSettlement, report: CoverageReport, queues: WorkQueues,
               policy: StopPolicy, budget: Funds, history: Progress = Progress(), *,
               validations: int = 0, suggestion: str = "") -> WideDecision:
    plan = report.plan
    batch = plan.policy.batch_id
    if (not settlement.settled or settlement.plan != plan or len(settlement.calls) != len(plan.selected)
            or settlement.archives != tuple(t.archive for t in report.tasks)
            or len({r.event_id for r in settlement.receipts}) != len(settlement.receipts)
            or summarize_batch(plan, settlement.archives) != report):
        raise ValueError("incomplete or mismatched settlement")
    if queues != route_feedback(report, queues.claims, queues.policy):
        raise ValueError("mismatched feedback")
    if batch in history.batches:
        raise ValueError("batch already counted")
    known = {b for b, _, _ in history.outcomes}
    last = max((i for i, b in enumerate(history.batches) if b in known), default=-1)
    if (len(set(history.batches)) != len(history.batches)
            or len({(b, t) for b, t, _ in history.outcomes}) != len(history.outcomes)
            or not known.issubset(history.batches)
            or any(s not in {"success", "failed", "unverified"} for _, _, s in history.outcomes)
            or history.consecutive_empty != len(history.batches) - last - 1
            or type(validations) is not int or validations < 0):
        raise ValueError("inconsistent batch history")
    current = []
    for task in report.tasks:
        allowed = ({"STOPPED", "SIMULATED_PASS", "REJECTED", "UNVERIFIED", "INVALID"}
                   if task.admitted else {"NOT_ADMITTED", "UNVERIFIED"})
        if task.archive.status not in allowed:
            raise ValueError("missing or contradictory terminal status")
        if not task.admitted:
            continue
        result = "success" if task.completed else "failed"
        if task.archive.status in {"UNVERIFIED", "INVALID"}:
            result = "unverified"
        current.append((batch, task.task_id, result))
    _verify_terminals(settlement, report)
    progress = Progress((*history.batches, batch), history.outcomes + tuple(current),
                        0 if current else history.consecutive_empty + 1)
    previous = dict(plan.previous.independent)
    gain = sum(bool(c.families) and not previous.get(c.cell) for c in report.cells)
    reasons = []
    if len(progress.batches) >= policy.max_batches:
        reasons.append("max_batches")
    if progress.consecutive_empty >= policy.max_empty:
        reasons.append("empty_limit")
    available = asdict(budget)
    if any(available.get(k, 0) < amount for k, amount in asdict(policy.required).items()):
        reasons.append("resources")
    if validations >= policy.min_independent:
        if len(progress.outcomes) >= policy.target:
            reasons.append("soft_target")
        elif (policy.finish_when_stable and current and not gain and not queues.need_families
              and not any(i.novel for i in queues.interactions) and not queues.signals
              and not queues.transfer and not queues.disputes):
            reasons.append("stable")
    return WideDecision(settlement, report, queues, policy, budget, progress, tuple(reasons),
                        gain, history, validations, suggestion)
