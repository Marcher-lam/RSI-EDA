"""Read immutable W09/W10 envelopes in planned order, without running a worker."""
import json
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from rsi_eda.runtime.budget import Charge
from rsi_eda.wide.allocation import BatchPlan, Funds, Pick
from rsi_eda.wide.workers import TaskArchive


def read_proof(path: Path, expected: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing proof: {path}")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"digest mismatch: {path}")
    return raw


def read_archive(archive: TaskArchive) -> dict[str, Any]:
    row: dict[str, Any] = json.loads(read_proof(archive.path, archive.digest))
    if (row["task_id"] != archive.task_id or row["status"] != archive.status
            or row["mode"] != "wide" or row["accepted"] is not False):
        raise ValueError("wrong sealed task")
    return row


@dataclass(frozen=True)
class Attempt:
    revision: int
    attempt_id: int
    signature: str
    status: str
    reason: str
    cost: Funds
    charges: tuple[Charge, ...]
    targets: tuple[str, ...]
    hits: tuple[str, ...]
    ambiguous: bool
    judged: bool


@dataclass(frozen=True)
class TaskFacts:
    task_id: str
    cell: str
    archive: TaskArchive
    steps: tuple[Attempt, ...]
    spent: dict[str, int]
    family: str
    sent: bool
    completed: bool
    reference: bool | None

    @property
    def admitted(self) -> bool:
        return self.steps[-1].status == "ADMITTED"


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@dataclass(frozen=True)
class CellTotals:
    cell: str
    tasks: tuple[str, ...]
    targets: tuple[tuple[str, str], ...]
    families: tuple[str, ...]


@dataclass(frozen=True)
class CoverageReport:
    plan: BatchPlan
    tasks: tuple[TaskFacts, ...]

    @property
    def cells(self) -> tuple[CellTotals, ...]:
        result = []
        for demand in self.plan.policy.demands:
            cell = demand.cell.cell_id
            rows = [t for t in self.tasks if t.cell == cell]
            targets = tuple(dict.fromkeys((t.task_id, key) for t in rows for s in t.steps for key in s.targets))
            targets += tuple((t.task_id, cell) for t in rows if not any(s.targets for s in t.steps))
            families = tuple(sorted({t.family for t in rows if t.admitted}))
            result.append(CellTotals(cell, tuple(t.task_id for t in rows), targets, families))
        return tuple(result)

    @property
    def independent_families(self) -> tuple[str, ...]:
        return tuple(sorted({t.family for t in self.tasks if t.admitted}))

    @property
    def coverage(self) -> float | None:
        return rate(sum(bool(c.families) for c in self.cells), len(self.cells))

    @property
    def target_hit(self) -> float | None:
        judged = [s for t in self.tasks for s in t.steps if s.judged]
        return rate(sum(len(s.hits) for s in judged), sum(len(s.targets) for s in judged))

    @property
    def signature_repeat(self) -> float | None:
        seen: set[str] = set()
        repeated = count = 0
        for t in self.tasks:
            for s in t.steps:
                if s.signature and not s.attempt_id:
                    repeated += int(s.signature in seen or s.reason == "duplicate")
                    count += 1
                    seen.add(s.signature)
        return rate(repeated, count)

    @property
    def sent(self) -> float | None:
        return rate(sum(t.sent for t in self.tasks if t.admitted), sum(t.admitted for t in self.tasks))

    @property
    def reference_pass(self) -> float | None:
        checks = [t.reference for t in self.tasks if t.reference is not None]
        return rate(sum(checks), len(checks))

    @property
    def ambiguous(self) -> int:
        return sum(s.ambiguous for t in self.tasks for s in t.steps)

    @property
    def completed(self) -> int:
        return sum(t.completed for t in self.tasks)

    @property
    def first_admission(self) -> float | None:
        return rate(sum(t.steps[0].status == "ADMITTED" for t in self.tasks), len(self.tasks))

    @property
    def admission(self) -> float | None:
        return rate(sum(t.admitted for t in self.tasks), len(self.tasks))

    @property
    def revisions(self) -> int:
        return sum(t.steps[-1].revision for t in self.tasks)

    @property
    def retries(self) -> int:
        return sum(s.attempt_id > 0 for t in self.tasks for s in t.steps)

    @property
    def unverified(self) -> int:
        return sum(s.status == "UNVERIFIED" for t in self.tasks for s in t.steps)


def _facts(plan: BatchPlan, pick: Pick, archive: TaskArchive) -> TaskFacts:
    row = read_archive(archive)
    raw = row["steps"]
    if not raw or row["commit"] != plan.previous.commit or row["snapshot"] != plan.previous.snapshot_digest:
        raise ValueError("wrong opening or empty admission")
    steps: list[Attempt] = []
    for s in raw:
        g = s["result"]
        rev, attempt = s["revision"], s["attempt_id"]
        if not steps:
            valid = (rev, attempt) == (0, 0)
        else:
            prev = steps[-1]
            valid = ((rev, attempt) == (prev.revision + 1, 0) and prev.status == "REJECTED"
                     or (rev, attempt) == (prev.revision, prev.attempt_id + 1)
                     and prev.status == "UNVERIFIED" and s["signature"] == prev.signature
                     and s["input_digest"] == raw[len(steps)-1]["input_digest"])
        charges = tuple(Charge(**c) for c in s["charges"])
        if not valid or any((c.task_id, c.revision, c.attempt_id) != (archive.task_id, rev, attempt)
                            for c in charges):
            raise ValueError("wrong admission sequence or charge")
        goals = g["goals"]
        targets = tuple(item["target_id"] for item in goals)
        if len(set(targets)) != len(targets):
            raise ValueError("repeated target")
        ambiguous = ("ambiguous" in g["reason"] or g["reason"].startswith("double_credit:")
                     or any("ambiguous" in i["reason"] for i in goals))
        judged = bool(g["report_sha256"]) and not ambiguous and g["status"] != "UNVERIFIED"
        hits = tuple(i["target_id"] for i in goals if judged and not i["reason"])
        steps.append(Attempt(rev, attempt, s["signature"], g["status"], g["reason"],
                             Funds(**s["cost"]), charges, targets, hits, ambiguous, judged))
    last = steps[-1]
    ref = archive.path.parent.parent / f"admission-v{last.revision}-t{last.attempt_id}.json"
    source = json.loads(read_proof(ref, row["artifacts"].get(str(ref), "")))
    if (source["steps"] != raw or source["slot"]["pick"] != json.loads(json.dumps(asdict(pick)))
            or source["plan"] != json.loads(json.dumps(asdict(plan)))):
        raise ValueError("unbound task or plan")
    original = [c for step in steps for c in step.charges]
    events: list[Charge] = []
    for event in row["events"]:
        request = Charge(**event["request"])
        if request.task_id != archive.task_id:
            raise ValueError("foreign ledger event")
        if event["state"] == "charged":
            if request in events or (len(events) >= len(original) and (
                    request.revision != last.revision or request.attempt_id != last.attempt_id)):
                raise ValueError("duplicate or stale worker event")
            events.append(request)
        if event["state"] in {"started", "completed", "failed", "not_started"} and request not in events:
            raise ValueError("unfunded event")
    if (events or last.status == "ADMITTED") and events[:len(original)] != original:
        raise ValueError("admission event mismatch")
    costs = Counter(c.resource for c in events)
    if not events and last.status != "ADMITTED":
        costs.update(c.resource for step in steps for c in step.charges)
    if costs != Counter(row["spent"]):
        raise ValueError("wrong task costs")
    admitted = last.status == "ADMITTED"
    if admitted != ("ready" in source):
        raise ValueError("inconsistent admission")
    family = source["ready"]["sample"]["placement"]["family_id"] if admitted else ""
    if admitted and not family:
        raise ValueError("missing family")
    sent = any(e["state"] == "started" and e["request"]["resource"] == "drc"
               and e["request"]["purpose"].startswith("candidate") for e in row["events"])
    complete = archive.status == "SIMULATED_PASS" and row["verdict"]["task_complete"] is True
    reference = row.get("reference_passed")
    if reference is not None and type(reference) is not bool:
        raise ValueError("invalid reference outcome")
    return TaskFacts(archive.task_id, pick.cell.cell_id, archive, tuple(steps), row["spent"],
                     family, sent, complete, reference)


def summarize_batch(plan: BatchPlan, archives: tuple[TaskArchive, ...]) -> CoverageReport:
    """The archive already carries admission steps and the per-task Runtime ledger."""
    by_id = {a.task_id: a for a in archives}
    if (len(by_id) != len(archives) or len(plan.selected) != len(archives)
            or set(by_id) != {p.seed.task_id for p in plan.selected}):
        raise ValueError("missing, repeated or unexpected task")
    return CoverageReport(plan, tuple(_facts(plan, p, by_id[p.seed.task_id]) for p in plan.selected))
