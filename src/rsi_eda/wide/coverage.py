"""Read immutable W09/W10 envelopes in planned order, without running a worker."""
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from rsi_eda.actor.request import decode
from rsi_eda.actor.session import Message, Request
from rsi_eda.gates.g2 import Policy, judge
from rsi_eda.gates.locations import Location
from rsi_eda.runtime.binding import ActionRecord, MarkerFact, Verification
from rsi_eda.runtime.budget import Charge
from rsi_eda.wide.allocation import BatchPlan, Funds, Pick
from rsi_eda.wide.workers import TaskArchive, archive_locations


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
    run_id: str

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


_FINISHED = (["denied"], ["reserved", "cancelled"], ["reserved", "charged", "not_started"],
             ["reserved", "charged", "started", "completed"], ["reserved", "charged", "started", "failed"])


def _events(row: dict[str, Any], source: dict[str, Any], steps: list[Attempt],
            batch: str) -> dict[Charge, list[str]]:
    original = [c for step in steps for c in step.charges]
    origin = Charge(**source["slot"]["binding"]["charge"])
    identity = (origin.run_id, batch, row["task_id"])
    states: dict[Charge, list[str]] = {}
    charged = []
    for event in row["events"]:
        request = Charge(**event["request"])
        states.setdefault(request, []).append(event["state"])
        if event["state"] == "charged":
            charged.append(request)
    last = steps[-1]
    if (not origin.run_id or not batch or len({c.event_id for c in states}) != len(states)
            or any((c.run_id, c.batch_id, c.task_id) != identity or not c.event_id
                   for c in [origin, *original, *states])
            or any(sequence not in _FINISHED for sequence in states.values())
            or any((c.revision, c.attempt_id) != (last.revision, last.attempt_id)
                   for c in states if c not in original and c.purpose not in ("initial", "baseline"))):
        raise ValueError("incomplete or foreign worker event")
    # Non-isolated W10 has no worker ledger when admission fails.
    if not states and last.status != "ADMITTED":
        charged = original
    if (charged[:len(original)] != original or Counter(c.resource for c in charged) != Counter(row["spent"])
            or any(c.resource == "drc" and c.purpose in ("initial", "baseline") for c in charged[len(original):])):
        raise ValueError("admission event or charge mismatch")
    return states


def _stop(row: dict[str, Any], states: dict[Charge, list[str]]) -> None:
    decision = row.get("decision") or {}
    body = decision.get("request") or {}
    if (decision.get("outcome") != "ANSWERED" or decision.get("state") != "completed"
            or body.get("phase") != "act" or not body.get("messages") or row.get("candidate")
            or any(c.purpose.startswith("candidate-") for c in states)):
        raise ValueError("missing or contradictory stop decision")
    request = Request(frozen=decision["frozen"], phase="act", grammar=body.get("grammar"),
                      messages=tuple(Message(**m) for m in body["messages"]))
    shown = json.loads(request.messages[-1].content)
    stop = decode(json.loads(decision["response"]), "act")
    asked = decision.get("decision") or {}
    if (stop.kind != "stop" or asked.get("kind") != "stop" or asked.get("reason") != stop.reason
            or shown.get("task_id") != row["task_id"] or shown.get("mode") != "wide"
            or body["digest"] != request.digest or not any(
                c.resource == "api" and c.purpose == "wide-act" and c.event_id == decision["event_id"]
                and c.input_digest == request.digest and seq[-1] == "completed" for c, seq in states.items())):
        raise ValueError("unbound stop decision")


def _marker_key(raw: str) -> str:
    # Same undirected spacing pair as the sealed W16/W17 observation.
    edges = re.findall(r"\((-?\d+),(-?\d+);(-?\d+),(-?\d+)\)", raw)
    if len(edges) != 2:
        raise ValueError("invalid candidate marker")
    return repr(sorted(tuple(sorted(((int(x), int(y)), (int(u), int(v))))) for x, y, u, v in edges))


def _success(row: dict[str, Any], source: dict[str, Any], states: dict[Charge, list[str]]) -> bool:
    if not all(row.get(k) for k in ("candidate", "verification", "action", "verdict")):
        raise ValueError("missing candidate")
    candidate = row["candidate"]
    charge = Charge(**candidate["charge"])
    parent = source["ready"]["parent"]
    before = parent["report"]
    action = row["action"]
    proof = row["artifacts"]
    if (charge.resource != "drc" or charge.input_digest != candidate["gds_sha256"]
            or charge.purpose != f"candidate-{action['number']}-{action['parent']}"
            or states.get(charge, []) != _FINISHED[3] or action["parent"] != before["gds_sha256"]
            or any(proof.get(candidate[k]) != candidate[k + "_sha256"] for k in ("report", "gds"))):
        raise ValueError("unbound or unfinished candidate")
    read_proof(Path(candidate["gds"]), candidate["gds_sha256"])
    path = Path(candidate["report"])
    report = json.loads(read_proof(path, candidate["report_sha256"]))
    events = path.with_name("events.json")
    if json.loads(read_proof(events, proof.get(str(events), ""))) != [
            e for e in row["events"] if e["request"] == candidate["charge"]]:
        raise ValueError("candidate event mismatch")
    path = path.with_name("verification.json")
    saved = json.loads(read_proof(path, proof.get(str(path), "")))
    raw = row["verification"]
    act = ActionRecord(**saved["action"])
    policy = parent["policy"]
    rule, = report["rules"]
    if (raw["status"] != "VERIFIED" or raw["verification_id"] != candidate["report_sha256"]
            or raw["candidate_facts"] != [asdict(MarkerFact(rule["name"], _marker_key(m), 1))
                                          for m in report["markers"]]
            or report["charge"] != asdict(charge) or report["scope"] != "full" or report["exit_code"] != 0
            or report["gds"] != charge.input_digest or report["after_sha256"] != charge.input_digest
            or report["markers"] != candidate["markers"] or raw != saved["verification"]
            or policy != saved["policy"] or act.inputs != json.dumps(action, sort_keys=True)
            or act.parent_digest != action["parent"] or act.sha256 != raw["action_sha256"]
            or act.revision != raw["revision"] or act.revision != sha256(act.inputs.encode()).hexdigest()
            or raw["candidate_digest"] != charge.input_digest or raw["parent_digest"] != action["parent"]
            or raw["parent_gds_sha256"] != before["gds_sha256"]
            or raw["parent_report_sha256"] != before["report_sha256"]
            or raw["candidate_path"] != candidate["gds"] or raw["report_path"] != candidate["report"]
            or raw["report_sha256"] != candidate["report_sha256"]):
        raise ValueError("candidate proof mismatch")
    facts = {k: tuple(MarkerFact(**f) for f in raw[k]) for k in ("parent_facts", "candidate_facts")}
    assigned = policy["assigned"]
    gate = Policy(policy["strategy"], tuple(Location(**x) for x in policy["targets"]),
                  None if assigned is None else tuple(Location(**x) for x in assigned))
    result = judge(Verification(**{**raw, **facts}), gate)
    expected = asdict(replace(result, delta=None))
    if result.delta:
        expected["delta"] = {name: archive_locations(items) for name, items in vars(result.delta).items()}
    if not result.advance or json.loads(json.dumps(expected)) != row["verdict"]:
        raise ValueError("candidate verdict mismatch")
    return result.task_complete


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
    states = _events(row, source, steps, plan.policy.batch_id)
    if archive.status == "STOPPED":
        _stop(row, states)
    admitted = last.status == "ADMITTED"
    if admitted != ("ready" in source):
        raise ValueError("inconsistent admission")
    family = source["ready"]["sample"]["placement"]["family_id"] if admitted else ""
    if admitted and not family:
        raise ValueError("missing family")
    sent = any(e["state"] == "started" and e["request"]["resource"] == "drc"
               and e["request"]["purpose"].startswith("candidate") for e in row["events"])
    if archive.status == "SIMULATED_PASS" and (not admitted or not sent):
        raise ValueError("candidate not sent")
    complete = archive.status == "SIMULATED_PASS" and _success(row, source, states)
    reference = row.get("reference_passed")
    if reference is not None and type(reference) is not bool:
        raise ValueError("invalid reference outcome")
    return TaskFacts(archive.task_id, pick.cell.cell_id, archive, tuple(steps), row["spent"],
                     family, sent, complete, reference, source["slot"]["binding"]["charge"]["run_id"])


def summarize_batch(plan: BatchPlan, archives: tuple[TaskArchive, ...]) -> CoverageReport:
    """The archive already carries admission steps and the per-task Runtime ledger."""
    by_id = {a.task_id: a for a in archives}
    if (len(by_id) != len(archives) or len(plan.selected) != len(archives)
            or set(by_id) != {p.seed.task_id for p in plan.selected}):
        raise ValueError("missing, repeated or unexpected task")
    tasks = tuple(_facts(plan, p, by_id[p.seed.task_id]) for p in plan.selected)
    if len({t.run_id for t in tasks}) > 1:
        raise ValueError("archives from different runs")
    return CoverageReport(plan, tasks)
