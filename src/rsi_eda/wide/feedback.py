"""Derive follow-up queues from sealed observations."""
from collections import Counter
from dataclasses import dataclass

from rsi_eda.gates.locations import Location
from rsi_eda.memory.request import canonical_digest
from rsi_eda.wide.allocation import Funds
from rsi_eda.wide.coverage import CoverageReport, read_archive
from rsi_eda.wide.mechanism_backend import Action


@dataclass(frozen=True)
class Claim:
    claim_id: str
    cell: str
    action: str
    excluded_rule: str


@dataclass(frozen=True)
class Policy:
    min_families: int
    transfer_after: int
    prior: tuple[tuple[str, int], ...] = ()
    prior_families: tuple[tuple[str, tuple[str, ...]], ...] = ()


@dataclass(frozen=True)
class Interaction:
    task: str
    cell: str
    target: Location
    action: Action
    added: Location
    count: int
    key: str
    novel: bool


@dataclass(frozen=True)
class Signal:
    task: str
    revision: int
    attempt: int
    queue: str
    reason: str
    cost: Funds
    source: str
    worker_spent: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class WorkQueues:
    sources: tuple[str, ...]
    policy: Policy
    claims: tuple[Claim, ...]
    interactions: tuple[Interaction, ...]
    disputes: tuple[tuple[str, str], ...]
    totals: tuple[tuple[str, int], ...]
    signals: tuple[Signal, ...]
    need_families: tuple[str, ...]
    transfer: tuple[str, ...]


def route_feedback(report: CoverageReport, claims: tuple[Claim, ...], policy: Policy) -> WorkQueues:
    if (policy.min_families < 1 or policy.transfer_after < 2
            or len(dict(policy.prior)) != len(policy.prior) or any(v < 1 for _, v in policy.prior)):
        raise ValueError("invalid feedback policy")
    signals = []
    successes: Counter[str] = Counter()
    observations = []
    disputes = []
    totals = Counter(dict(policy.prior))
    for task in report.tasks:
        row = read_archive(task.archive)
        for step in task.steps:
            if step.status == "UNVERIFIED":
                queue = "technical"
            elif step.status == "REJECTED":
                queue = "family" if step.reason == "duplicate" else "construction"
            else:
                continue
            signals.append(Signal(task.task_id, step.revision, step.attempt_id,
                                  queue, step.reason, step.cost, task.archive.digest))
        if not task.admitted:
            continue
        if task.completed:
            successes[task.cell] += 1
        if row["status"] not in {"REJECTED", "INVALID", "UNVERIFIED"}:
            continue
        step = task.steps[-1]
        worker_cost = Funds(api=task.spent.get("api", 0), candidate=task.spent.get("drc", 0)
                            - sum(s.cost.initial + s.cost.baseline for s in task.steps))
        physical = row["status"] == "REJECTED"
        reason = (row.get("error") or (row.get("verdict") or {}).get("reason")
                  or (row.get("decision") or {}).get("reason"))
        worker_spent = dict(task.spent, drc=worker_cost.candidate)
        signals.append(Signal(task.task_id, step.revision, step.attempt_id,
                              "conditions" if physical else "technical", reason or row["status"],
                              worker_cost, task.archive.digest, tuple(sorted(worker_spent.items()))))
        if not physical:
            continue
        verdict = row["verdict"]
        if verdict["decision"] != "REJECTED" or verdict["reason"] != "new_location":
            continue
        action = Action(**row["action"])
        delta = verdict["delta"]
        removed = {Location(i["rule"], i["key"]) for i in delta["removed"] if i["count"] > 0}
        # One addition may be paired with several removed targets of the same rule.
        counted: set[tuple[str, Location]] = set()
        for original, remaining in verdict["target_status"]:
            target = Location(**original)
            if remaining or target not in removed:
                continue
            for item in delta["added"]:
                added = Location(item["rule"], item["key"])
                count = item["count"]
                if type(count) is not int or count <= 0 or added == target:
                    raise ValueError("invalid added marker")
                key = canonical_digest((task.cell, target.rule, action.kind, added.rule))
                observations.append(Interaction(task.task_id, task.cell, target, action, added,
                                                count, key, key not in totals))
                if (key, added) not in counted:
                    totals[key] += count
                    counted.add((key, added))
                for claim in claims:
                    if (claim.cell, claim.action, claim.excluded_rule) == (task.cell, action.kind, added.rule):
                        disputes.append((claim.claim_id, task.task_id))
    historical = dict(report.plan.previous.independent)
    known = dict(policy.prior_families)
    if (len(known) != len(policy.prior_families) or any(
            len(set(ids)) != len(ids) or not all(ids) or len(ids) != historical.get(cell, 0)
            for cell, ids in known.items())):
        raise ValueError("inconsistent family history")
    needed = []
    for cell in report.cells:
        previous = historical.get(cell.cell, 0)
        current = len(cell.families)
        if cell.cell in known:
            count = len(set(known[cell.cell]).union(cell.families))
        elif max(previous, current) < policy.min_families <= previous + current:
            # Counts alone cannot distinguish a repeated family from a new one.
            raise ValueError("family identities required at coverage threshold")
        else:
            count = max(previous, current)
        if count < policy.min_families:
            needed.append(cell.cell)
    need = tuple(needed)
    transfer = tuple(c.cell for c in report.cells if successes[c.cell] >= policy.transfer_after)
    return WorkQueues(tuple(t.archive.digest for t in report.tasks), policy, claims,
                      tuple(observations), tuple(dict.fromkeys(disputes)), tuple(sorted(totals.items())),
                      tuple(signals), need, transfer)
