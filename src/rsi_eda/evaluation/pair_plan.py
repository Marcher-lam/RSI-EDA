"""Freeze E2 pairs for two learning routes on the same RSI-EDA build."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256

from rsi_eda import SYSTEM_NAME
from rsi_eda.evaluation.budgets import AllocationLedger, allocate_budget
from rsi_eda.evaluation.splits import SplitAudit


@dataclass(frozen=True)
class Arm:
    system: str
    arm: str
    build: str
    actor: str
    backend: str
    retrieval: str
    policy: str = "block_progress"
    skills: bool = False

    @property
    def label(self) -> str:
        return self.arm


@dataclass(frozen=True)
class Order:
    benchmark: str
    seeds: tuple[int, ...]
    first: tuple[int, ...]
    seed_scope: str
    service: str


@dataclass(frozen=True)
class Pair:
    pair_id: str
    block: str
    input_digest: str
    repeat: int
    seed: int
    order: tuple[int, int]


@dataclass(frozen=True)
class PairPlan:
    experiment: str
    split: SplitAudit
    arms: tuple[Arm, Arm]
    allocation: AllocationLedger
    order: Order
    pairs: tuple[Pair, ...]

    @property
    def denominator(self) -> int:
        return len(self.pairs)


def _immutable(value: object) -> bool:
    """Reject arrays or mutable fields retained by an otherwise frozen record."""
    if value is None or type(value) in (str, int, bool):
        return True
    if type(value) is tuple:
        return all(_immutable(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return (getattr(type(value), "__dataclass_params__").frozen is True
                and all(_immutable(getattr(value, f.name)) for f in fields(value)))
    return False


def plan_pairs(experiment: str, split: SplitAudit, arms: tuple[Arm, Arm],
               allocation: AllocationLedger, repeats: int, order: Order) -> PairPlan:
    if not _immutable((experiment, split, arms, allocation, order)):
        raise ValueError("immutable plan inputs required")
    expected = ((SYSTEM_NAME, "continue_wide"), (SYSTEM_NAME, "paired_drs"))
    if experiment != "E2" or tuple((a.system, a.arm) for a in arms) != expected:
        raise ValueError("invalid E2 arms")
    split.verify()
    blocks = tuple(b for b in split.materials if b.split == "evaluation")
    if (not split.allowed or not blocks or tuple(b.name for b in blocks) != allocation.blocks
            or any(b.material.source.origin != "evaluation" for b in blocks)):
        raise ValueError("split or block mismatch")
    bills = tuple(share.source for share in allocation.shares)
    if (tuple(a.label for a in arms) != tuple(bill.arm for bill in bills)
            or type(repeats) is not int or repeats != allocation.policy.repeats
            or allocate_budget(allocation.mode, bills, allocation.blocks,
                               allocation.policy) != allocation):
        raise ValueError("allocation mismatch")
    if (not order.benchmark.strip() or not order.service.strip()
            or order.seed_scope not in ("actor_only", "model")
            or len(order.seeds) != repeats or len(order.first) != repeats
            or any(type(i) is not int or i not in (0, 1) for i in order.first)
            or any(type(seed) is not int or seed < 0 for seed in order.seeds)
            or abs(sum(order.first) * 2 - repeats) > 1):
        raise ValueError("invalid seed or unbalanced order")
    wide, drs = bills
    conflicts = []
    if not re.fullmatch("[0-9a-f]{64}", wide.prefix) or wide.prefix != drs.prefix:
        conflicts.append("prefix")
    if wide.increment != drs.increment:
        conflicts.append("increment")
    if any(a.skills is not False for a in arms):
        conflicts.append("skills")
    left, right = arms
    for field in ("build", "actor", "backend", "retrieval", "policy"):
        value = getattr(left, field)
        if (not isinstance(value, str) or not value.strip() or value != getattr(right, field)
                or field == "build" and not re.fullmatch("[0-9a-f]{64}", value)):
            conflicts.append(field)
    if conflicts:
        raise ValueError("conflicts: " + ", ".join(conflicts))
    pairs: list[Pair] = []
    for index, block in enumerate(blocks):
        for repeat, (seed, start) in enumerate(zip(order.seeds, order.first), 1):
            first = start ^ (index % 2)
            digest = block.material.input_digest
            key = (experiment, order.benchmark, block.name, digest, allocation.mode, repeat)
            identity = sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
            pairs.append(Pair(identity, block.name, digest, repeat, seed, (first, 1 - first)))
    return PairPlan(experiment, split, arms, allocation, order, tuple(pairs))
