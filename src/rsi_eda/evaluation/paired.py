"""Left join per-attempt rows to the registered E2 positions."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean

from rsi_eda.evaluation.budgets import Resources
from rsi_eda.evaluation.manifest import FrozenPlan
from rsi_eda.evaluation.pair_plan import Pair
from rsi_eda.evaluation.rows import ResultRow


@dataclass(frozen=True)
class Slot:
    arm: str
    attempts: tuple[ResultRow, ...]
    last: ResultRow | None
    reason: str
    cost: Resources | None


@dataclass(frozen=True)
class PairResult:
    pair: Pair
    slots: tuple[Slot, Slot]
    values: tuple[float | None, float | None]
    difference: float | None
    missing: tuple[str, ...]


@dataclass(frozen=True)
class ArmSummary:
    arm: str
    planned: int
    needed: int
    no_repair: int
    success: int
    failed: int
    invalid: int
    per_plan: float
    per_needed: float | None
    invalid_rate: float
    partial: int
    known_cost: Resources
    unknown: int

    @property
    def needed_rate(self) -> float:
        return self.needed / self.planned

    @property
    def failure_rate(self) -> float:
        return self.failed / self.planned

    @property
    def no_repair_rate(self) -> float:
        return self.no_repair / self.planned


@dataclass(frozen=True)
class BlockSummary:
    block: str
    differences: tuple[float, ...]
    mean: float | None
    spread: float | None


@dataclass(frozen=True)
class PairedReport:
    pairs: tuple[PairResult, ...]
    arms: tuple[ArmSummary, ArmSummary]
    blocks: tuple[BlockSummary, ...]
    effective: int
    mean_difference: float | None

    @property
    def paired_rate(self) -> float:
        return self.effective / len(self.pairs)


def _arm(arm: str, slots: tuple[Slot, ...]) -> ArmSummary:
    planned = len(slots)
    valid = [s.last for s in slots if not s.reason and s.last]
    clean = sum(r.task_result == "no_repair" for r in valid)
    needed = len(valid) - clean
    # Under block_progress only a completed repair clears the whole block.
    success = sum(r.cleared is True for r in valid)
    invalid = planned - len(valid)
    known = Resources()
    for slot in slots:
        for row in slot.attempts:
            if row.cost is not None:
                known += row.cost
    return ArmSummary(arm, planned, needed, clean, success, needed - success, invalid,
                      success / planned, success / needed if needed else None, invalid / planned,
                      sum(r.partial is True for r in valid), known, sum(s.cost is None for s in slots))


def _slot(arm: str, rows: list[ResultRow]) -> Slot:
    if not rows:
        return Slot(arm, (), None, "missing planned position", None)
    attempts = tuple(sorted(rows, key=lambda row: row.technical_attempt))
    if len({r.technical_attempt for r in attempts}) != len(attempts):
        raise ValueError("duplicate technical attempt")
    total = Resources()
    damaged = ""
    last = attempts[-1]
    for number, row in enumerate(attempts, 1):
        if row.technical_attempt != number or row.attempt.scope.spent != total:
            return Slot(arm, attempts, None, "incomplete retry chain", None)
        if row.attempt.retry != (row is not last):
            return Slot(arm, attempts, None, "unresolved or unauthorized retry", None)
        if row.cost is None:
            return Slot(arm, attempts, last, row.stop_reason or "unknown charges", None)
        if row is not last:
            if row.attempt.status != "infrastructure":
                raise ValueError("retry without a registered technical failure")
            # A rebuilt row can truthfully describe a damaged early receipt.
            # The stale version of that row was already rejected by row.verify.
            try:
                row.attempt.verify()
            except (OSError, ValueError, TypeError, LookupError, AttributeError) as exc:
                damaged = f"attempt {number}: {row.stop_reason or exc}"
        total += row.cost
    reason = damaged or ("" if last.validity == "valid" else last.stop_reason or "invalid position")
    if any(used > issue for used, issue in zip(total.quotas(), last.attempt.scope.limit.quotas())):
        reason = "cumulative spend exceeds this position's budget"
    return Slot(arm, attempts, last, reason, total)


def _pair(pair: Pair, left: Slot, right: Slot) -> PairResult:
    wide = left.last.score if left.last and not left.reason else None
    drs = right.last.score if right.last and not right.reason else None
    missing = tuple(f"{s.arm}: {s.reason}" for s in (left, right) if s.reason)
    diff = drs - wide if wide is not None and drs is not None else None
    return PairResult(pair, (left, right), (wide, drs), diff, missing)


def _block(name: str, pairs: tuple[PairResult, ...]) -> BlockSummary:
    values = tuple(p.difference for p in pairs if p.pair.block == name and p.difference is not None)
    return BlockSummary(name, values, fmean(values) if values else None,
                        max(values) - min(values) if len(values) > 1 else None)


def summarize_pairs(plan: FrozenPlan, rows: tuple[ResultRow, ...]) -> PairedReport:
    plan.audit()
    if plan.profile.primary != "score":
        raise ValueError("unsupported registered primary metric")
    positions = {(pair.pair_id, arm.arm): (pair, index) for pair in plan.plan.pairs
                 for index, arm in enumerate(plan.plan.arms)}
    groups: dict[tuple[str, str], list[ResultRow]] = defaultdict(list)
    for row in rows:
        scope = row.attempt.scope
        if positions.get((row.pair_id, row.arm)) != (scope.pair, scope.index):
            raise ValueError("unplanned position")
        row.verify(plan)
        groups[row.pair_id, row.arm].append(row)
    w, d = (arm.arm for arm in plan.plan.arms)
    pairs = tuple(_pair(p, _slot(w, groups[p.pair_id, w]), _slot(d, groups[p.pair_id, d]))
                  for p in plan.plan.pairs)
    blocks = tuple(_block(name, pairs) for name in plan.plan.allocation.blocks)
    means = [b.mean for b in blocks if b.mean is not None]
    arms = (_arm(w, tuple(p.slots[0] for p in pairs)), _arm(d, tuple(p.slots[1] for p in pairs)))
    return PairedReport(pairs, arms, blocks, sum(p.difference is not None for p in pairs),
                        fmean(means) if means else None)
