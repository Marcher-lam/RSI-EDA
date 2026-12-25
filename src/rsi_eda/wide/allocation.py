"""Pure planning over a sealed previous batch. Reservations never book actual use."""
import re
from collections import Counter
from dataclasses import asdict, dataclass

from rsi_eda.wide.explore import Cell, CellProposals
from rsi_eda.wide.seeding import Sample, SeedTable, Slot, assign


@dataclass(frozen=True)
class Funds:
    generation: int = 0
    baseline: int = 0
    initial: int = 0
    candidate: int = 0
    settlement: int = 0
    api: int = 0

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 0 for v in asdict(self).values()):
            raise ValueError("invalid budget")

    def __add__(self, other: "Funds") -> "Funds":
        return Funds(**{k: v + getattr(other, k) for k, v in asdict(self).items()})

    def fits(self, limit: "Funds") -> bool:
        return all(v <= getattr(limit, k) for k, v in asdict(self).items())


@dataclass(frozen=True)
class Previous:
    facts: tuple[str, ...]
    independent: tuple[tuple[str, int], ...]
    propositions: tuple[str, ...]
    commit: str
    snapshot_digest: str


@dataclass(frozen=True)
class Demand:
    cell: Cell
    kind: str
    category: str
    base: int
    goal: int
    cost: Funds
    baseline_sha256: str | None = None


@dataclass(frozen=True)
class Policy:
    batch_id: str
    root: int
    sampler_version: str
    batch_size: int
    max_revisions: int
    workers: int
    categories: tuple[tuple[str, int], ...]
    demands: tuple[Demand, ...]


@dataclass(frozen=True)
class Pick:
    cell: Cell
    reason: str
    seed: Sample
    reserved: Funds


@dataclass(frozen=True)
class Skip:
    cell: Cell
    reason: str


@dataclass(frozen=True)
class BatchPlan:
    previous: Previous
    policy: Policy
    archive: str
    remaining: Funds
    selected: tuple[Pick, ...]
    skipped: tuple[Skip, ...]
    seeds: SeedTable
    reserved: Funds
    spent: Funds


def plan_batch(previous: Previous, cells: CellProposals, policy: Policy, remaining: Funds) -> BatchPlan:
    quotas = (policy.batch_size, policy.max_revisions, policy.workers,
              *(n for _, n in previous.independent), *(n for _, n in policy.categories),
              *(n for d in policy.demands for n in (d.base, d.goal)))
    if (any(type(n) is not int or n < 0 for n in quotas) or policy.workers < 1
            or not 1 <= policy.batch_size <= 999999
            or len(dict(previous.independent)) != len(previous.independent)
            or len(dict(policy.categories)) != len(policy.categories)
            or not previous.commit or not re.fullmatch("[0-9a-f]{64}", previous.snapshot_digest)
            or not re.fullmatch("[0-9a-f]{64}", cells.archive)
            or len(set(cells.approved + cells.pending)) != len(cells.approved + cells.pending)
            or any(d.base > d.goal or d.category not in dict(policy.categories)
                   or d.kind not in ("mechanism", "transfer") for d in policy.demands)):
        raise ValueError("inconsistent frozen batch inputs")
    counts = Counter(dict(previous.independent))
    demands = {d.cell: d for d in policy.demands}
    if len(demands) != len(policy.demands):
        raise ValueError("duplicate demand")
    if any(min(d.cost.generation, d.cost.initial, d.cost.candidate, d.cost.settlement) < 1
           for d in policy.demands):
        raise ValueError("incomplete reservation cost")
    if any(d.cost.baseline == 0 and not re.fullmatch("[0-9a-f]{64}", d.baseline_sha256 or "")
           for d in policy.demands):
        raise ValueError("baseline reservation or verified cache required")
    held = Funds()
    skipped = [Skip(c, "pending") for c in cells.pending]
    skipped.extend(Skip(c, "unplanned") for c in cells.approved if c not in demands)
    # Positive base quotas are pre-registered by Runtime independently of Explore.
    eligible = set(cells.approved) | {d.cell for d in policy.demands if d.base > 0}
    eligible.difference_update(cells.pending)
    skipped.extend(Skip(c, "not_approved") for c in demands
                   if c not in eligible and c not in cells.pending)
    pool = [d for d in policy.demands if d.cell in eligible]
    chosen: list[tuple[Demand, str]] = []

    def fill(candidates: list[Demand], limit: int, reason: str) -> None:
        nonlocal held

        def gap(d: Demand) -> int:
            return (d.base if reason == "base" else d.goal) - counts[d.cell.cell_id]

        for _ in range(min(limit, policy.batch_size - len(chosen))):
            affordable = (d for d in candidates if (held + d.cost).fits(remaining))
            best = min(affordable, key=lambda d: (-gap(d), d.cell.cell_id), default=None)
            if best is None or gap(best) <= 0:
                break
            held += best.cost
            chosen.append((best, reason))
            counts[best.cell.cell_id] += 1

    fill(pool, policy.batch_size, "base")
    for category, cap in policy.categories:
        fill([d for d in pool if d.category == category], cap, "gap")
    for item in pool:
        if counts[item.cell.cell_id] < item.goal:
            reason = "batch_full" if len(chosen) == policy.batch_size else "category_cap"
            if reason != "batch_full" and not (held + item.cost).fits(remaining):
                reason = "budget"
            skipped.append(Skip(item.cell, reason))
        elif not any(d == item for d, _ in chosen):
            skipped.append(Skip(item.cell, "covered"))
    seeds = assign((Slot(i, d.kind) for i, (d, _) in enumerate(chosen, 1)),
                   policy.root, policy.sampler_version, policy.batch_id)
    picks = tuple(Pick(d.cell, reason, seed, d.cost)
                  for (d, reason), seed in zip(chosen, seeds.rows))
    return BatchPlan(previous, policy, cells.archive, remaining, picks,
                     tuple(sorted(skipped, key=lambda s: s.cell.cell_id)), seeds, held, Funds())
