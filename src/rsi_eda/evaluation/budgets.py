"""Pre-allocated repair limits and exploration costs, in separate units."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Resources:
    api: int = 0
    seconds: int = 0
    drc: int = 0
    attempts: int = 0
    preview: int = 0
    measure: int = 0
    sanity: int = 0
    drc_started: int = 0
    drc_completed: int = 0

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 0 for n in self.units()):
            raise ValueError("invalid resource or overdraft")

    def units(self) -> tuple[int, ...]:
        return (self.api, self.seconds, self.drc, self.attempts, self.preview,
                self.measure, self.sanity, self.drc_started, self.drc_completed)

    def check_drc(self) -> None:
        """Observations describe charged checks, never additional allowances."""
        if not self.drc_completed <= self.drc_started <= self.drc:
            raise ValueError("inconsistent DRC completion, start or charge")

    def quotas(self) -> tuple[int, ...]:
        """Launch and completion observations do not consume extra DRC units."""
        return self.api, self.seconds, self.drc, self.attempts, self.preview, self.measure, self.sanity

    def __add__(self, other: Resources) -> Resources:
        return Resources(*(x + y for x, y in zip(self.units(), other.units())))

    def __sub__(self, other: Resources) -> Resources:
        return Resources(*(x - y for x, y in zip(self.quotas(), other.quotas())))

    def split(self, count: int) -> tuple[Resources, Resources]:
        return (Resources(*(x // count for x in self.units())),
                Resources(*(x % count for x in self.units())))


@dataclass(frozen=True)
class Exploration:
    arm: str
    prefix: str = ""
    reserved_prefix: Resources = Resources()
    spent_prefix: Resources | None = None
    increment: Resources = Resources()
    spent: Resources | None = None
    stalled: bool = False
    verified: bool = False
    empty: bool = False


@dataclass(frozen=True)
class Policy:
    limit: Resources
    repeats: int = 1
    refund_stalled: bool = False


@dataclass(frozen=True)
class Share:
    source: Exploration
    per_block: Resources
    remainder: Resources
    actual: Resources | None
    unused: Resources | None
    refund: Resources


@dataclass(frozen=True)
class AllocationLedger:
    mode: str
    policy: Policy
    blocks: tuple[str, ...]
    shares: tuple[Share, ...]
    execution_reserved: Resources
    execution_actual: Resources | None


def allocate_budget(mode: str, arms: tuple[Exploration, ...], blocks: tuple[str, ...],
                    policy: Policy) -> AllocationLedger:
    if mode not in ("equal_repair", "equal_total"):
        raise ValueError("unknown mode")
    if (not arms or not blocks or len(set(blocks)) != len(blocks)
            or any(not block.strip() for block in blocks)
            or type(policy.refund_stalled) is not bool
            or len({a.arm for a in arms}) != len(arms)
            or type(policy.repeats) is not int or policy.repeats < 1):
        raise ValueError("invalid allocation scope")
    policy.limit.check_drc()
    prefixes: dict[str, tuple[Resources, Resources | None]] = {}
    shares: list[Share] = []
    reserved = spent = Resources()
    missing = False
    for arm in arms:
        arm.increment.check_drc()
        arm.reserved_prefix.check_drc()
        if arm.spent_prefix is not None:
            arm.spent_prefix.check_drc()
        if arm.spent is not None:
            arm.spent.check_drc()
        if (arm.verified is not True or not arm.arm.strip()
                or type(arm.empty) is not bool or type(arm.stalled) is not bool
                or arm.prefix and not arm.prefix.strip()
                or arm.empty and (arm.prefix or arm.increment != Resources()
                                  or arm.spent != Resources())):
            raise ValueError("unverified source or nonzero empty source")
        prefix_spend = arm.spent_prefix
        if not arm.prefix:
            if arm.reserved_prefix != Resources() or prefix_spend not in (None, Resources()):
                raise ValueError("missing prefix identity")
            prefix_spend = Resources()
        if (arm.spent is None or prefix_spend is None) and mode == "equal_total":
            raise ValueError("missing cost")
        cost = arm.reserved_prefix, prefix_spend
        if arm.prefix in prefixes:
            if prefixes[arm.prefix] != cost:
                raise ValueError("conflicting prefix costs")
        else:
            prefixes[arm.prefix] = cost
            reserved += arm.reserved_prefix
            if prefix_spend is not None:
                spent += prefix_spend
        reserved += arm.increment
        # Check each known charge even when the other component is unavailable.
        prefix_balance = None if prefix_spend is None else arm.reserved_prefix - prefix_spend
        idle = None if arm.spent is None else arm.increment - arm.spent
        refund = (idle if idle is not None and arm.stalled and policy.refund_stalled
                  else Resources())
        if arm.spent is None or prefix_spend is None or prefix_balance is None or idle is None:
            missing = True
            unused = actual = None
        else:
            spent += arm.spent
            unused = prefix_balance + idle
            actual = prefix_spend + arm.spent
        # Returned credit stays outside the already assigned repair slots.
        if mode == "equal_total":
            pool = policy.limit - arm.reserved_prefix - arm.increment
            per_block, remainder = pool.split(len(blocks) * policy.repeats)
        else:
            per_block, remainder = policy.limit, Resources()
        shares.append(Share(arm, per_block, remainder, actual, unused, refund))
    return AllocationLedger(mode, policy, blocks, tuple(shares), reserved,
                            None if missing else spent)
