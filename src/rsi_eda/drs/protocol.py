"""Pre-register the controlled VIA enclosure experiment in integer DBU."""
from dataclasses import dataclass, field

from rsi_eda.core.geometry import Interval
from rsi_eda.drs.selection import Selection
from rsi_eda.memory.request import canonical_digest


@dataclass(frozen=True)
class Design:
    pair_id: str
    scope: Interval
    margins: tuple[int, int]
    interval: Interval
    variables: tuple[str, ...] = ("margin",)
    derived: tuple[str, ...] = ("via_x",)
    fixed: tuple[str, ...] = ("gap", "roles", "connections", "permissions", "neighborhood", "interval")
    expected: tuple[str, str] = ("violation", "violation")
    role: str = "right"
    delta: int = 3
    metric: str = "spacing_without_new_via"
    unit: str = "DBU"
    tolerance: int = 0
    gap: int = 4
    minimum: int = 7
    bundle: str = "controlled"
    tool: str = "recorded-w16"


@dataclass(frozen=True)
class Policy:
    retries: int = 0
    rebuilds: int = 0
    baseline: int = 0

    @property
    def required(self) -> int:
        return 4 + 2 * self.rebuilds + self.retries + self.baseline


@dataclass
class Ledger:
    limit: int
    spent: int = field(default=0, init=False)
    held: int = field(default=0, init=False)
    registration: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if type(self.limit) is not int or self.limit < 0:
            raise ValueError("invalid DRC budget")


@dataclass(frozen=True)
class PairPlan:
    selection: Selection
    design: Design
    policy: Policy
    identity: str
    reserved: int
    reason: str = ""

    @property
    def status(self) -> str:
        return "STALLED" if self.reason else "RESERVED"

    def verify(self) -> None:
        body = (self.selection, self.design, self.policy, self.reserved, self.reason)
        if self.reason or self.reserved != self.policy.required or canonical_digest(body) != self.identity:
            raise ValueError("stalled or changed registration")


def register_pair(selection: Selection, design: Design, policy: Policy, ledger: Ledger) -> PairPlan:
    d = design
    if (not d.pair_id.strip() or d.variables != ("margin",) or d.derived != ("via_x",)
            or d.fixed != ("gap", "roles", "connections", "permissions", "neighborhood", "interval")
            or len(d.expected) != 2 or set(d.expected) - {"clean", "violation"}
            or d.unit != "DBU" or d.metric != "spacing_without_new_via"
            or d.role != "right" or d.tool != "recorded-w16" or d.bundle != "controlled"
            or any(type(x) is not int or x < 0 for x in
                   (*d.margins, d.tolerance, d.gap, d.minimum, d.delta,
                    policy.retries, policy.rebuilds, policy.baseline))
            or not d.delta or not d.minimum or len(d.margins) != 2
            or not d.scope.lo <= d.margins[1] < d.margins[0] <= d.scope.hi):
        raise ValueError("invalid controlled VIA registration or scope")
    if ledger.registration is not None:
        raise ValueError("one ledger per controlled pair")
    required = policy.required
    short = required - min(selection.balance.drc, ledger.limit)
    reason = ""
    if selection.status != "SELECTED" or selection.claim is None:
        reason = ", ".join(selection.missing) or "no claim"
    elif short > 0:
        reason = f"drc:{short}"
    reserved = 0 if reason else required
    identity = canonical_digest((selection, design, policy, reserved, reason))
    if reserved:
        ledger.registration = identity
        ledger.held = reserved
    return PairPlan(selection, d, policy, identity, reserved, reason)
