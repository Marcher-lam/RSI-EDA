"""R01: classify a real repair task from the image's own initial report."""

from dataclasses import dataclass
from typing import Literal, Protocol

from rsi_eda.block.baseline import FallbackMode
from rsi_eda.core.geometry import Rect
from rsi_eda.gates.g2 import Policy, Strategy
from rsi_eda.gates.locations import Location
from rsi_eda.runtime.binding import MarkerFact

InitialStatus = Literal["READY", "NO_REPAIR", "TARGET_UNCLEAR", "UNVERIFIED"]
Fallback = Literal["original"] | FallbackMode


class OriginalView(Protocol):
    """Read-back identity of the immutable original image."""

    @property
    def sha256(self) -> str: ...


class MarkerView(Protocol):
    """One normalized position of a complete report.

    ``layer`` and ``datatype`` name the checked layer; a report that does not
    say gives None, and nothing may then be bound to that layer.
    """

    @property
    def rule(self) -> str: ...

    @property
    def key(self) -> str: ...

    @property
    def multiplicity(self) -> int: ...

    @property
    def bounds(self) -> Rect | None: ...

    @property
    def layer(self) -> int | None: ...

    @property
    def datatype(self) -> int | None: ...


class InitialReport(Protocol):
    """Read-only view of the complete report of the image a task starts from.

    ``DrcEvidence`` satisfies it directly. ``markers`` is None whenever the
    report gives no valid count; it must never be read as zero violations.
    """

    @property
    def status(self) -> str: ...

    @property
    def reason(self) -> str: ...

    @property
    def verification_id(self) -> str: ...

    @property
    def report_sha256(self) -> str | None: ...

    @property
    def markers(self) -> tuple[MarkerView, ...] | None: ...


@dataclass(frozen=True)
class TaskTarget:
    """One declared target: a rule, an optional window and its marker count.

    ``window`` and ``count`` are the evidence that singles the target out
    among every position of the same rule.
    """

    target_id: str
    rule: str
    window: Rect | None = None
    count: int = 1


@dataclass(frozen=True, kw_only=True)
class Assignment:
    """What the task fixes before any candidate is seen."""

    experience: Literal["empty"]
    strategy: Strategy = "target_strict"
    targets: tuple[TaskTarget, ...] = ()
    fallback: Fallback = "original"

    def __post_init__(self) -> None:
        if self.experience != "empty":
            raise ValueError(
                "experience views other than the empty store are not supported"
            )
        if self.strategy == "target_strict" and not self.targets:
            raise ValueError("target_strict requires declared targets")


@dataclass(frozen=True)
class LocatedTarget:
    target_id: str
    rule: str
    locations: tuple[Location, ...]
    count: int


@dataclass(frozen=True)
class InitialState:
    """How a repair task may start. Nothing here is a repair result."""

    status: InitialStatus
    reason: str
    original_sha256: str
    fallback: Fallback
    baseline: tuple[MarkerFact, ...]
    targets: tuple[LocatedTarget, ...] = ()
    absent: tuple[str, ...] = ()
    policy: Policy | None = None
    verification_id: str | None = None
    report_sha256: str | None = None

    @property
    def repairable(self) -> bool:
        return self.status == "READY"


def _facts(markers: tuple[MarkerView, ...]) -> tuple[MarkerFact, ...]:
    """Every old position with its multiplicity, merged per rule and key."""
    merged: dict[tuple[str, str], int] = {}
    for marker in markers:
        position = (marker.rule, marker.key)
        merged[position] = merged.get(position, 0) + marker.multiplicity
    return tuple(
        MarkerFact(rule, key, count) for (rule, key), count in sorted(merged.items())
    )


def _contained(window: Rect, marker: MarkerView) -> bool:
    bounds = marker.bounds
    return (
        bounds is not None
        and window.x0 <= bounds.x0
        and bounds.x1 <= window.x1
        and window.y0 <= bounds.y0
        and bounds.y1 <= window.y1
    )


def _overlaps(window: Rect, marker: MarkerView) -> bool:
    bounds = marker.bounds
    return (
        bounds is not None
        and window.x0 < bounds.x1
        and bounds.x0 < window.x1
        and window.y0 < bounds.y1
        and bounds.y0 < window.y1
    )


def classify_task(
    original: OriginalView, report: InitialReport, assignment: Assignment
) -> InitialState:
    targets = assignment.targets

    def state(
        status: InitialStatus,
        reason: str,
        baseline: tuple[MarkerFact, ...],
        located: tuple[LocatedTarget, ...] = (),
        absent: tuple[str, ...] = (),
        policy: Policy | None = None,
    ) -> InitialState:
        return InitialState(
            status,
            reason,
            original.sha256,
            assignment.fallback,
            baseline,
            located,
            absent,
            policy,
            report.verification_id,
            report.report_sha256,
        )

    markers = report.markers
    if markers is None:
        return state(
            "UNVERIFIED",
            f"missing complete report: {report.reason or 'no markers'}",
            (),
        )
    if report.status != "VERIFIED":
        return state(
            "UNVERIFIED", f"{report.status.lower()} report: {report.reason}", ()
        )
    baseline = _facts(markers)
    if not markers:
        return state(
            "NO_REPAIR",
            "nothing to repair: layout clean",
            baseline,
            absent=tuple(target.target_id for target in targets),
        )

    located: list[LocatedTarget] = []
    absent: list[str] = []
    unclear: list[str] = []
    owner: dict[Location, str] = {}

    def stop(target: TaskTarget, detail: str) -> None:
        unclear.append(f"{target.target_id} {target.rule} {detail}")

    for target in targets:
        same_rule = [marker for marker in markers if marker.rule == target.rule]
        unplaced = sorted(
            marker.key for marker in same_rule if marker.bounds is None
        )
        if unplaced:
            # A same-rule position that cannot be placed may be the target.
            stop(target, "position unknown at " + ", ".join(unplaced))
            continue
        candidates = same_rule
        window = target.window
        if window is not None:
            inside = [marker for marker in same_rule if _contained(window, marker)]
            straddling = sorted(
                marker.key
                for marker in same_rule
                if marker not in inside and _overlaps(window, marker)
            )
            if straddling:
                # Neither clearly inside nor outside: not the target's absence.
                stop(target, "straddles window at " + ", ".join(straddling))
                continue
            candidates = inside
        if not candidates:
            absent.append(target.target_id)
            continue
        keys = sorted({marker.key for marker in candidates})
        count = sum(marker.multiplicity for marker in candidates)
        if count != target.count:
            stop(target, f"expected {target.count} found {count} at " + ", ".join(keys))
            continue
        located.append(
            LocatedTarget(
                target.target_id,
                target.rule,
                tuple(Location(target.rule, key) for key in keys),
                count,
            )
        )
        for key in keys:
            location = Location(target.rule, key)
            held = owner.setdefault(location, target.target_id)
            if held != target.target_id:
                # One marker must not pay for two declared targets.
                unclear.append(
                    f"{held} and {target.target_id} share {target.rule} {key}"
                )
    if unclear:
        return state("TARGET_UNCLEAR", "target unclear: " + "; ".join(unclear), baseline)
    if targets and not located:
        return state(
            "NO_REPAIR",
            f"nothing to repair: target absent {', '.join(absent)}",
            baseline,
            absent=tuple(absent),
        )
    locations = tuple(
        dict.fromkeys(location for item in located for location in item.locations)
    )
    policy = Policy(assignment.strategy, targets=locations)
    return state("READY", "", baseline, tuple(located), tuple(absent), policy)
