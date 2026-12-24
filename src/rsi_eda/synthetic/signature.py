"""Flat-pair screening before G1 materialization."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Literal

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.synthetic.pair import Grant, Pair, PairCase, Target, Task


@dataclass(frozen=True, slots=True, kw_only=True)
class GridPolicy:
    """Registered translation periods of the full rule bundle, in integer DBU.

    A period of 1 explicitly permits any integer shift along that axis.
    """

    rule_bundle: str
    x_period: int
    y_period: int

    def __post_init__(self) -> None:
        for field, period in (("x_period", self.x_period), ("y_period", self.y_period)):
            if type(period) is not int or period <= 0:
                raise ValueError(f"{field} must be a positive integer")


@dataclass(frozen=True, slots=True, kw_only=True)
class SceneKey:
    """Comparable initial geometry and constraints, independent of material IDs."""

    grid: GridPolicy
    phase: tuple[int, int]
    dbu_pm: int
    edit_step: int
    same_net: bool
    grant: Grant
    max_dx: int
    max_actions: int
    fixed_roles: tuple[str, ...]
    initial: Pair
    bounds: Rect
    target: Target


def signature(scene: PairCase, grid: GridPolicy) -> SceneKey:
    """Normalize a resolved pair under Runtime's registered rule periods.

    The left corner anchors every region. Two anchors have the same phase
    exactly when their difference is a whole period on each sensitive axis.
    The fixed rule origin cancels in that comparison. M02's construction
    grid separately limits edit steps and already contains every vertex.
    """
    profile = scene.profile
    if grid.rule_bundle != profile.rule_bundle:
        raise ValueError("grid policy does not match rule_bundle")
    if profile.grant.owner != profile.top:
        raise ValueError("grant.owner must identify the flat top")
    left, right = scene.initial.left, scene.initial.right
    x, y = left.x0, left.y0

    def relative(rect: Rect) -> Rect:
        return Rect(rect.x0 - x, rect.y0 - y, rect.x1 - x, rect.y1 - y)

    target = scene.target
    # Declaration order has no priority. Sort all fields and retain repeated entries.
    incidentals = sorted(
        (
            replace(item, region=relative(item.region))
            for item in target.allowed_incidental
        ),
        key=lambda item: (
            item.rule,
            item.region.x0, item.region.y0, item.region.x1, item.region.y1,
            item.min_count, item.max_count, item.must_clear,
        ),
    )
    relative_target = replace(
        target,
        target_id="target",
        window=relative(target.window),
        interval=Interval(target.interval.lo - y, target.interval.hi - y),
        allowed_incidental=tuple(incidentals),
    )
    return SceneKey(
        grid=grid,
        phase=(x % grid.x_period, y % grid.y_period),
        dbu_pm=profile.grid.dbu_pm,
        edit_step=profile.grid.step,
        same_net=profile.partitions[0] == profile.partitions[1],
        grant=replace(profile.grant, owner="top"),
        max_dx=profile.max_dx,
        max_actions=profile.budget.max_actions,
        fixed_roles=scene.fixed_roles,
        initial=Pair(relative(left), relative(right)),
        bounds=relative(profile.bounds),
        target=relative_target,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Generation:
    """One signature check, with actual cost in Runtime's generation units."""

    task: Task
    attempt_id: int
    event_id: str
    generation_cost: int
    timestamp: datetime
    key: SceneKey
    status: Literal["UNIQUE", "REJECTED"]


class SceneRegistry:
    """In-memory duplicate filter for one ordered stream of generated pairs."""

    def __init__(self) -> None:
        self._seen: set[SceneKey] = set()
        self._records: list[Generation] = []

    @property
    def records(self) -> tuple[Generation, ...]:
        return tuple(self._records)

    def screen(
        self,
        scene: PairCase,
        grid: GridPolicy,
        *,
        attempt_id: int,
        event_id: str,
        generation_cost: int,
        on_unique: Callable[[PairCase], None],
    ) -> Generation:
        """Record every generation before handing unique pairs to materialization.

        REJECTED here means duplicate. UNIQUE still requires the rest of G1.
        Technical retries of the same generation belong downstream.
        """
        if type(event_id) is not str or not event_id.strip():
            raise ValueError("event_id must be a nonblank string")
        if type(attempt_id) is not int or attempt_id < 0:
            raise ValueError("attempt_id must be a nonnegative integer")
        if type(generation_cost) is not int or generation_cost < 0:
            raise ValueError("generation_cost must be a nonnegative integer")
        key = signature(scene, grid)
        record = Generation(
            task=scene.task,
            attempt_id=attempt_id,
            event_id=event_id,
            generation_cost=generation_cost,
            timestamp=datetime.now(timezone.utc),
            key=key,
            status="REJECTED" if key in self._seen else "UNIQUE",
        )
        self._records.append(record)
        if record.status == "UNIQUE":
            self._seen.add(key)
            on_unique(scene)
        return record
