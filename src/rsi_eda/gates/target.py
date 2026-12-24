"""Bind one spacing target in a verified full report."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.synthetic.pair import Target


@dataclass(frozen=True, slots=True, kw_only=True)
class Marker:
    """Read-only facts for one normalized position in a verified report.

    Each candidate attribution is an ordered (left, right) role pair.
    The projection is the shared y span of the contributing edges in DBU.
    """

    key: str
    rule: str
    layer: int
    datatype: int
    role_pairs: tuple[tuple[str, str], ...]
    bounds: Rect
    projection: Interval
    multiplicity: int


Rejection = Literal[
    "missing_marker",
    "wrong_rule",
    "wrong_layer",
    "wrong_site",
    "wrong_projection",
    "wrong_roles",
    "ambiguous_roles",
    "invalid_count",
    "too_few",
    "too_many",
]


@dataclass(frozen=True, slots=True)
class Match:
    """Bound keys with repetitions on success, or an empty tuple and a reason."""

    target_id: str
    marker_keys: tuple[str, ...]
    reason: Rejection | None = None


def _in_window(target: Target, bounds: Rect) -> bool:
    window = target.window
    tolerance = target.tolerance_dbu
    return (
        window.x0 - tolerance <= bounds.x0
        and bounds.x1 <= window.x1 + tolerance
        and window.y0 - tolerance <= bounds.y0
        and bounds.y1 <= window.y1 + tolerance
    )


def locate(target: Target, markers: Sequence[Marker]) -> Match:
    """Locate the M02 target. The caller retains the full report for incidental checks."""
    def reject(reason: Rejection) -> Match:
        return Match(target.target_id, (), reason)

    if not markers:
        return reject("missing_marker")
    same_rule = [m for m in markers if m.rule == target.rule]
    if not same_rule:
        return reject("wrong_rule")
    on_layer = [
        m for m in same_rule if m.layer == target.layer and m.datatype == target.datatype
    ]
    if not on_layer:
        return reject("wrong_layer")

    in_window = [m for m in on_layer if _in_window(target, m.bounds)]
    if not in_window:
        return reject("wrong_site")
    covering = [
        m for m in in_window
        if m.projection.lo <= target.interval.lo and target.interval.hi <= m.projection.hi
    ]
    if not covering:
        return reject("wrong_projection")

    bound = [m for m in covering if target.object_roles in m.role_pairs]
    if not bound:
        return reject("wrong_roles")
    # A competing attribution for the same key can appear on a separate row.
    bound_keys = {m.key for m in bound}
    if any(m.key in bound_keys and m.role_pairs != (target.object_roles,) for m in on_layer):
        return reject("ambiguous_roles")

    if any(type(m.multiplicity) is not int or m.multiplicity < 1 for m in bound):
        return reject("invalid_count")
    count = sum(m.multiplicity for m in bound)
    if count < target.min_count:
        return reject("too_few")
    if count > target.max_count:
        return reject("too_many")
    keys = tuple(m.key for m in bound for _ in range(m.multiplicity))
    return Match(target.target_id, keys)
