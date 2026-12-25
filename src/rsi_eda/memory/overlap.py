"""L17: scope overlap between two experience revisions."""

from dataclasses import dataclass
from typing import Literal

from rsi_eda.memory.revision import FactRegistry, Observation, Revision

OverlapStatus = Literal["disjoint", "possible_overlap"]

_REQUIRED_FIELDS = ("action", "action_object", "interval", "protections")


@dataclass(frozen=True)
class Scope:
    """Applicability range of one revision; required fields are None when unknown.

    ``interval`` is a half-open ``[lo, hi)`` measurement range in DBU.
    """

    revision: Revision
    action: str | None = None
    action_object: str | None = None
    interval: tuple[int, int] | None = None
    protections: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Constraint:
    fact: str
    left: Observation
    right: Observation


@dataclass(frozen=True)
class Gap:
    experience_id: str
    field: str


@dataclass(frozen=True)
class Overlap:
    outcome: OverlapStatus
    constraints: tuple[Constraint, ...]
    gaps: tuple[Gap, ...]


def _bounds(condition: Observation) -> tuple[int | None, int | None] | None:
    """Inclusive lower and exclusive upper bound, or None without a proof rule."""
    value = condition.value
    operator = condition.operator
    if type(value) is bool:
        return (int(value), int(value) + 1) if operator == "eq" else None
    assert type(value) is int
    if operator == "eq":
        return (value, value + 1)
    if operator == "gt":
        return (value + 1, None)
    if operator == "gte":
        return (value, None)
    if operator == "lt":
        return (None, value)
    if operator == "lte":
        return (None, value + 1)
    return None


def _registered(condition: Observation, registry: FactRegistry) -> bool:
    spec = registry.facts.get(condition.fact)
    if spec is None:
        return False
    if condition.unit != spec.unit:
        return False
    return condition.operator in spec.operators


def _exclusive(
    left: Observation, right: Observation, registry: FactRegistry
) -> bool:
    if left.fact != right.fact or left.unit != right.unit:
        return False
    if not _registered(left, registry) or not _registered(right, registry):
        return False
    left_bounds = _bounds(left)
    right_bounds = _bounds(right)
    if left_bounds is None or right_bounds is None:
        return False
    (left_low, left_high), (right_low, right_high) = left_bounds, right_bounds
    below = right_high is not None and left_low is not None and right_high <= left_low
    above = left_high is not None and right_low is not None and left_high <= right_low
    return below or above


def _scope_gaps(scope: Scope) -> tuple[Gap, ...]:
    experience_id = scope.revision.experience_id
    values = {
        "action": scope.action,
        "action_object": scope.action_object,
        "interval": scope.interval,
        "protections": scope.protections,
    }
    return tuple(
        Gap(experience_id, field)
        for field in _REQUIRED_FIELDS
        if values[field] is None
    )


def _gaps(left: Scope, right: Scope) -> tuple[Gap, ...]:
    return _scope_gaps(left) + _scope_gaps(right)


def _comparable(left: Scope, right: Scope) -> bool:
    left_match = left.revision.match
    right_match = right.revision.match
    if left_match.rule_bundle != right_match.rule_bundle:
        return False
    if left_match.physical_relation != right_match.physical_relation:
        return False
    if left_match.topology != right_match.topology:
        return False
    if left.action != right.action:
        return False
    if left.action_object != right.action_object:
        return False
    if left.protections != right.protections:
        return False
    if left.interval is None or right.interval is None:
        return False
    return left.interval[0] < right.interval[1] and right.interval[0] < left.interval[1]


def compare_scopes(left: Scope, right: Scope, registry: FactRegistry) -> Overlap:
    gaps = _gaps(left, right)
    if gaps:
        return Overlap("possible_overlap", (), gaps)
    if not _comparable(left, right):
        return Overlap("possible_overlap", (), ())
    constraints = tuple(
        Constraint(left_condition.fact, left_condition, right_condition)
        for left_condition in left.revision.match.required_observations
        for right_condition in right.revision.match.required_observations
        if _exclusive(left_condition, right_condition, registry)
    )
    if constraints:
        return Overlap("disjoint", constraints, ())
    return Overlap("possible_overlap", (), ())
