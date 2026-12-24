"""Axis-aligned geometry in integer database units (DBU)."""

from dataclasses import dataclass


def _require_integer_dbu(*values: int) -> None:
    if any(type(value) is not int for value in values):
        raise ValueError("DBU coordinates must be integers")


@dataclass(frozen=True)
class Rect:
    x0: int
    y0: int
    x1: int
    y1: int

    def __post_init__(self) -> None:
        _require_integer_dbu(self.x0, self.y0, self.x1, self.y1)
        if self.x0 >= self.x1 or self.y0 >= self.y1:
            raise ValueError("rectangle must have positive width and height")


@dataclass(frozen=True)
class Interval:
    lo: int
    hi: int

    def __post_init__(self) -> None:
        _require_integer_dbu(self.lo, self.hi)
        if self.lo >= self.hi:
            raise ValueError("interval must have positive length")


def gap(left: Rect, right: Rect, interval: Interval) -> int:
    """Return the signed x gap in DBU over a shared y interval."""
    if interval.lo < max(left.y0, right.y0) or interval.hi > min(left.y1, right.y1):
        raise ValueError("interval must lie within the common y projection")
    return right.x0 - left.x1
