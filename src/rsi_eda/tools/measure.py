"""R04: measure joint geometry, effective edges and what cannot be decided."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Literal

from rsi_eda.core.geometry import Interval, Rect
from rsi_eda.tools.inspect import ObjectView

Kind = Literal["width", "spacing", "coverage"]
Status = Literal["MEASURED", "UNSUPPORTED", "UNKNOWN", "NOT_APPLICABLE", "UNCOVERED"]
Side = Literal["left", "right", "bottom", "top"]


@dataclass(frozen=True)
class Point:
    """A place in DBU where a measurement is worst."""

    x: int
    y: int


@dataclass(frozen=True)
class Contributor:
    """A shape whose edge is the effective edge on one side, and that edge."""

    object_id: str
    side: Side
    edge: int


@dataclass(frozen=True)
class Measurement:
    """A geometric fact in DBU. It is never a DRC verdict.

    ``status`` keeps apart what was measured, what this tool cannot measure
    (UNSUPPORTED), what the supplied geometry does not let it decide (UNKNOWN),
    what has nothing to measure (NOT_APPLICABLE) and what no shape covers
    (UNCOVERED). ``subjects`` names the shapes the measurement is about.
    ``uncovered`` lists the parts of the interval left out, so a value may
    describe only part of the interval; ``decidable`` says which.
    """

    kind: Kind
    status: Status
    reason: str
    subjects: tuple[str, ...] = ()
    value: int | None = None
    worst: Point | None = None
    contributors: tuple[Contributor, ...] = ()
    uncovered: tuple[Interval, ...] = ()
    unit: str = "DBU"

    @property
    def decidable(self) -> bool:
        """True only when a value was measured over the whole interval."""
        return self.status == "MEASURED" and not self.uncovered


def _slices(
    shapes: tuple[ObjectView, ...], span: Interval
) -> Iterator[tuple[Interval, tuple[ObjectView, ...]]]:
    """Split ``span`` where the set of shapes covering a y range changes."""
    cuts = sorted(
        {span.lo, span.hi}
        | {
            cut
            for shape in shapes
            for cut in (shape.bounds.y0, shape.bounds.y1)
            if span.lo < cut < span.hi
        }
    )
    for lo, hi in zip(cuts, cuts[1:]):
        yield Interval(lo, hi), tuple(
            shape
            for shape in shapes
            if shape.bounds.y0 <= lo and hi <= shape.bounds.y1
        )


def _covers(shape: ObjectView, piece: Interval) -> bool:
    return shape.bounds.y0 <= piece.lo and piece.hi <= shape.bounds.y1


def _runs(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge the spans that overlap or touch into the runs of their union."""
    runs: list[tuple[int, int]] = []
    for lo, hi in sorted(spans):
        if runs and lo <= runs[-1][1]:
            runs[-1] = (runs[-1][0], max(runs[-1][1], hi))
        else:
            runs.append((lo, hi))
    return runs


def _run_at(runs: list[tuple[int, int]], at: int) -> tuple[int, int] | None:
    return next((run for run in runs if run[0] <= at <= run[1]), None)


def _names(
    shapes: Iterable[ObjectView], holds: Callable[[ObjectView], bool]
) -> tuple[str, ...]:
    return tuple(sorted(shape.object_id for shape in shapes if holds(shape)))


def _merged(pieces: list[Interval]) -> tuple[Interval, ...]:
    """Join uncovered pieces that touch into whole intervals."""
    joined: list[Interval] = []
    for piece in pieces:
        if joined and joined[-1].hi == piece.lo:
            joined[-1] = Interval(joined[-1].lo, piece.hi)
        else:
            joined.append(piece)
    return tuple(joined)


def _unsupported(kind: Kind, subjects: tuple[str, ...]) -> Measurement:
    return Measurement(
        kind,
        "UNSUPPORTED",
        "a polygon is not measured: its bounding box is not its outline",
        subjects,
    )


@dataclass(frozen=True)
class _Best:
    """The y range where the joint edges came closest so far."""

    gap: int
    y: int
    edge: int
    wall: int
    near: tuple[ObjectView, ...]
    far: tuple[ObjectView, ...]


def _spacing(
    left: tuple[ObjectView, ...], right: tuple[ObjectView, ...], span: Interval
) -> Measurement:
    """Smallest gap between the union on the left and the union on the right.

    The gap is taken at every y range of ``span`` separately, so the worst
    point is where the joint edges come closest over the whole interval. Ties
    go to the lowest y. Where the two unions overlap the gap is negative, by
    the width of the overlap. A left union lying beyond the right union is
    neither a gap nor an overlap, so nothing is measured for it.
    """
    shapes = (*left, *right)
    subjects = tuple(shape.object_id for shape in shapes)
    if any(shape.polygon for shape in shapes):
        return _unsupported("spacing", subjects)
    uncovered: list[Interval] = []
    best: _Best | None = None
    for piece, _ in _slices(shapes, span):
        near = tuple(shape for shape in left if _covers(shape, piece))
        far = tuple(shape for shape in right if _covers(shape, piece))
        if not near or not far:
            uncovered.append(piece)
            continue
        edge = max(shape.bounds.x1 for shape in near)
        wall = min(shape.bounds.x0 for shape in far)
        if min(shape.bounds.x0 for shape in near) > max(
            shape.bounds.x1 for shape in far
        ):
            return Measurement(
                "spacing",
                "UNKNOWN",
                "the left group lies beyond the right group over part of the interval",
                subjects,
            )
        if best is None or wall - edge < best.gap:
            best = _Best(wall - edge, piece.lo, edge, wall, near, far)
    if best is None:
        return Measurement(
            "spacing",
            "UNCOVERED",
            "no shape on both sides anywhere over the interval",
            subjects,
            uncovered=_merged(uncovered),
        )
    return Measurement(
        "spacing",
        "MEASURED",
        "",
        subjects,
        best.gap,
        Point(best.edge, best.y),
        tuple(
            Contributor(name, "left", best.edge)
            for name in _names(
                best.near, lambda shape: shape.bounds.x1 == best.edge
            )
        )
        + tuple(
            Contributor(name, "right", best.wall)
            for name in _names(best.far, lambda shape: shape.bounds.x0 == best.wall)
        ),
        _merged(uncovered),
    )


def _width(shape: ObjectView, span: Interval) -> Measurement:
    """The narrow side of a rectangle, the only width a rectangle has."""
    subjects = (shape.object_id,)
    if shape.polygon:
        return _unsupported("width", subjects)
    bounds = shape.bounds
    across_x = bounds.x1 - bounds.x0 <= bounds.y1 - bounds.y0
    uncovered: list[Interval] = []
    first: int | None = None
    for piece, covering in _slices((shape,), span):
        if covering:
            if first is None:
                first = piece.lo
        else:
            uncovered.append(piece)
    if first is None:
        return Measurement(
            "width",
            "UNCOVERED",
            "the shape covers none of the interval",
            subjects,
            uncovered=_merged(uncovered),
        )
    sides: tuple[tuple[Side, int], ...] = (
        (("left", bounds.x0), ("right", bounds.x1))
        if across_x
        else (("bottom", bounds.y0), ("top", bounds.y1))
    )
    return Measurement(
        "width",
        "MEASURED",
        "",
        subjects,
        min(bounds.x1 - bounds.x0, bounds.y1 - bounds.y0),
        Point(bounds.x0, first),
        tuple(Contributor(shape.object_id, side, edge) for side, edge in sides),
        _merged(uncovered),
    )


@dataclass(frozen=True)
class _Flank:
    """The margin on one side of the via over one y range, and what makes it."""

    margin: int
    lo: int
    names: tuple[str, ...]


def _flanks(
    via: Rect, bars: tuple[ObjectView, ...], span: Interval
) -> tuple[list[Interval], list[_Flank], list[_Flank]]:
    """Look along x at every y range of ``span``.

    Returns the ranges where the union of ``bars`` does not span the via from
    ``via.x0`` to ``via.x1``, and for the ranges where it does, the margins by
    which the union reaches beyond each end of the via.
    """
    uncovered: list[Interval] = []
    low: list[_Flank] = []
    high: list[_Flank] = []
    for piece, covering in _slices(bars, span):
        runs = _runs((shape.bounds.x0, shape.bounds.x1) for shape in covering)
        start = _run_at(runs, via.x0)
        end = _run_at(runs, via.x1) if start is not None else None
        if start is None or end is None or start[1] < via.x1:
            uncovered.append(piece)
            continue
        low.append(
            _Flank(
                via.x0 - start[0],
                piece.lo,
                _names(covering, lambda shape: shape.bounds.x0 == start[0]),
            )
        )
        high.append(
            _Flank(
                end[1] - via.x1,
                piece.lo,
                _names(covering, lambda shape: shape.bounds.x1 == end[1]),
            )
        )
    return uncovered, low, high


def _turned(rect: Rect) -> Rect:
    """The same rectangle seen with x and y exchanged."""
    return Rect(rect.y0, rect.x0, rect.y1, rect.x1)


def _coverage(
    via: ObjectView, metals: tuple[ObjectView, ...], span: Interval
) -> Measurement:
    """Smallest margin by which the union of metal surrounds the whole via.

    A margin counts only where the union really spans the whole via, so the
    measured interval has to hold the whole via. Ties go to the first side in
    the order left, right, bottom, top, and within a side to the lowest
    coordinate.
    """
    subjects = (via.object_id, *(shape.object_id for shape in metals))
    if any(shape.polygon for shape in metals):
        return _unsupported("coverage", subjects)
    bounds = via.bounds
    if not (span.lo <= bounds.y0 and bounds.y1 <= span.hi):
        return Measurement(
            "coverage",
            "NOT_APPLICABLE",
            "the via does not lie whole in the measured interval",
            subjects,
        )
    uncovered, left, right = _flanks(bounds, metals, Interval(bounds.y0, bounds.y1))
    if not left:
        return Measurement(
            "coverage",
            "UNCOVERED",
            "no metal spans the whole via anywhere",
            subjects,
            uncovered=_merged(uncovered),
        )
    # Each candidate is a margin, the via edge point where it holds, the side
    # and edge that make it, and the metal shapes whose joint edge it is.
    candidates: list[tuple[int, Point, Side, int, tuple[str, ...]]] = []
    for flank in left:
        edge = bounds.x0 - flank.margin
        candidates.append(
            (flank.margin, Point(bounds.x0, flank.lo), "left", edge, flank.names)
        )
    for flank in right:
        edge = bounds.x1 + flank.margin
        candidates.append(
            (flank.margin, Point(bounds.x1, flank.lo), "right", edge, flank.names)
        )
    if not uncovered:
        # Look along y over the via's x range for the same margins below and
        # above. The y slices above already settled that the via is spanned.
        turned = tuple(
            replace(shape, bounds=_turned(shape.bounds)) for shape in metals
        )
        _, bottom, top = _flanks(
            _turned(bounds), turned, Interval(bounds.x0, bounds.x1)
        )
        for flank in bottom:
            edge = bounds.y0 - flank.margin
            candidates.append(
                (flank.margin, Point(flank.lo, bounds.y0), "bottom", edge, flank.names)
            )
        for flank in top:
            edge = bounds.y1 + flank.margin
            candidates.append(
                (flank.margin, Point(flank.lo, bounds.y1), "top", edge, flank.names)
            )
    margin, worst, side, edge, names = min(candidates, key=lambda item: item[0])
    return Measurement(
        "coverage",
        "MEASURED",
        "",
        subjects,
        margin,
        worst,
        tuple(Contributor(name, side, edge) for name in names),
        _merged(uncovered),
    )


def _group(
    geometry: Mapping[str, ObjectView], names: tuple[str, ...], what: str
) -> tuple[ObjectView, ...]:
    """The shapes of one target group.

    They must be present, named once each, filed under their own object id (the
    caller names them by key and reads them back by object id) and on one layer.
    """
    if not names or len(set(names)) != len(names):
        raise ValueError(f"{what} is empty or names a shape twice")
    missing = [name for name in names if name not in geometry]
    if missing:
        raise ValueError(f"unknown shape reference: {', '.join(missing)}")
    shapes = tuple(geometry[name] for name in names)
    if any(shape.object_id != name for shape, name in zip(shapes, names)):
        raise ValueError(f"{what} holds a shape whose object id differs from its key")
    if len({(shape.layer, shape.datatype) for shape in shapes}) > 1:
        raise ValueError(f"{what} mixes layers")
    return shapes


def measure(
    kind: Kind,
    geometry: Mapping[str, ObjectView],
    interval: Interval,
    targets: tuple[tuple[str, ...], ...],
) -> Measurement:
    """Measure what the given shapes are, never what a rule would say about them."""
    if kind == "spacing":
        if len(targets) != 2:
            raise ValueError("spacing needs one left group and one right group")
        left = _group(geometry, targets[0], "the left group")
        right = _group(geometry, targets[1], "the right group")
        if set(targets[0]) & set(targets[1]):
            raise ValueError("a shape cannot be on both sides")
        return _spacing(left, right, interval)
    if kind == "width":
        if len(targets) != 1 or len(targets[0]) != 1:
            raise ValueError("width needs exactly one target shape")
        return _width(_group(geometry, targets[0], "the width target")[0], interval)
    if kind == "coverage":
        if len(targets) != 2 or len(targets[0]) != 1:
            raise ValueError("coverage needs one via and the covering metal")
        via_name = targets[0][0]
        names = targets[1]
        if via_name not in geometry:
            return Measurement(
                "coverage",
                "NOT_APPLICABLE",
                f"no via named {via_name} in the supplied geometry",
            )
        if via_name in names:
            raise ValueError("the via cannot be its own metal")
        via = _group(geometry, targets[0], "the via")[0]
        present = tuple(geometry[name] for name in names if name in geometry)
        subjects = (via.object_id, *(shape.object_id for shape in present))
        if via.polygon:
            return _unsupported("coverage", subjects)
        missing = [name for name in names if name not in geometry]
        if missing:
            return Measurement(
                "coverage",
                "UNKNOWN",
                f"metal not in the supplied geometry: {', '.join(missing)}",
                subjects,
            )
        return _coverage(via, _group(geometry, names, "the metal group"), interval)
    raise ValueError(f"unsupported measurement kind: {kind}")
