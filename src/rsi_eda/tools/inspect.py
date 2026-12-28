"""R02: page through the markers and contributing shapes of one candidate."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from rsi_eda.core.geometry import Rect
from rsi_eda.gates.locations import Location
from rsi_eda.repair.initial import InitialReport, MarkerView

Side = Literal["left", "right"]


@dataclass(frozen=True)
class ObjectView:
    """One complete shape of the current draft, with its origin and permissions.

    ``bounds`` is the shape itself for a rectangle. ``polygon`` marks a shape
    whose outline is a polygon, so ``bounds`` is only its bounding box; a
    backend that can split a polygon into exact rectangles supplies those.
    """

    object_id: str
    layer: int
    datatype: int
    bounds: Rect
    source: str | None = None
    instance: str | None = None
    editable: bool = False
    protected: bool = False
    polygon: bool = False


@dataclass(frozen=True)
class Context:
    """Read-only facts of one candidate that the Actor may inspect.

    ``report_geometry_version`` is the draft the report was made on;
    ``geometry_version`` is the draft the objects come from. Relations are
    not paged here: ``truncated`` and ``cursor`` only describe objects.
    """

    report: InitialReport
    objects: Mapping[str, ObjectView]
    geometry_version: str
    report_geometry_version: str
    page_size: int = 12
    neighborhood_dbu: int = 200


@dataclass(frozen=True)
class IndexEntry:
    location: Location
    multiplicity: int
    bounds: Rect | None


@dataclass(frozen=True)
class Neighbor:
    """A whole shape near one violation, bound to a boundary only by evidence."""

    shape: ObjectView
    side: Side | None


@dataclass(frozen=True)
class Cursor:
    """Where the next page of one candidate and one violation continues."""

    geometry_version: str
    report_sha256: str | None
    ref: Location
    offset: int

    def __post_init__(self) -> None:
        if type(self.offset) is not int or self.offset < 0:
            raise ValueError("cursor offset must be a nonnegative integer")


@dataclass(frozen=True)
class Inspection:
    """What one inspect call saw. An old report never covers the current draft."""

    geometry_version: str
    report_geometry_version: str
    report_sha256: str | None
    stale_report: bool
    rule_counts: Mapping[str, int]
    index: tuple[IndexEntry, ...] = ()
    ref: Location | None = None
    offset: int = 0
    window: Rect | None = None
    total: int = 0
    items: tuple[Neighbor, ...] = ()
    cursor: Cursor | None = None
    truncated: bool = False
    gaps: tuple[str, ...] = ()
    units: str = "DBU"

    @property
    def covers_draft(self) -> bool:
        """True only for a verified report made on exactly this draft."""
        return not self.stale_report and not {
            "missing_report", "unverified_report"
        } & set(self.gaps)


def _overlaps(window: Rect, bounds: Rect) -> bool:
    return (
        window.x0 <= bounds.x1
        and bounds.x0 <= window.x1
        and window.y0 <= bounds.y1
        and bounds.y0 <= window.y1
    )


def _side(bounds: Rect, marker: MarkerView, view: ObjectView) -> Side | None:
    """Which marker boundary line this shape's edge lies on, if any.

    Only the edge of a rectangle exactly on the boundary line, overlapping
    the marker's y extent, on the marker's own layer counts. Being the nearest
    shape never does, and neither does the side of a bounding box. Which of
    the listed edges is effective is a measurement, not a listing.
    """
    if view.polygon or (view.layer, view.datatype) != (
        marker.layer,
        marker.datatype,
    ):
        return None
    shape = view.bounds
    if shape.y1 <= bounds.y0 or bounds.y1 <= shape.y0:
        return None
    if shape.x1 == bounds.x0:
        return "left"
    if shape.x0 == bounds.x1:
        return "right"
    return None


def _start(offset: int | Cursor, context: Context, ref: Location) -> int:
    if not isinstance(offset, Cursor):
        if offset < 0:
            raise ValueError("offset must not be negative")
        return offset
    if (
        offset.geometry_version,
        offset.report_sha256,
        offset.ref,
    ) != (
        context.geometry_version,
        context.report.report_sha256,
        ref,
    ):
        raise ValueError("cursor belongs to another candidate")
    return offset.offset


INDEX_LIMIT = 16


def inspect(
    context: Context, ref: Location | None = None, offset: int | Cursor = 0
) -> Inspection:
    report = context.report
    markers = report.markers
    present = markers is not None
    stale = present and context.geometry_version != context.report_geometry_version
    gaps: tuple[str, ...] = () if present else ("missing_report",)
    if present and report.status != "VERIFIED":
        gaps = ("unverified_report",)
    listed = markers or ()
    counts: dict[str, int] = {}
    for entry in listed:
        counts[entry.rule] = counts.get(entry.rule, 0) + entry.multiplicity
    head = (
        context.geometry_version,
        context.report_geometry_version,
        report.report_sha256,
        stale,
        MappingProxyType(dict(sorted(counts.items()))),
    )
    if ref is None:
        return Inspection(
            *head,
            gaps=gaps,
            index=tuple(
                IndexEntry(
                    Location(marker.rule, marker.key), marker.multiplicity, marker.bounds
                )
                for marker in listed[:INDEX_LIMIT]
            ),
            truncated=len(listed) > INDEX_LIMIT,
        )
    start = _start(offset, context, ref)
    marker = next(
        (item for item in listed if Location(item.rule, item.key) == ref), None
    )
    if marker is None:
        raise ValueError(f"unknown violation reference: {ref.rule} {ref.key}")
    if marker.layer is None or marker.datatype is None:
        # Without the checked layer no shape can be bound to the boundary.
        gaps = (*gaps, "marker_layer_unknown")
    bounds = marker.bounds
    if bounds is None:
        return Inspection(*head, ref=ref, offset=start, gaps=(*gaps, "position_unknown"))
    reach = context.neighborhood_dbu
    window = Rect(
        bounds.x0 - reach, bounds.y0 - reach, bounds.x1 + reach, bounds.y1 + reach
    )
    neighbors = sorted(
        (
            view
            for view in context.objects.values()
            if _overlaps(window, view.bounds)
        ),
        key=lambda view: view.object_id,
    )
    rest = start + context.page_size
    return Inspection(
        *head,
        ref=ref,
        offset=start,
        window=window,
        total=len(neighbors),
        items=tuple(
            Neighbor(view, _side(bounds, marker, view)) for view in neighbors[start:rest]
        ),
        cursor=(
            Cursor(
                context.geometry_version,
                report.report_sha256,
                ref,
                rest,
            )
            if rest < len(neighbors)
            else None
        ),
        truncated=rest < len(neighbors),
        gaps=gaps,
    )
