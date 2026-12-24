"""D04: map source geometry to top-level occurrences and back."""

from dataclasses import dataclass
from typing import Literal

from rsi_eda.block.script import ScriptIndex

Axis = Literal["x", "y"]
EdgeSpec = tuple[Axis, int, int, int]
Transform = tuple[int, bool, int, int]

_INV_Z = (0, 3, 2, 1, 4, 5, 6, 7)


@dataclass(frozen=True)
class TopShape:
    layer: int
    datatype: int
    vertices: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class TopGeometry:
    top_cell: str
    dbu: float
    outline: tuple[tuple[int, int], ...] | None
    shapes: tuple[TopShape, ...]


@dataclass(frozen=True)
class Projection:
    instance: str
    cell: str
    polygon: str
    layer: int
    datatype: int
    vertices: tuple[tuple[int, int], ...]
    transform: Transform = (0, False, 0, 0)


@dataclass(frozen=True)
class EdgeRef:
    layer: int
    datatype: int
    axis: Axis
    coord: int
    lo: int
    hi: int


@dataclass(frozen=True)
class SourceEdge:
    cell: str
    polygon: str
    axis: Axis
    coord: int
    lo: int
    hi: int


@dataclass(frozen=True)
class EdgeProjection:
    instance: str
    cell: str
    polygon: str
    edge: EdgeRef


@dataclass(frozen=True)
class InverseEdge:
    source: SourceEdge | None
    shifted: SourceEdge | None
    candidates: tuple[SourceEdge, ...]
    affected: tuple[EdgeProjection, ...]
    ambiguous: bool
    reason: str


def _z(rot: int, mirror: bool) -> int:
    return (rot | 4) if mirror else (rot & 3)


def _fwd(z: int, x: int, y: int) -> tuple[int, int]:
    if z == 0:
        return x, y
    if z == 1:
        return -y, x
    if z == 2:
        return -x, -y
    if z == 3:
        return y, -x
    if z == 4:
        return x, -y
    if z == 5:
        return y, x
    if z == 6:
        return -x, y
    return -y, -x


def _apply(transform: Transform, x: int, y: int) -> tuple[int, int]:
    rot, mirror, dx, dy = transform
    px, py = _fwd(_z(rot, mirror), x, y)
    return px + dx, py + dy


def _invert(transform: Transform, x: int, y: int) -> tuple[int, int]:
    rot, mirror, dx, dy = transform
    z = _z(rot, mirror)
    return _fwd(_INV_Z[z], x - dx, y - dy)


def _canonical(vertices: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    if not vertices:
        return vertices
    index = min(range(len(vertices)), key=lambda i: vertices[i])
    forward = vertices[index:] + vertices[:index]
    reverse = forward[:1] + tuple(reversed(forward[1:]))
    return min(forward, reverse)


def _edge(p1: tuple[int, int], p2: tuple[int, int]) -> EdgeSpec | None:
    if p1 == p2:
        return None
    if p1[0] == p2[0]:
        return ("x", p1[0], min(p1[1], p2[1]), max(p1[1], p2[1]))
    if p1[1] == p2[1]:
        return ("y", p1[1], min(p1[0], p2[0]), max(p1[0], p2[0]))
    return None


def _edges(vertices: tuple[tuple[int, int], ...]) -> tuple[EdgeSpec, ...]:
    found: list[EdgeSpec] = []
    for i, p1 in enumerate(vertices):
        p2 = vertices[(i + 1) % len(vertices)]
        spec = _edge(p1, p2)
        if spec is not None:
            found.append(spec)
    return tuple(found)


def _endpoints(axis: Axis, coord: int, lo: int, hi: int) -> tuple[tuple[int, int], tuple[int, int]]:
    if axis == "x":
        return (coord, lo), (coord, hi)
    return (lo, coord), (hi, coord)


def project_shapes(index: ScriptIndex) -> tuple[Projection, ...]:
    """Project every source polygon through its one-level placements."""
    if index.top_cell is None:
        raise ValueError("missing top cell")
    top = index.top_cell
    out: list[Projection] = []
    top_cell = index.cells.get(top)
    if top_cell is not None:
        for poly in top_cell.polygons:
            out.append(
                Projection(
                    "top", top, poly.name, poly.layer, poly.datatype, poly.points
                )
            )
    for number, placement in enumerate(index.placements, start=1):
        definition = index.cells.get(placement.definition)
        if definition is None:
            continue
        transform: Transform = (
            placement.rot,
            placement.mirror,
            placement.dx,
            placement.dy,
        )
        instance = f"i{number:04d}"
        for poly in definition.polygons:
            vertices = tuple(_apply(transform, x, y) for x, y in poly.points)
            out.append(
                Projection(
                    instance,
                    placement.definition,
                    poly.name,
                    poly.layer,
                    poly.datatype,
                    vertices,
                    transform,
                )
            )
    return tuple(out)


class PlacementMap:
    def __init__(
        self,
        index: ScriptIndex,
        geometry: TopGeometry,
        projections: tuple[Projection, ...],
    ) -> None:
        self.index = index
        self.geometry = geometry
        self.projections = projections
        by_key: dict[
            tuple[int, int, tuple[tuple[int, int], ...]], list[Projection]
        ] = {}
        for item in projections:
            key = (item.layer, item.datatype, _canonical(item.vertices))
            by_key.setdefault(key, []).append(item)
        shape_keys = [
            (shape.layer, shape.datatype, _canonical(shape.vertices))
            for shape in geometry.shapes
        ]
        self._contributors = tuple(
            tuple(by_key.get(key, ())) for key in shape_keys
        )
        known = set(shape_keys)
        self._unmatched = tuple(
            item
            for item in projections
            if (item.layer, item.datatype, _canonical(item.vertices)) not in known
        )

    @property
    def unmatched(self) -> tuple[Projection, ...]:
        return self._unmatched

    def contributors(self, shape_index: int) -> tuple[Projection, ...]:
        if not 0 <= shape_index < len(self._contributors):
            raise IndexError("unknown top-level shape")
        return self._contributors[shape_index]

    def _project_edge(
        self, transform: Transform, layer: int, datatype: int, spec: EdgeSpec
    ) -> EdgeRef:
        axis, coord, lo, hi = spec
        p1, p2 = _endpoints(axis, coord, lo, hi)
        q1 = _apply(transform, *p1)
        q2 = _apply(transform, *p2)
        mapped = _edge(q1, q2)
        if mapped is None:
            raise ValueError("degenerate projected edge")
        return EdgeRef(layer, datatype, mapped[0], mapped[1], mapped[2], mapped[3])

    def inverse_edge(self, top_edge: EdgeRef, delta: int = 0) -> InverseEdge:
        matching: list[tuple[Projection, SourceEdge]] = []
        for projection in self.projections:
            if (projection.layer, projection.datatype) != (
                top_edge.layer,
                top_edge.datatype,
            ):
                continue
            wanted = (top_edge.axis, top_edge.coord, top_edge.lo, top_edge.hi)
            if wanted not in _edges(projection.vertices):
                continue
            p1, p2 = _endpoints(top_edge.axis, top_edge.coord, top_edge.lo, top_edge.hi)
            local1 = _invert(projection.transform, *p1)
            local2 = _invert(projection.transform, *p2)
            local = _edge(local1, local2)
            if local is None:
                continue
            matching.append(
                (
                    projection,
                    SourceEdge(
                        projection.cell,
                        projection.polygon,
                        local[0],
                        local[1],
                        local[2],
                        local[3],
                    ),
                )
            )
        if not matching:
            return InverseEdge(None, None, (), (), False, "unknown top edge")
        shifted_top = EdgeRef(
            top_edge.layer,
            top_edge.datatype,
            top_edge.axis,
            top_edge.coord + delta,
            top_edge.lo,
            top_edge.hi,
        )
        p1, p2 = _endpoints(
            shifted_top.axis, shifted_top.coord, shifted_top.lo, shifted_top.hi
        )
        choices: list[tuple[Projection, SourceEdge, SourceEdge]] = []
        for projection, source in matching:
            local1 = _invert(projection.transform, *p1)
            local2 = _invert(projection.transform, *p2)
            local = _edge(local1, local2)
            if local is None:
                continue
            choices.append(
                (
                    projection,
                    source,
                    SourceEdge(
                        source.cell,
                        source.polygon,
                        local[0],
                        local[1],
                        local[2],
                        local[3],
                    ),
                )
            )
        if not choices:
            return InverseEdge(None, None, (), (), False, "degenerate shift")
        candidates = tuple(dict.fromkeys(edge for _, edge, _ in choices))
        distinct = {
            (source, shifted.axis, shifted.coord, shifted.lo, shifted.hi)
            for _, source, shifted in choices
        }
        if len(distinct) > 1:
            return InverseEdge(
                None,
                None,
                candidates,
                (),
                True,
                "ambiguous source contribution",
            )
        projection, source, shifted = choices[0]
        affected = tuple(
            EdgeProjection(
                item.instance,
                item.cell,
                item.polygon,
                self._project_edge(
                    item.transform,
                    item.layer,
                    item.datatype,
                    (shifted.axis, shifted.coord, shifted.lo, shifted.hi),
                ),
            )
            for item in self.projections
            if (item.cell, item.polygon) == (source.cell, source.polygon)
        )
        return InverseEdge(source, shifted, candidates, affected, False, "")


def map_placements(index: ScriptIndex, geometry: TopGeometry) -> PlacementMap:
    if not index.supported:
        raise ValueError("unsupported layout index")
    if geometry.top_cell != index.top_cell or geometry.dbu != index.dbu:
        raise ValueError("geometry does not match the indexed top cell or DBU")
    projections = project_shapes(index)
    return PlacementMap(index, geometry, projections)
