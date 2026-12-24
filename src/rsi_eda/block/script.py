"""D03: statically index the official block layout script."""

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

UNSUPPORTED_LAYOUT = "UNSUPPORTED_LAYOUT"

_CREATE = re.compile(r'^(\w+) = layout\.create_cell\("([^"]+)"\)$')
_NAME = re.compile(r'^(\w+)\.name = "([^"]+)"$')
_DBU = re.compile(r"^layout\.dbu = ([0-9]*\.?[0-9]+)$")
_POLYGON = re.compile(r"^(p\d+) = pya\.Polygon\(\[(.*)\]\)$")
_POINT = re.compile(r"pya\.Point\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")
_POINT_LIST = re.compile(
    r"^\s*pya\.Point\(-?\d+,\s*-?\d+\)(?:,\s*pya\.Point\(-?\d+,\s*-?\d+\))*\s*$"
)
_INSERT = re.compile(
    r"^(\w+)\.shapes\(layout\.layer\(pya\.LayerInfo\((\d+),\s*(\d+)\)\)\)"
    r"\.insert\((p\d+)\)$"
)
_PLACE = re.compile(
    r"^(\w+)\.insert\(pya\.CellInstArray\((\w+)\.cell_index\(\),\s*"
    r"pya\.Trans\((\d+),\s*(True|False),\s*"
    r"pya\.(?:Vector|Point)\((-?\d+),\s*(-?\d+)\)\)\)\)$"
)
_WRITE = re.compile(r'^layout\.write\("([^"]+)"\)$')


@dataclass(frozen=True)
class SourceSpan:
    start: int
    end: int
    line: int


@dataclass(frozen=True)
class PolygonDef:
    name: str
    cell: str
    layer: int
    datatype: int
    points: tuple[tuple[int, int], ...]
    line: int
    statement_span: SourceSpan
    expr_span: SourceSpan


@dataclass(frozen=True)
class CellDef:
    name: str
    line: int
    polygons: tuple[PolygonDef, ...]


@dataclass(frozen=True)
class Placement:
    parent: str
    definition: str
    rot: int
    mirror: bool
    dx: int
    dy: int
    line: int
    statement_span: SourceSpan


@dataclass(frozen=True)
class LayoutIssue:
    code: str
    line: int
    detail: str


@dataclass(frozen=True)
class ScriptIndex:
    top_cell: str | None
    dbu: float | None
    cells: Mapping[str, CellDef]
    placements: tuple[Placement, ...]
    write_path: str | None
    write_line: int | None
    write_span: SourceSpan | None
    issues: tuple[LayoutIssue, ...]

    @property
    def supported(self) -> bool:
        return not self.issues


@dataclass
class _PendingPolygon:
    points: tuple[tuple[int, int], ...]
    line: int
    statement_span: SourceSpan
    expr_span: SourceSpan


def parse_script(source: str) -> ScriptIndex:
    """Register the recoverable source structures without executing code."""
    aliases: dict[str, str] = {}
    cells: dict[str, int] = {}
    polygons: dict[str, list[PolygonDef]] = {}
    pending: dict[str, _PendingPolygon] = {}
    placements: list[Placement] = []
    writes: list[tuple[str, int, SourceSpan]] = []
    dbu: float | None = None
    top_cell: str | None = None
    last_cell: str | None = None
    issues: list[LayoutIssue] = []

    def issue(line: int, detail: str) -> None:
        issues.append(LayoutIssue(UNSUPPORTED_LAYOUT, line, detail))

    offset = 0
    for number, raw in enumerate(source.splitlines(keepends=True), start=1):
        line = raw.rstrip("\r\n")
        start = offset
        end = start + len(line)
        offset += len(raw)
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        span = SourceSpan(start, end, number)
        if line != line.lstrip():
            issue(number, "indented statement")
            continue
        if line in ("import pya", "layout = pya.Layout()"):
            continue

        match = _CREATE.fullmatch(line)
        if match:
            alias, name = match.groups()
            aliases[alias] = name
            cells[name] = number
            polygons.setdefault(name, [])
            last_cell = name
            continue
        match = _NAME.fullmatch(line)
        if match:
            alias, name = match.groups()
            if aliases.get(alias) == name:
                top_cell = name
            else:
                issue(number, "unknown cell name assignment")
            continue
        match = _DBU.fullmatch(line)
        if match:
            dbu = float(match.group(1))
            continue
        match = _POLYGON.fullmatch(line)
        if match:
            name, body = match.groups()
            if not _POINT_LIST.fullmatch(body):
                issue(number, "unrecoverable polygon expression")
                continue
            points = tuple(
                (int(x), int(y)) for x, y in _POINT.findall(body)
            )
            expr_start = start + line.index("pya.Polygon(")
            pending[name] = _PendingPolygon(
                points, number, span, SourceSpan(expr_start, end, number)
            )
            continue
        match = _INSERT.fullmatch(line)
        if match:
            alias, layer, datatype, polygon = match.groups()
            cell = aliases.get(alias)
            spec = pending.get(polygon)
            if cell is None or spec is None:
                issue(number, "unknown cell or polygon reference")
                continue
            polygons.setdefault(cell, []).append(
                PolygonDef(
                    polygon,
                    cell,
                    int(layer),
                    int(datatype),
                    spec.points,
                    spec.line,
                    spec.statement_span,
                    spec.expr_span,
                )
            )
            continue
        match = _PLACE.fullmatch(line)
        if match:
            parent, child, rot, mirror, dx, dy = match.groups()
            if parent not in aliases or child not in aliases:
                issue(number, "unknown placement reference")
                continue
            placements.append(
                Placement(
                    aliases[parent],
                    aliases[child],
                    int(rot),
                    mirror == "True",
                    int(dx),
                    int(dy),
                    number,
                    span,
                )
            )
            continue
        match = _WRITE.fullmatch(line)
        if match:
            writes.append((match.group(1), number, span))
            continue
        issue(number, "unsupported statement")

    if not writes:
        issue(1, "missing output write")
    for _, number, _ in writes[1:]:
        issue(number, "multiple write paths")
    top = top_cell or last_cell
    for placement in placements:
        if top is not None and placement.parent != top:
            issue(placement.line, "nested placement")

    defs = {
        name: CellDef(name, line, tuple(polygons.get(name, ())))
        for name, line in cells.items()
    }
    write_path = writes[0][0] if len(writes) == 1 else None
    write_line = writes[0][1] if len(writes) == 1 else None
    write_span = writes[0][2] if len(writes) == 1 else None
    return ScriptIndex(
        top,
        dbu,
        MappingProxyType(defs),
        tuple(placements),
        write_path,
        write_line,
        write_span,
        tuple(issues),
    )
