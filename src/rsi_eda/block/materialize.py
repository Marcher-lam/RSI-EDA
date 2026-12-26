"""D06: materialize an authorized draft into an isolated script and GDS."""

import json
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Callable, Literal

import klayout.db as db

from rsi_eda.block.assets import AssetSet
from rsi_eda.block.permissions import BlockAction, EditPermit
from rsi_eda.block.placement import (
    EdgeRef,
    TopGeometry,
    TopShape,
    map_placements,
    project_shapes,
)
from rsi_eda.block.script import Placement, PolygonDef, ScriptIndex


@dataclass(frozen=True)
class BlockDraft:
    parent_digest: str
    revision: str
    actions: tuple[BlockAction, ...]


@dataclass(frozen=True)
class ShapeView:
    cell: str
    layer: int
    datatype: int
    vertices: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class LabelView:
    cell: str
    layer: int
    datatype: int
    text: str
    x: int
    y: int


@dataclass(frozen=True)
class InstanceView:
    parent: str
    child: str
    rot: int
    mirror: bool
    dx: int
    dy: int


@dataclass(frozen=True)
class ReadBack:
    top_cell: str
    dbu: float
    cells: tuple[str, ...]
    layers: tuple[tuple[int, int], ...]
    shapes: tuple[ShapeView, ...]
    labels: tuple[LabelView, ...]
    instances: tuple[InstanceView, ...]


@dataclass(frozen=True)
class RenderOutcome:
    exit_code: int
    log: str = ""


Renderer = Callable[[Path, Path], RenderOutcome]

_PLACEMENT_CALL = re.compile(r"(pya\.(?:Vector|Point)\()\s*(-?\d+)\s*,\s*(-?\d+)\s*(\))")


@dataclass(frozen=True)
class BlockCandidate:
    status: Literal["LOCKED", "REFUSED", "INVALID"]
    reason: str
    parent_digest: str
    revision: str
    script_path: str | None
    script_sha256: str | None
    gds_path: str | None
    gds_sha256: str | None
    differences: tuple[str, ...]
    readback: ReadBack | None = None


def _candidate(
    status: Literal["LOCKED", "REFUSED", "INVALID"],
    reason: str,
    draft: BlockDraft,
    *,
    differences: tuple[str, ...] = (),
    script_path: Path | None = None,
    script_sha256: str | None = None,
    gds_path: Path | None = None,
    gds_sha256: str | None = None,
    readback: ReadBack | None = None,
) -> BlockCandidate:
    return BlockCandidate(
        status,
        reason,
        draft.parent_digest,
        draft.revision,
        None if script_path is None else str(script_path),
        script_sha256,
        None if gds_path is None else str(gds_path),
        gds_sha256,
        differences,
        readback,
    )


def _default_render(script: Path, gds: Path) -> RenderOutcome:
    process = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(script.parent),
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    return RenderOutcome(process.returncode, (process.stdout + process.stderr)[-4000:])


def _canonical(vertices: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    if not vertices:
        return vertices
    index = min(range(len(vertices)), key=lambda i: vertices[i])
    forward = vertices[index:] + vertices[:index]
    return min(forward, forward[:1] + tuple(reversed(forward[1:])))


def _shape_key(
    cell: str, layer: int, datatype: int, vertices: tuple[tuple[int, int], ...]
) -> tuple[str, int, int, tuple[tuple[int, int], ...]]:
    return (cell, layer, datatype, _canonical(vertices))


def _differences(
    index: ScriptIndex,
    readback: ReadBack,
    points: dict[tuple[str, str], list[tuple[int, int]]],
    defs: dict[tuple[str, str], PolygonDef],
    placements: list[Placement],
) -> tuple[str, ...]:
    diffs: list[str] = []
    expected_top = index.top_cell or ""
    if readback.top_cell != expected_top:
        diffs.append(f"top_cell: {readback.top_cell} != {expected_top}")
    if index.dbu is None or readback.dbu != index.dbu * 1e-6 * 1e6:
        diffs.append(f"dbu: {readback.dbu} != {index.dbu}")
    expected_cells = set(index.cells)
    actual_cells = set(readback.cells)
    if expected_cells != actual_cells:
        diffs.append(
            f"cells: missing {sorted(expected_cells - actual_cells)}; "
            f"unexpected {sorted(actual_cells - expected_cells)}"
        )
    expected_layers = {
        (poly.layer, poly.datatype)
        for cell in index.cells.values()
        for poly in cell.polygons
    }
    actual_layers = set(readback.layers)
    if expected_layers != actual_layers:
        diffs.append(
            f"layers: missing {sorted(expected_layers - actual_layers)}; "
            f"unexpected {sorted(actual_layers - expected_layers)}"
        )
    expected_shapes: Counter[tuple[str, int, int, tuple[tuple[int, int], ...]]] = (
        Counter()
    )
    for key, pts in points.items():
        poly = defs[key]
        expected_shapes[_shape_key(key[0], poly.layer, poly.datatype, tuple(pts))] += 1
    actual_shapes: Counter[tuple[str, int, int, tuple[tuple[int, int], ...]]] = (
        Counter()
    )
    for item in readback.shapes:
        actual_shapes[
            _shape_key(item.cell, item.layer, item.datatype, item.vertices)
        ] += 1
    for shape_key, count in (expected_shapes - actual_shapes).items():
        suffix = f" x{count}" if count > 1 else ""
        diffs.append(
            f"missing_shape: {shape_key[0]} {shape_key[1]}/{shape_key[2]} "
            f"{shape_key[3]}{suffix}"
        )
    for shape_key, count in (actual_shapes - expected_shapes).items():
        suffix = f" x{count}" if count > 1 else ""
        diffs.append(
            f"unexpected_shape: {shape_key[0]} {shape_key[1]}/{shape_key[2]} "
            f"{shape_key[3]}{suffix}"
        )
    for label in readback.labels:
        diffs.append(
            f"unexpected_label: {label.cell} {label.layer}/{label.datatype} "
            f"{label.text}@({label.x},{label.y})"
        )
    expected_instances: Counter[tuple[str, str, int, int, int]] = Counter()
    for placement in placements:
        z = (placement.rot | 4) if placement.mirror else (placement.rot & 3)
        expected_instances[
            (placement.parent, placement.definition, z, placement.dx, placement.dy)
        ] += 1
    actual_instances: Counter[tuple[str, str, int, int, int]] = Counter()
    for instance in readback.instances:
        actual_instances[
            (instance.parent, instance.child, instance.rot, instance.dx, instance.dy)
        ] += 1
    for inst_key, count in (expected_instances - actual_instances).items():
        suffix = f" x{count}" if count > 1 else ""
        diffs.append(
            f"missing_instance: {inst_key[0]}->{inst_key[1]} rot={inst_key[2]} "
            f"@({inst_key[3]},{inst_key[4]}){suffix}"
        )
    for inst_key, count in (actual_instances - expected_instances).items():
        suffix = f" x{count}" if count > 1 else ""
        diffs.append(
            f"unexpected_instance: {inst_key[0]}->{inst_key[1]} rot={inst_key[2]} "
            f"@({inst_key[3]},{inst_key[4]}){suffix}"
        )
    return tuple(diffs)


def _readback(gds_path: Path) -> ReadBack:
    layout = db.Layout()
    layout.read(str(gds_path))
    tops = [cell.name for cell in layout.top_cells()]
    top = tops[0] if len(tops) == 1 else ",".join(tops)
    cells = tuple(sorted(cell.name for cell in layout.each_cell()))
    indexes = list(layout.layer_indexes())
    layers = tuple(
        sorted(
            {
                (layout.get_info(li).layer, layout.get_info(li).datatype)
                for li in indexes
            }
        )
    )
    shapes: list[ShapeView] = []
    labels: list[LabelView] = []
    instances: list[InstanceView] = []
    for cell in layout.each_cell():
        for li in indexes:
            info = layout.get_info(li)
            for shape in cell.shapes(li).each():
                if shape.is_box():
                    box = shape.box
                    vertices: tuple[tuple[int, int], ...] = (
                        (box.left, box.bottom),
                        (box.left, box.top),
                        (box.right, box.top),
                        (box.right, box.bottom),
                    )
                    shapes.append(ShapeView(cell.name, info.layer, info.datatype, vertices))
                elif shape.is_polygon():
                    vertices = tuple(
                        (point.x, point.y) for point in shape.polygon.each_point_hull()
                    )
                    shapes.append(ShapeView(cell.name, info.layer, info.datatype, vertices))
                elif shape.is_path():
                    vertices = tuple(
                        (point.x, point.y)
                        for point in shape.path.polygon().each_point_hull()
                    )
                    shapes.append(ShapeView(cell.name, info.layer, info.datatype, vertices))
                elif shape.is_text():
                    trans = shape.text.trans
                    labels.append(
                        LabelView(
                            cell.name,
                            info.layer,
                            info.datatype,
                            str(shape.text.string),
                            trans.disp.x,
                            trans.disp.y,
                        )
                    )
        for inst in cell.each_inst():
            child = layout.cell(inst.cell_index).name
            trans = inst.trans
            instances.append(
                InstanceView(
                    cell.name,
                    child,
                    int(trans.rot),
                    bool(trans.is_mirror()),
                    trans.disp.x,
                    trans.disp.y,
                )
            )
    return ReadBack(
        top,
        layout.dbu,
        cells,
        layers,
        tuple(shapes),
        tuple(labels),
        tuple(instances),
    )


def materialize_block(
    assets: AssetSet,
    index: ScriptIndex,
    permits: tuple[EditPermit, ...],
    draft: BlockDraft,
    out: Path,
    *,
    render: Renderer | None = None,
) -> BlockCandidate:
    """Apply permitted source edits, render in isolation and read the result back."""
    if not assets.runnable:
        return _candidate("REFUSED", "missing_assets", draft)
    if not index.supported or index.top_cell is None or index.dbu is None:
        return _candidate("REFUSED", "unsupported_layout", draft)
    if index.write_span is None:
        return _candidate("REFUSED", "missing_output", draft)

    source = assets.entries["layout_script"].path.read_text()
    projections = project_shapes(index)
    geometry = TopGeometry(
        index.top_cell,
        index.dbu,
        None,
        tuple(TopShape(p.layer, p.datatype, p.vertices) for p in projections),
    )
    placements = map_placements(index, geometry)

    points: dict[tuple[str, str], list[tuple[int, int]]] = {}
    defs: dict[tuple[str, str], PolygonDef] = {}
    for name, cell in index.cells.items():
        for poly in cell.polygons:
            points[(name, poly.name)] = list(poly.points)
            defs[(name, poly.name)] = poly
    placement_list: list[Placement] = list(index.placements)

    def permit_for(action: BlockAction) -> EditPermit | None:
        denied = False
        for permit in permits:
            if permit.action == action:
                if permit.allowed:
                    return permit
                denied = True
        if denied:
            return EditPermit(
                False, "denied_permit", action, None, (), ()
            )
        return None

    replacements: list[tuple[int, int, str]] = []
    edited_polys: set[tuple[str, str]] = set()
    edited_instances: set[int] = set()
    for action in draft.actions:
        permit = permit_for(action)
        if permit is None:
            return _candidate("REFUSED", "missing_permit", draft)
        if not permit.allowed:
            return _candidate("REFUSED", permit.reason, draft)
        if action.kind == "label":
            return _candidate("REFUSED", "label", draft)
        if action.kind == "move_edge":
            if not isinstance(action.edge, EdgeRef) or type(action.delta) is not int:
                return _candidate("REFUSED", "invalid_action", draft)
            result = placements.inverse_edge(action.edge, action.delta)
            if result.ambiguous:
                return _candidate("REFUSED", "ambiguous_source", draft)
            if result.source is None or result.shifted is None:
                return _candidate("REFUSED", "unknown_target", draft)
            source_edge = result.source
            key = (source_edge.cell, source_edge.polygon)
            if key in edited_polys:
                return _candidate("REFUSED", "conflicting_edits", draft)
            poly_def = defs.get(key)
            if poly_def is None:
                return _candidate("REFUSED", "unknown_target", draft)
            new_points: list[tuple[int, int]] = []
            moved = 0
            for x, y in points[key]:
                if source_edge.axis == "x":
                    if x == source_edge.coord and source_edge.lo <= y <= source_edge.hi:
                        new_points.append((result.shifted.coord, y))
                        moved += 1
                        continue
                elif y == source_edge.coord and source_edge.lo <= x <= source_edge.hi:
                    new_points.append((x, result.shifted.coord))
                    moved += 1
                    continue
                new_points.append((x, y))
            if moved < 2:
                return _candidate("REFUSED", "unaligned_source_edge", draft)
            points[key] = new_points
            edited_polys.add(key)
            text = "pya.Polygon([" + ", ".join(
                f"pya.Point({px}, {py})" for px, py in new_points
            ) + "])"
            span = poly_def.expr_span
            replacements.append((span.start, span.end, text))
        elif action.kind == "translate_instance":
            match = re.fullmatch(r"i(\d+)", action.instance or "")
            if match is None:
                return _candidate("REFUSED", "unknown_instance", draft)
            number = int(match.group(1))
            if not 1 <= number <= len(placement_list):
                return _candidate("REFUSED", "unknown_instance", draft)
            idx = number - 1
            if action.axis not in ("x", "y"):
                return _candidate("REFUSED", "invalid_action", draft)
            if type(action.delta) is not int or action.delta == 0:
                return _candidate("REFUSED", "invalid_delta", draft)
            if idx in edited_instances:
                return _candidate("REFUSED", "conflicting_edits", draft)
            placement = placement_list[idx]
            new_dx = placement.dx + (action.delta if action.axis == "x" else 0)
            new_dy = placement.dy + (action.delta if action.axis == "y" else 0)
            span = placement.statement_span
            original = source[span.start : span.end]
            new_slice, count = _PLACEMENT_CALL.subn(
                lambda m: f"{m.group(1)}{new_dx}, {new_dy}{m.group(4)}",
                original,
                count=1,
            )
            if count != 1:
                return _candidate("REFUSED", "unusable_placement", draft)
            placement_list[idx] = replace(placement, dx=new_dx, dy=new_dy)
            edited_instances.add(idx)
            replacements.append((span.start, span.end, new_slice))
        else:
            return _candidate("REFUSED", "unsupported_action", draft)

    out_path = Path(out)
    gds_path = out_path / "layout.gds"
    script_path = out_path / "layout.py"
    write_span = index.write_span
    replacements.append(
        (
            write_span.start,
            write_span.end,
            f"layout.write({json.dumps(str(gds_path))})",
        )
    )
    overlaps = sorted(replacements)
    for (_, end_a, _), (start_b, _, _) in zip(overlaps, overlaps[1:]):
        if start_b < end_a:
            return _candidate("REFUSED", "conflicting_edits", draft)
    text = source
    for start, end, value in sorted(replacements, reverse=True):
        text = text[:start] + value + text[end:]

    out_path.mkdir(parents=True, exist_ok=False)
    with script_path.open("xb") as stream:
        stream.write(text.encode())
    outcome = (render or _default_render)(script_path, gds_path)
    script_digest = sha256(script_path.read_bytes()).hexdigest()
    if outcome.exit_code != 0 or not gds_path.is_file():
        return _candidate(
            "INVALID",
            f"render failed: exit {outcome.exit_code}",
            draft,
            script_path=script_path,
            script_sha256=script_digest,
            differences=("render",),
        )
    readback = _readback(gds_path)
    differences = _differences(index, readback, points, defs, placement_list)
    if differences:
        return _candidate(
            "INVALID",
            "readback drift",
            draft,
            differences=differences,
            script_path=script_path,
            script_sha256=script_digest,
            gds_path=gds_path,
            readback=readback,
        )
    gds_digest = sha256(gds_path.read_bytes()).hexdigest()
    return _candidate(
        "LOCKED",
        "",
        draft,
        script_path=script_path,
        script_sha256=script_digest,
        gds_path=gds_path,
        gds_sha256=gds_digest,
        readback=readback,
    )
