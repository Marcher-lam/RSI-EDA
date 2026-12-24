"""D05: authorize Block actions from the frozen official permission contract."""

import ast
from dataclasses import dataclass
from typing import Literal

from rsi_eda.block.placement import EdgeProjection, EdgeRef, PlacementMap, SourceEdge
from rsi_eda.block.script import CellDef, PolygonDef

Axis = Literal["x", "y"]

BLOCK_METAL_LAYERS = frozenset({19, 20, 30, 40, 50, 60, 70, 80, 90})
BLOCK_VIA_LAYERS = frozenset({21, 25, 35, 45, 55, 65, 75, 85, 95})
BLOCK_ROUTING_LAYERS = BLOCK_METAL_LAYERS | BLOCK_VIA_LAYERS | {18}


@dataclass(frozen=True)
class BlockPolicy:
    locked_layers: frozenset[tuple[int, int]]
    via_prefix: str
    pin_datatype: int = 251


@dataclass(frozen=True)
class BlockAction:
    kind: Literal["move_edge", "translate_instance", "label"]
    edge: EdgeRef | None = None
    instance: str | None = None
    axis: Axis | None = None
    delta: object = 0


@dataclass(frozen=True)
class EditPermit:
    allowed: bool
    reason: str
    action: BlockAction
    source: SourceEdge | None
    affected: tuple[EdgeProjection, ...]
    instances: tuple[str, ...] = ()


def _official_constants(
    sanity_source: str,
) -> tuple[frozenset[tuple[int, int]], str] | None:
    try:
        tree = ast.parse(sanity_source)
    except SyntaxError:
        return None
    values: dict[str, object] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in (
                    "BLOCK_LOCKED_LAYERS",
                    "VIA_CELL_PREFIX",
                ):
                    try:
                        values[target.id] = ast.literal_eval(node.value)
                    except ValueError:
                        return None
    if set(values) != {"BLOCK_LOCKED_LAYERS", "VIA_CELL_PREFIX"}:
        return None
    raw_layers = values["BLOCK_LOCKED_LAYERS"]
    prefix = values["VIA_CELL_PREFIX"]
    if not isinstance(raw_layers, (set, frozenset, list, tuple)) or not isinstance(
        prefix, str
    ):
        return None
    locked: set[tuple[int, int]] = set()
    for entry in raw_layers:
        if (
            not isinstance(entry, (tuple, list))
            or len(entry) != 2
            or any(type(v) is not int for v in entry)
        ):
            return None
        locked.add((entry[0], entry[1]))
    if not locked or not prefix.strip():
        return None
    return frozenset(locked), prefix


def _definition_problem(
    cell: CellDef, policy: BlockPolicy, via_prefix: str
) -> str | None:
    """Material and protection constraints on a shared VIA definition."""
    if not cell.name.startswith(via_prefix):
        return "fixed_source"
    if not cell.polygons:
        return "via_material"
    layers: set[int] = set()
    for poly in cell.polygons:
        if poly.datatype == policy.pin_datatype:
            return "protected_definition"
        if poly.datatype != 0:
            return "protected_definition"
        if poly.layer not in BLOCK_ROUTING_LAYERS:
            return "protected_definition"
        layers.add(poly.layer)
    if not layers & BLOCK_METAL_LAYERS or not layers & BLOCK_VIA_LAYERS:
        return "via_material"
    return None


def _polygon(
    placements: PlacementMap, source: SourceEdge
) -> PolygonDef | None:
    cell = placements.index.cells.get(source.cell)
    if cell is None:
        return None
    return next(
        (poly for poly in cell.polygons if poly.name == source.polygon), None
    )


def _placement_at(placements: PlacementMap, instance: str) -> int | None:
    for number, _ in enumerate(placements.index.placements, start=1):
        if f"i{number:04d}" == instance:
            return number
    return None


def authorize_block(
    action: BlockAction,
    placements: PlacementMap,
    policy: BlockPolicy,
    sanity_source: str,
) -> EditPermit:
    def refuse(reason: str, source: SourceEdge | None = None) -> EditPermit:
        return EditPermit(False, reason, action, source, ())

    if not policy.locked_layers or not policy.via_prefix.strip():
        return refuse("incomplete_policy")
    parsed = _official_constants(sanity_source)
    if parsed is None:
        return refuse("incomplete_policy")
    locked, via_prefix = parsed
    if policy.locked_layers != locked or policy.via_prefix != via_prefix:
        return refuse("policy_mismatch")

    if action.kind == "label":
        return refuse("label")
    if action.kind == "move_edge":
        if not isinstance(action.edge, EdgeRef) or type(action.delta) is not int:
            return refuse("invalid_delta")
        result = placements.inverse_edge(action.edge, action.delta)
        if result.ambiguous:
            return refuse("ambiguous_source")
        if result.source is None:
            return refuse("unknown_target")
        poly = _polygon(placements, result.source)
        if poly is None:
            return refuse("unknown_target", result.source)
        cell = placements.index.cells[result.source.cell]
        if result.source.cell == placements.index.top_cell:
            if poly.datatype == policy.pin_datatype:
                return refuse("pin", result.source)
            if poly.datatype != 0:
                return refuse("invalid_datatype", result.source)
            if (poly.layer, poly.datatype) in locked:
                return refuse("locked_layer", result.source)
            if poly.layer not in BLOCK_METAL_LAYERS:
                return refuse("fixed_layer", result.source)
            return EditPermit(
                True, "route_edge", action, result.source, result.affected
            )
        problem = _definition_problem(cell, policy, via_prefix)
        if problem is not None:
            return refuse(problem, result.source)
        return EditPermit(
            True, "via_definition_edge", action, result.source, result.affected
        )
    if action.kind == "translate_instance":
        if not isinstance(action.instance, str) or not action.instance:
            return refuse("unknown_instance")
        number = _placement_at(placements, action.instance)
        if number is None:
            return refuse("unknown_instance")
        if action.axis not in ("x", "y"):
            return refuse("invalid_axis")
        if type(action.delta) is not int or action.delta == 0:
            return refuse("invalid_delta")
        placement = placements.index.placements[number - 1]
        definition = placements.index.cells.get(placement.definition)
        if definition is None:
            return refuse("unknown_target")
        problem = _definition_problem(definition, policy, via_prefix)
        if problem is not None:
            return refuse(problem)
        return EditPermit(
            True,
            "via_instance",
            action,
            None,
            (),
            (action.instance,),
        )
    return refuse("unsupported_action")
