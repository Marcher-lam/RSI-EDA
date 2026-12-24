"""D05: authorize Block actions from the frozen official permission contract."""

from rsi_eda.block.permissions import (
    BlockAction,
    BlockPolicy,
    EditPermit,
    authorize_block,
)
from rsi_eda.block.placement import (
    EdgeRef,
    PlacementMap,
    TopGeometry,
    TopShape,
    map_placements,
    project_shapes,
)
from rsi_eda.block.script import parse_script

SANITY = """BLOCK_LOCKED_LAYERS = {
    (1, 0), (2, 0), (7, 0), (8, 0), (10, 0), (11, 0), (12, 0), (13, 0),
    (16, 0), (17, 0), (18, 0), (19, 0), (88, 0), (97, 0), (98, 0), (99, 0),
    (110, 0),
}
VIA_CELL_PREFIX = "VIA_"
"""

POLICY = BlockPolicy(
    locked_layers=frozenset(
        {
            (1, 0),
            (2, 0),
            (7, 0),
            (8, 0),
            (10, 0),
            (11, 0),
            (12, 0),
            (13, 0),
            (16, 0),
            (17, 0),
            (18, 0),
            (19, 0),
            (88, 0),
            (97, 0),
            (98, 0),
            (99, 0),
            (110, 0),
        }
    ),
    via_prefix="VIA_",
)

ROUTE = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_VIA_VIA12 = layout.create_cell("VIA_VIA12")
cell_Block2 = layout.create_cell("Block2")
cell_Block2.name = "Block2"
p0 = pya.Polygon([pya.Point(0, 0), pya.Point(100, 0), pya.Point(100, 60), pya.Point(0, 60)])
cell_Block2.shapes(layout.layer(pya.LayerInfo(20, 0))).insert(p0)
p1 = pya.Polygon([pya.Point(0, 0), pya.Point(80, 0), pya.Point(80, 20), pya.Point(0, 20)])
cell_VIA_VIA12.shapes(layout.layer(pya.LayerInfo(20, 0))).insert(p1)
p2 = pya.Polygon([pya.Point(-10, 0), pya.Point(90, 0), pya.Point(90, 20), pya.Point(-10, 20)])
cell_VIA_VIA12.shapes(layout.layer(pya.LayerInfo(21, 0))).insert(p2)
p3 = pya.Polygon([pya.Point(0, 0), pya.Point(80, 0), pya.Point(80, 20), pya.Point(0, 20)])
cell_VIA_VIA12.shapes(layout.layer(pya.LayerInfo(19, 0))).insert(p3)
cell_Block2.insert(pya.CellInstArray(cell_VIA_VIA12.cell_index(), pya.Trans(0, False, pya.Vector(300, 200))))
layout.write("../gds/Block2.gds")
"""


def _map(source: str) -> PlacementMap:
    index = parse_script(source)
    assert index.supported
    shapes = tuple(
        TopShape(item.layer, item.datatype, item.vertices)
        for item in project_shapes(index)
    )
    geometry = TopGeometry(index.top_cell or "", index.dbu or 0.0, None, shapes)
    return map_placements(index, geometry)


def test_dac_route_permit() -> None:
    placements = _map(ROUTE)

    edge = EdgeRef(layer=20, datatype=0, axis="x", coord=100, lo=0, hi=60)
    route = authorize_block(
        BlockAction(kind="move_edge", edge=edge, delta=10),
        placements,
        POLICY,
        SANITY,
    )
    assert isinstance(route, EditPermit)
    assert route.allowed
    assert route.reason == "route_edge"
    assert route.source is not None
    assert (route.source.cell, route.source.polygon) == ("Block2", "p0")
    assert [p.edge for p in route.affected] == [
        EdgeRef(layer=20, datatype=0, axis="x", coord=110, lo=0, hi=60)
    ]

    via = authorize_block(
        BlockAction(kind="translate_instance", instance="i0001", axis="y", delta=20),
        placements,
        POLICY,
        SANITY,
    )
    assert via.allowed
    assert via.reason == "via_instance"
    assert via.instances == ("i0001",)
    assert via.source is None

    bad_delta = authorize_block(
        BlockAction(kind="translate_instance", instance="i0001", axis="y", delta=2.5),
        placements,
        POLICY,
        SANITY,
    )
    assert not bad_delta.allowed
    assert bad_delta.reason == "invalid_delta"


FIXED = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_BUF = layout.create_cell("BUFx1_ASAP7_75t_R")
cell_VIA_BAD = layout.create_cell("VIA_BAD")
cell_Block2 = layout.create_cell("Block2")
cell_Block2.name = "Block2"
p0 = pya.Polygon([pya.Point(0, 0), pya.Point(100, 0), pya.Point(100, 60), pya.Point(0, 60)])
cell_Block2.shapes(layout.layer(pya.LayerInfo(11, 0))).insert(p0)
p1 = pya.Polygon([pya.Point(200, 0), pya.Point(300, 0), pya.Point(300, 60), pya.Point(200, 60)])
cell_Block2.shapes(layout.layer(pya.LayerInfo(40, 251))).insert(p1)
p2 = pya.Polygon([pya.Point(0, 0), pya.Point(50, 0), pya.Point(50, 50), pya.Point(0, 50)])
cell_BUF.shapes(layout.layer(pya.LayerInfo(20, 0))).insert(p2)
p3 = pya.Polygon([pya.Point(0, 0), pya.Point(40, 0), pya.Point(40, 40), pya.Point(0, 40)])
cell_VIA_BAD.shapes(layout.layer(pya.LayerInfo(40, 251))).insert(p3)
p4 = pya.Polygon([pya.Point(0, 0), pya.Point(40, 0), pya.Point(40, 40), pya.Point(0, 40)])
cell_VIA_BAD.shapes(layout.layer(pya.LayerInfo(20, 0))).insert(p4)
p5 = pya.Polygon([pya.Point(-10, 0), pya.Point(50, 0), pya.Point(50, 20), pya.Point(-10, 20)])
cell_VIA_BAD.shapes(layout.layer(pya.LayerInfo(21, 0))).insert(p5)
cell_Block2.insert(pya.CellInstArray(cell_BUF.cell_index(), pya.Trans(0, False, pya.Vector(500, 0))))
cell_Block2.insert(pya.CellInstArray(cell_VIA_BAD.cell_index(), pya.Trans(0, False, pya.Vector(0, 500))))
layout.write("../gds/Block2.gds")
"""


def test_dac_fixed_source() -> None:
    placements = _map(FIXED)

    def move(edge: EdgeRef) -> EditPermit:
        return authorize_block(
            BlockAction(kind="move_edge", edge=edge, delta=10),
            placements,
            POLICY,
            SANITY,
        )

    fixed = move(EdgeRef(11, 0, "x", 100, 0, 60))
    assert not fixed.allowed
    assert fixed.reason == "locked_layer"

    pin = move(EdgeRef(40, 251, "x", 300, 0, 60))
    assert not pin.allowed
    assert pin.reason == "pin"

    subcell = move(EdgeRef(20, 0, "x", 550, 0, 50))
    assert not subcell.allowed
    assert subcell.reason == "fixed_source"
    assert subcell.source is not None
    assert subcell.source.cell == "BUFx1_ASAP7_75t_R"

    label = authorize_block(
        BlockAction(kind="label", instance="i0001"), placements, POLICY, SANITY
    )
    assert not label.allowed
    assert label.reason == "label"

    protected = authorize_block(
        BlockAction(kind="translate_instance", instance="i0002", axis="x", delta=10),
        placements,
        POLICY,
        SANITY,
    )
    assert not protected.allowed
    assert protected.reason == "protected_definition"

    incomplete = authorize_block(
        BlockAction(kind="translate_instance", instance="i0001", axis="x", delta=10),
        placements,
        BlockPolicy(locked_layers=frozenset(), via_prefix="VIA_"),
        SANITY,
    )
    assert not incomplete.allowed
    assert incomplete.reason == "incomplete_policy"

    mismatch = authorize_block(
        BlockAction(kind="translate_instance", instance="i0001", axis="x", delta=10),
        placements,
        BlockPolicy(locked_layers=POLICY.locked_layers, via_prefix="VIAX_"),
        SANITY,
    )
    assert not mismatch.allowed
    assert mismatch.reason == "policy_mismatch"
