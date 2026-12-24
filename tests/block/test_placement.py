"""D04: map source geometry to top-level occurrences and back."""

from rsi_eda.block.placement import (
    EdgeProjection,
    EdgeRef,
    InverseEdge,
    PlacementMap,
    SourceEdge,
    TopGeometry,
    TopShape,
    map_placements,
)
from rsi_eda.block.script import parse_script

SOURCE = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_VIA_VIA12 = layout.create_cell("VIA_VIA12")
cell_Block2 = layout.create_cell("Block2")
cell_Block2.name = "Block2"
p0 = pya.Polygon([pya.Point(0, 0), pya.Point(100, 0), pya.Point(100, 40), pya.Point(0, 40)])
cell_VIA_VIA12.shapes(layout.layer(pya.LayerInfo(20, 0))).insert(p0)
cell_Block2.insert(pya.CellInstArray(cell_VIA_VIA12.cell_index(), pya.Trans(1, False, pya.Vector(1000, 0))))
cell_Block2.insert(pya.CellInstArray(cell_VIA_VIA12.cell_index(), pya.Trans(0, True, pya.Vector(0, 2000))))
layout.write("../gds/Block2.gds")
"""

ROTATED = ((1000, 0), (1000, 100), (960, 100), (960, 0))
MIRRORED = ((0, 2000), (0, 1960), (100, 1960), (100, 2000))


def _geometry() -> TopGeometry:
    return TopGeometry(
        top_cell="Block2",
        dbu=0.00025,
        outline=None,
        shapes=(
            TopShape(20, 0, ROTATED),
            TopShape(20, 0, MIRRORED),
        ),
    )


def _map() -> PlacementMap:
    index = parse_script(SOURCE)
    assert index.supported
    return map_placements(index, _geometry())


def test_dac_transform_roundtrip() -> None:
    placements = _map()
    assert len(placements.projections) == 2
    assert {p.instance for p in placements.projections} == {"i0001", "i0002"}
    assert placements.unmatched == ()

    first_shape = placements.contributors(0)
    assert [(p.instance, p.cell, p.polygon) for p in first_shape] == [
        ("i0001", "VIA_VIA12", "p0")
    ]
    assert placements.contributors(1) == (placements.projections[1],)

    top_edge = EdgeRef(layer=20, datatype=0, axis="x", coord=1000, lo=0, hi=100)
    result: InverseEdge = placements.inverse_edge(top_edge, delta=10)
    assert not result.ambiguous
    assert result.source == SourceEdge("VIA_VIA12", "p0", "y", 0, 0, 100)
    assert result.shifted == SourceEdge("VIA_VIA12", "p0", "y", -10, 0, 100)
    assert len(result.candidates) == 1

    affected = {item.instance: item for item in result.affected}
    assert set(affected) == {"i0001", "i0002"}
    assert affected["i0001"].edge == EdgeRef(20, 0, "x", 1010, 0, 100)
    assert affected["i0002"].edge == EdgeRef(20, 0, "y", 2010, 0, 100)
    for item in result.affected:
        assert isinstance(item, EdgeProjection)
        assert (item.cell, item.polygon) == ("VIA_VIA12", "p0")


AMBIGUOUS = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_VIA_VIA12 = layout.create_cell("VIA_VIA12")
cell_Block2 = layout.create_cell("Block2")
cell_Block2.name = "Block2"
p0 = pya.Polygon([pya.Point(0, 0), pya.Point(100, 0), pya.Point(100, 40), pya.Point(0, 40)])
cell_VIA_VIA12.shapes(layout.layer(pya.LayerInfo(20, 0))).insert(p0)
p1 = pya.Polygon([pya.Point(100, 0), pya.Point(200, 0), pya.Point(200, 40), pya.Point(100, 40)])
cell_VIA_VIA12.shapes(layout.layer(pya.LayerInfo(20, 0))).insert(p1)
cell_Block2.insert(pya.CellInstArray(cell_VIA_VIA12.cell_index(), pya.Trans(0, False, pya.Vector(0, 0))))
layout.write("../gds/Block2.gds")
"""


def test_dac_source_ambiguous() -> None:
    index = parse_script(AMBIGUOUS)
    assert index.supported
    geometry = TopGeometry(
        top_cell="Block2",
        dbu=0.00025,
        outline=None,
        shapes=(
            TopShape(20, 0, ((0, 0), (100, 0), (100, 40), (0, 40))),
            TopShape(20, 0, ((100, 0), (200, 0), (200, 40), (100, 40))),
        ),
    )
    placements = map_placements(index, geometry)
    shared_edge = EdgeRef(layer=20, datatype=0, axis="x", coord=100, lo=0, hi=40)

    result = placements.inverse_edge(shared_edge, delta=5)

    assert result.ambiguous
    assert result.source is None
    assert result.shifted is None
    assert result.affected == ()
    assert len(result.candidates) == 2
    assert {(c.polygon, c.cell, c.axis, c.coord) for c in result.candidates} == {
        ("p0", "VIA_VIA12", "x", 100),
        ("p1", "VIA_VIA12", "x", 100),
    }
