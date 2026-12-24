"""D03: statically index the official block layout script."""

from rsi_eda.block.script import ScriptIndex, parse_script

SOURCE = """import pya

layout = pya.Layout()
layout.dbu = 0.00025
cell_VIA_VIA12 = layout.create_cell("VIA_VIA12")
cell_Block2 = layout.create_cell("Block2")

cell_Block2.name = "Block2"

p0 = pya.Polygon([pya.Point(0, 0), pya.Point(0, 60), pya.Point(100, 60), pya.Point(100, 0)])
cell_VIA_VIA12.shapes(layout.layer(pya.LayerInfo(20, 0))).insert(p0)
p1 = pya.Polygon([pya.Point(-20, 0), pya.Point(-20, 20), pya.Point(20, 20), pya.Point(20, 0)])
cell_VIA_VIA12.shapes(layout.layer(pya.LayerInfo(19, 0))).insert(p1)
p2 = pya.Polygon([pya.Point(0, 0), pya.Point(0, 100), pya.Point(300, 100), pya.Point(300, 0)])
cell_Block2.shapes(layout.layer(pya.LayerInfo(40, 0))).insert(p2)
cell_Block2.insert(pya.CellInstArray(cell_VIA_VIA12.cell_index(), pya.Trans(0, False, pya.Vector(50, 50))))
cell_Block2.insert(pya.CellInstArray(cell_VIA_VIA12.cell_index(), pya.Trans(1, False, pya.Vector(200, 50))))
layout.write("../gds/Block2.gds")
"""


def test_dac_script_index() -> None:
    index = parse_script(SOURCE)

    assert isinstance(index, ScriptIndex)
    assert index.supported
    assert index.issues == ()
    assert index.top_cell == "Block2"
    assert index.dbu == 0.00025
    assert set(index.cells) == {"VIA_VIA12", "Block2"}

    via = index.cells["VIA_VIA12"]
    assert len(via.polygons) == 2
    first = via.polygons[0]
    assert first.name == "p0"
    assert (first.layer, first.datatype) == (20, 0)
    assert first.points == ((0, 0), (0, 60), (100, 60), (100, 0))
    assert first.line == 10
    assert SOURCE[first.expr_span.start : first.expr_span.end] == (
        "pya.Polygon([pya.Point(0, 0), pya.Point(0, 60), "
        "pya.Point(100, 60), pya.Point(100, 0)])"
    )
    assert SOURCE[first.statement_span.start : first.statement_span.end].startswith(
        "p0 = pya.Polygon("
    )

    top = index.cells["Block2"]
    assert [poly.name for poly in top.polygons] == ["p2"]

    assert len(index.placements) == 2
    one, two = index.placements
    assert (one.parent, one.definition) == ("Block2", "VIA_VIA12")
    assert (one.rot, one.mirror, one.dx, one.dy) == (0, False, 50, 50)
    assert one.line == 16
    assert SOURCE[one.statement_span.start : one.statement_span.end].startswith(
        "cell_Block2.insert(pya.CellInstArray("
    )
    assert (two.parent, two.definition) == ("Block2", "VIA_VIA12")
    assert (two.rot, two.mirror, two.dx, two.dy) == (1, False, 200, 50)
    assert two.line == 17

    assert index.write_path == "../gds/Block2.gds"
    assert index.write_line == 18
    assert index.write_span is not None
    assert SOURCE[index.write_span.start : index.write_span.end] == (
        'layout.write("../gds/Block2.gds")'
    )


def _issues_at(index: ScriptIndex) -> dict[int, list[str]]:
    found: dict[int, list[str]] = {}
    for issue in index.issues:
        assert issue.code == "UNSUPPORTED_LAYOUT"
        found.setdefault(issue.line, []).append(issue.detail)
    return found


def test_dac_dynamic_output() -> None:
    dynamic = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_Block2 = layout.create_cell("Block2")
for i in range(2):
    p0 = pya.Polygon([pya.Point(0, 0), pya.Point(0, 10), pya.Point(10, 10), pya.Point(10, 0)])
    cell_Block2.shapes(layout.layer(pya.LayerInfo(40, 0))).insert(p0)
layout.write("out.gds")
"""
    index = parse_script(dynamic)
    assert not index.supported
    found = _issues_at(index)
    assert 5 in found and 6 in found and 7 in found

    nested = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_Inner = layout.create_cell("Inner")
cell_Block2 = layout.create_cell("Block2")
cell_Block2.name = "Block2"
p0 = pya.Polygon([pya.Point(0, 0), pya.Point(0, 10), pya.Point(10, 10), pya.Point(10, 0)])
cell_Inner.shapes(layout.layer(pya.LayerInfo(40, 0))).insert(p0)
cell_Inner.insert(pya.CellInstArray(cell_Inner.cell_index(), pya.Trans(0, False, pya.Vector(0, 0))))
cell_Block2.insert(pya.CellInstArray(cell_Inner.cell_index(), pya.Trans(0, False, pya.Vector(0, 0))))
layout.write("out.gds")
"""
    index = parse_script(nested)
    assert not index.supported
    found = _issues_at(index)
    assert 9 in found and 10 not in found
    assert any("nested" in detail for detail in found[9])

    multi = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_Block2 = layout.create_cell("Block2")
p0 = pya.Polygon([pya.Point(0, 0), pya.Point(0, 10), pya.Point(10, 10), pya.Point(10, 0)])
cell_Block2.shapes(layout.layer(pya.LayerInfo(40, 0))).insert(p0)
layout.write("/tmp/a.gds")
layout.write("/tmp/b.gds")
"""
    index = parse_script(multi)
    assert not index.supported
    found = _issues_at(index)
    assert 8 in found and 7 not in found
    assert index.write_path is None
