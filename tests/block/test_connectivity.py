"""D07: compare routing partitions by source identity across shared placements."""

from rsi_eda.block.connectivity import (
    Endpoint,
    Extraction,
    RouteCheck,
    RouteLayout,
    compare_routes,
    route_layout,
)
from rsi_eda.block.script import parse_script

REFERENCE = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_VIA_V1 = layout.create_cell("VIA_V1")
cell_Block2 = layout.create_cell("Block2")
cell_Block2.name = "Block2"
p0 = pya.Polygon([pya.Point(0, 0), pya.Point(100, 0), pya.Point(100, 20), pya.Point(0, 20)])
cell_Block2.shapes(layout.layer(pya.LayerInfo(19, 0))).insert(p0)
p1 = pya.Polygon([pya.Point(200, 0), pya.Point(300, 0), pya.Point(300, 20), pya.Point(200, 20)])
cell_Block2.shapes(layout.layer(pya.LayerInfo(19, 0))).insert(p1)
p2 = pya.Polygon([pya.Point(0, 0), pya.Point(20, 0), pya.Point(20, 20), pya.Point(0, 20)])
cell_VIA_V1.shapes(layout.layer(pya.LayerInfo(19, 0))).insert(p2)
p3 = pya.Polygon([pya.Point(0, 0), pya.Point(20, 0), pya.Point(20, 20), pya.Point(0, 20)])
cell_VIA_V1.shapes(layout.layer(pya.LayerInfo(21, 0))).insert(p3)
p4 = pya.Polygon([pya.Point(0, 0), pya.Point(20, 0), pya.Point(20, 20), pya.Point(0, 20)])
cell_VIA_V1.shapes(layout.layer(pya.LayerInfo(20, 0))).insert(p4)
cell_Block2.insert(pya.CellInstArray(cell_VIA_V1.cell_index(), pya.Trans(0, False, pya.Vector(90, 0))))
cell_Block2.insert(pya.CellInstArray(cell_VIA_V1.cell_index(), pya.Trans(0, False, pya.Vector(190, 0))))
layout.write("../gds/Block2.gds")
"""

# One shared-definition edit: M2 member grows from 20 to 120 wide.
CANDIDATE = REFERENCE.replace(
    "p4 = pya.Polygon([pya.Point(0, 0), pya.Point(20, 0), pya.Point(20, 20), pya.Point(0, 20)])",
    "p4 = pya.Polygon([pya.Point(0, 0), pya.Point(120, 0), pya.Point(120, 20), pya.Point(0, 20)])",
)


def _layout(source: str) -> RouteLayout:
    index = parse_script(source)
    assert index.supported
    return route_layout(index)


# A concave metal whose bounding box contains a void; the via starts inside the
# void (bounding boxes already overlap) and moves onto the real metal edge.
CONCAVE_REFERENCE = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_Block2 = layout.create_cell("Block2")
cell_Block2.name = "Block2"
p0 = pya.Polygon([pya.Point(0, 0), pya.Point(100, 0), pya.Point(100, 50), pya.Point(50, 50), pya.Point(50, 100), pya.Point(0, 100)])
cell_Block2.shapes(layout.layer(pya.LayerInfo(19, 0))).insert(p0)
p1 = pya.Polygon([pya.Point(60, 60), pya.Point(70, 60), pya.Point(70, 70), pya.Point(60, 70)])
cell_Block2.shapes(layout.layer(pya.LayerInfo(21, 0))).insert(p1)
layout.write("../gds/Block2.gds")
"""

CONCAVE_CANDIDATE = CONCAVE_REFERENCE.replace(
    "p1 = pya.Polygon([pya.Point(60, 60), pya.Point(70, 60), pya.Point(70, 70), pya.Point(60, 70)])",
    "p1 = pya.Polygon([pya.Point(45, 60), pya.Point(55, 60), pya.Point(55, 70), pya.Point(45, 70)])",
)


def test_dac_remote_short() -> None:
    reference = _layout(REFERENCE)
    candidate = _layout(CANDIDATE)
    extraction = Extraction(lvs_evidence="declared-lvs")

    result = compare_routes(reference, candidate, extraction)

    assert isinstance(result, RouteCheck)
    assert result.status == "REJECTED"
    assert not result.commit_allowed
    assert len(result.shorts) == 1
    short = result.shorts[0]
    assert "i0002" in short.instances
    assert len(short.components) == 2
    assert set(result.scope) >= {19, 20, 21}

    concave = compare_routes(
        _layout(CONCAVE_REFERENCE), _layout(CONCAVE_CANDIDATE), extraction
    )
    assert concave.status == "REJECTED"
    assert not concave.commit_allowed
    assert len(concave.shorts) == 1
    assert concave.shorts[0].components



def test_dac_endpoint_missing() -> None:
    layout = _layout(REFERENCE)

    missing_endpoint = compare_routes(
        layout,
        layout,
        Extraction(
            endpoints=(Endpoint(layer=20, points=((0, 0), (0, 20), (20, 20), (20, 0))),),
            lvs_evidence="declared-lvs",
        ),
    )
    assert missing_endpoint.status == "UNVERIFIED"
    assert not missing_endpoint.commit_allowed
    assert missing_endpoint.shorts == ()
    assert len(missing_endpoint.missing_endpoints) == 1

    missing_lvs = compare_routes(
        layout,
        layout,
        Extraction(endpoints=(), lvs_evidence=None, require_lvs=True),
    )
    assert missing_lvs.status == "UNVERIFIED"
    assert not missing_lvs.commit_allowed
    assert missing_lvs.lvs == "missing"
    assert "lvs" in missing_lvs.reason

    present = compare_routes(
        layout,
        layout,
        Extraction(
            endpoints=(Endpoint(layer=20, points=((90, 0), (110, 0), (110, 20), (90, 20))),),
            lvs_evidence="declared-lvs",
            extra_scope=("pin-endpoints",),
        ),
    )
    assert present.status == "PASSED"
    assert present.commit_allowed
    assert present.lvs == "declared"
    assert present.missing_endpoints == ()
    assert present.extra_scope == ("pin-endpoints",)
