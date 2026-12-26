"""D06: materialize an authorized draft into an isolated script and GDS."""

from hashlib import sha256
from pathlib import Path

from rsi_eda.block.assets import AssetSet, inventory
from rsi_eda.block.materialize import (
    BlockCandidate,
    BlockDraft,
    materialize_block,
)
from rsi_eda.block.permissions import (
    BlockAction,
    BlockPolicy,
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
from rsi_eda.block.script import ScriptIndex, parse_script

SANITY = 'BLOCK_LOCKED_LAYERS = {(11, 0)}\nVIA_CELL_PREFIX = "VIA_"\n'
POLICY = BlockPolicy(locked_layers=frozenset({(11, 0)}), via_prefix="VIA_")

SOURCE = """import pya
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
cell_Block2.insert(pya.CellInstArray(cell_VIA_VIA12.cell_index(), pya.Trans(1, False, pya.Vector(600, 0))))
layout.write("../gds/Block2.gds")
"""


def _bench(root: Path) -> Path:
    content = {
        "testcase/asap7/asap7.lydrc": b"deck-bytes",
        "testcase/asap7/block/layout_script/Block2.py": SOURCE.encode(),
        "testcase/asap7/block/gds/Block2.gds": b"gds-bytes",
        "testcase/asap7/block/drc_report/Block2.drc.json": b"report-bytes",
        "evaluator/process_klayout_reports.py": b"parser-bytes",
        "evaluator/sanity_check.py": b"sanity-bytes",
        "evaluator/score_repair.py": b"score-bytes",
    }
    for name, data in content.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def _canonical(vertices: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    index = min(range(len(vertices)), key=lambda i: vertices[i])
    forward = vertices[index:] + vertices[:index]
    return min(forward, forward[:1] + tuple(reversed(forward[1:])))


def _prepared(
    tmp_path: Path,
) -> tuple[AssetSet, ScriptIndex, PlacementMap, Path]:
    bench = _bench(tmp_path / "bench")
    assets = inventory(bench, "Block2")
    index = parse_script(SOURCE)
    assert index.supported
    shapes = tuple(
        TopShape(item.layer, item.datatype, item.vertices)
        for item in project_shapes(index)
    )
    geometry = TopGeometry(index.top_cell or "", index.dbu or 0.0, None, shapes)
    placements = map_placements(index, geometry)
    return assets, index, placements, bench


def test_dac_candidate_readback(tmp_path: Path) -> None:
    assets, index, placements, _ = _prepared(tmp_path)
    action = BlockAction(
        kind="move_edge",
        edge=EdgeRef(layer=20, datatype=0, axis="x", coord=380, lo=200, hi=220),
        delta=10,
    )
    permit = authorize_block(action, placements, POLICY, SANITY)
    assert permit.allowed
    draft = BlockDraft(parent_digest="a" * 64, revision="r1", actions=(action,))

    out = tmp_path / "out"
    candidate = materialize_block(assets, index, (permit,), draft, out)

    assert isinstance(candidate, BlockCandidate)
    assert candidate.status == "LOCKED"
    assert candidate.reason == ""
    assert candidate.differences == ()
    script_path = out / "layout.py"
    gds_path = out / "layout.gds"
    assert candidate.script_path == str(script_path)
    assert candidate.gds_path == str(gds_path)
    assert candidate.script_sha256 == sha256(script_path.read_bytes()).hexdigest()
    assert candidate.gds_sha256 == sha256(gds_path.read_bytes()).hexdigest()
    script = script_path.read_text()
    assert "pya.Point(90, 0)" in script and "pya.Point(90, 20)" in script
    assert "../gds/Block2.gds" not in script

    readback = candidate.readback
    assert readback is not None
    assert readback.top_cell == "Block2"
    assert abs(readback.dbu - 0.00025) < 1e-12
    assert set(readback.cells) == {"Block2", "VIA_VIA12"}
    canon = {
        (item.cell, item.layer, item.datatype, _canonical(item.vertices))
        for item in readback.shapes
    }
    assert len(canon) == 4
    assert ("VIA_VIA12", 20, 0, _canonical(((0, 0), (90, 0), (90, 20), (0, 20)))) in canon
    assert ("VIA_VIA12", 19, 0, _canonical(((0, 0), (80, 0), (80, 20), (0, 20)))) in canon
    assert ("VIA_VIA12", 21, 0, _canonical(((-10, 0), (90, 0), (90, 20), (-10, 20)))) in canon
    assert ("Block2", 20, 0, _canonical(((0, 0), (100, 0), (100, 60), (0, 60)))) in canon
    assert [(i.parent, i.child, i.rot, i.mirror, i.dx, i.dy) for i in readback.instances] == [
        ("Block2", "VIA_VIA12", 0, False, 300, 200),
        ("Block2", "VIA_VIA12", 1, False, 600, 0),
    ]
    assert readback.labels == ()

    # Every projection of the shared definition follows the single source edit.
    edited = parse_script(script)
    assert edited.supported
    projected = {
        (item.cell, item.layer, item.datatype, _canonical(item.vertices))
        for item in project_shapes(edited)
    }
    assert (
        "VIA_VIA12",
        20,
        0,
        _canonical(((300, 200), (390, 200), (390, 220), (300, 220))),
    ) in projected
    assert (
        "VIA_VIA12",
        20,
        0,
        _canonical(((600, 0), (600, 90), (580, 90), (580, 0))),
    ) in projected


def test_dac_readback_drift(tmp_path: Path) -> None:
    import klayout.db as db

    from rsi_eda.block.materialize import RenderOutcome

    assets, index, _, _ = _prepared(tmp_path)

    def drifted(script: Path, gds: Path) -> RenderOutcome:
        layout = db.Layout()
        layout.dbu = 0.0005
        via = layout.create_cell("VIA_VIA12")
        top = layout.create_cell("Block2")
        layer20 = layout.layer(20, 0)
        layer21 = layout.layer(21, 0)
        layer19 = layout.layer(19, 0)
        via.shapes(layer20).insert(db.Box(0, 0, 80, 20))
        via.shapes(layer21).insert(db.Box(-10, 0, 90, 20))
        via.shapes(layer19).insert(db.Box(0, 0, 80, 20))
        top.shapes(layer20).insert(db.Box(0, 0, 100, 60))
        top.shapes(layer20).insert(db.Text(db.DText("drift", 5.0, 6.0)))
        top.insert(db.CellInstArray(via.cell_index(), db.Trans(0, False, db.Vector(300, 200))))
        layout.write(str(gds))
        return RenderOutcome(0)

    draft = BlockDraft(parent_digest="a" * 64, revision="r1", actions=())
    candidate = materialize_block(
        assets, index, (), draft, tmp_path / "out", render=drifted
    )

    assert candidate.status == "INVALID"
    assert candidate.reason == "readback drift"
    assert candidate.gds_sha256 is None
    assert candidate.script_sha256 is not None
    joined = "\n".join(candidate.differences)
    assert "dbu" in joined
    assert "instance" in joined
    assert "label" in joined
    assert any("drift" in item for item in candidate.differences)
    assert candidate.readback is not None
    assert len(candidate.differences) >= 3

    # Path shapes in the rendered GDS are geometry too and must not be ignored.
    sealed = materialize_block(assets, index, (), draft, tmp_path / "sealed")
    assert sealed.status == "LOCKED"
    sealed_gds = sealed.gds_path
    assert sealed_gds is not None

    def extra_path(script: Path, gds: Path) -> RenderOutcome:
        layout = db.Layout()
        layout.read(sealed_gds)
        top = layout.top_cell()
        layer = layout.layer(20, 0)
        top.shapes(layer).insert(
            db.Path([db.Point(200, 80), db.Point(240, 190)], 4)
        )
        layout.write(str(gds))
        return RenderOutcome(0)

    path_candidate = materialize_block(
        assets, index, (), draft, tmp_path / "extra", render=extra_path
    )
    assert path_candidate.status == "INVALID"
    assert path_candidate.reason == "readback drift"
    assert path_candidate.gds_sha256 is None
    assert path_candidate.readback is not None
    assert any(
        "unexpected_shape" in item for item in path_candidate.differences
    )
