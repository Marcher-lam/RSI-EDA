import hashlib
from collections.abc import Callable, MutableMapping
from dataclasses import replace
from math import inf, nextafter
from pathlib import Path
from typing import cast

import klayout.db as db
import pytest

from rsi_eda.core.geometry import Rect
from rsi_eda.physical.pair_gds import PairLayout, round_trip


def _edit_on_read(monkeypatch: pytest.MonkeyPatch, out: Path, change: str) -> None:
    """Replace this file at the filesystem boundary, after close and before read."""
    read_bytes = Path.read_bytes

    def read_after_edit(path: Path) -> bytes:
        if path == out:
            _edit_file(path, change, read_bytes(path))
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_after_edit)


def _edit_file(path: Path, change: str, original: bytes) -> None:
    disk = db.Layout()
    disk.read_bytes(original)
    top = disk.top_cell()
    index = disk.layer_indexes()[0]
    shapes = top.shapes(index)
    options = db.SaveLayoutOptions()
    match change:
        case "reverse":
            records = [(s.box, s.property(1)) for s in shapes.each()]
            shapes.clear()
            for box, name in reversed(records):
                shapes.insert(box).set_property(1, name)
        case "coordinate":
            moving = next(s for s in shapes.each() if s.property(1) == "moving")
            moving.box = db.Box(15, 0, 24, 8)
        case "unit":
            disk.dbu = 0.002
        case "adjacent-dbu":
            disk.dbu = nextafter(0.1, inf)
        case "user-unit":
            options.gds2_user_units = 0.1
        case "unit-bit":
            unit_data = bytearray(original)
            unit_data[unit_data.index(bytes.fromhex("0014 0305")) + 19] ^= 1
            path.write_bytes(unit_data)
            return
        case "extra":
            shapes.insert(db.Box(0, 0, 10, 8)).set_property(1, "fixed")
        case "top":
            top.name = "OTHER"
        case "instance":
            child = disk.create_cell("EMPTY")
            top.insert(db.CellInstArray(child.cell_index(), db.Trans()))
        case "layer":
            disk.set_info(index, db.LayerInfo(22, 4))
        case "datatype":
            disk.set_info(index, db.LayerInfo(21, 5))
        case "other-layer":
            top.shapes(disk.layer(22, 4)).insert(db.Box(0, 0, 10, 8))
        case "label":
            shapes.insert(db.Text("undeclared", db.Trans()))
        case "triangle":
            fixed = next(s for s in shapes.each() if s.property(1) == "fixed")
            fixed.polygon = db.Polygon([db.Point(0, 0), db.Point(10, 0), db.Point(0, 8)])
        case "swapped-roles":
            for shape in list(shapes.each()):
                role = "fixed" if shape.property(1) == "moving" else "moving"
                shape.set_property(1, role)
        case "missing-role":
            next(shapes.each()).delete_property(1)
        case "duplicate-property":
            # A second PROPATTR 1 / PROPVALUE on one boundary, before ENDEL.
            end = original.index(bytes.fromhex("0004 1100"))
            prop = bytes.fromhex("0006 2b02 0001 000a 2c06") + b"moving"
            path.write_bytes(original[:end] + prop + original[end:])
            return
        case "node":
            # NODE on 21/4 at (0, 0), before ENDSTR. KLayout drops this element.
            end = original.rindex(bytes.fromhex("0004 0700"))
            node = bytes.fromhex(
                "00041500 00060d020015 00062a020004 000c10030000000000000000 00041100"
            )
            path.write_bytes(original[:end] + node + original[end:])
            return
        case "other-format":
            options.format = "OASIS"
        case _:
            raise AssertionError(change)
    disk.write(str(path), options)


@pytest.mark.parametrize("reverse", [False, True], ids=["original", "reordered"])
def test_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    out = tmp_path / "pair.gds"
    layout = PairLayout(
        top_cell="PAIR_TOP",
        dbu=0.0025,
        layer=71,
        datatype=3,
        objects={
            "right_route": Rect(14, 1, 24, 9),
            "left_route": Rect(-3, -1, 10, 8),
        },
    )

    with monkeypatch.context() as patch:
        if reverse:
            _edit_on_read(patch, out, "reverse")
        bound = round_trip(layout, out)

    assert out.is_file()
    raw = out.read_bytes()
    assert raw.startswith(b"\x00\x06\x00\x02")  # GDSII HEADER record
    assert bound.path == out
    assert bound.sha256 == hashlib.sha256(raw).hexdigest()
    assert bound.layout == layout

    # Independently reopen the file and check the role stored on each boundary.
    disk = db.Layout()
    disk.read(str(out))
    assert disk.cells() == 1
    assert [cell.name for cell in disk.top_cells()] == ["PAIR_TOP"]
    assert disk.dbu == 0.0025
    assert [(info.layer, info.datatype) for info in disk.layer_infos()] == [(71, 3)]
    shapes = list(disk.top_cell().each_shape(disk.layer_indexes()[0]))
    assert len(shapes) == 2
    assert all(shape.is_box() for shape in shapes)
    if reverse:
        assert [s.property(1) for s in shapes] == ["left_route", "right_route"]
    assert {shape.property(1): shape.box for shape in shapes} == {
        "left_route": db.Box(-3, -1, 10, 8),
        "right_route": db.Box(14, 1, 24, 9),
    }
    with pytest.raises(TypeError):
        # A frozen record must not leave a mutable mapping behind its digest.
        objects = cast(MutableMapping[str, Rect], bound.layout.objects)
        objects["left_route"] = Rect(0, 0, 1, 1)


@pytest.mark.parametrize(
    "change, reason",
    [
        ("coordinate", "geometry"),
        ("unit", "DBU"),
        ("adjacent-dbu", "DBU"),
        ("user-unit", "DBU"),
        ("unit-bit", "DBU"),
        ("extra", "object"),
        ("top", "top"),
        ("instance", "cell"),
        ("layer", "layer"),
        ("datatype", "datatype"),
        ("other-layer", "layer"),
        ("label", "rectangle"),
        ("triangle", "rectangle"),
        ("swapped-roles", "role"),
        ("missing-role", "role"),
        ("duplicate-property", "role"),
        ("node", "object"),
        ("other-format", "GDSII"),
    ],
)
def test_readback_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str, reason: str
) -> None:
    out = tmp_path / "candidate.gds"
    layout = PairLayout(
        top_cell="CANDIDATE",
        dbu=0.1 if change == "adjacent-dbu" else 0.001,
        layer=21,
        datatype=4,
        objects={"fixed": Rect(0, 0, 10, 8), "moving": Rect(14, 0, 24, 8)},
    )
    _edit_on_read(monkeypatch, out, change)
    with pytest.raises(ValueError, match=reason):
        round_trip(layout, out)


@pytest.fixture
def pair() -> PairLayout:
    return PairLayout(
        "TOP", 0.001, 1, 0, {"a": Rect(0, 0, 10, 8), "b": Rect(14, 0, 24, 8)}
    )


@pytest.mark.parametrize(
    "invalid",
    [
        pytest.param(lambda p: replace(p, objects={"a": Rect(0, 0, 2, 2)}), id="one"),
        pytest.param(
            lambda p: replace(p, objects={**p.objects, "c": Rect(30, 0, 40, 8)}),
            id="three",
        ),
        pytest.param(
            lambda p: replace(p, objects={"": p.objects["a"], "b": p.objects["b"]}),
            id="empty-role",
        ),
        pytest.param(lambda p: replace(p, top_cell=""), id="empty-top"),
        pytest.param(lambda p: replace(p, dbu=0), id="zero-dbu"),
        pytest.param(lambda p: replace(p, dbu=True), id="bool-dbu"),
        pytest.param(lambda p: replace(p, dbu=float("nan")), id="nan-dbu"),
        pytest.param(lambda p: replace(p, layer=True), id="bool-layer"),
        pytest.param(lambda p: replace(p, datatype=65536), id="datatype-overflow"),
    ],
)
def test_invalid_declaration(
    pair: PairLayout, invalid: Callable[[PairLayout], PairLayout]
) -> None:
    with pytest.raises(ValueError):
        invalid(pair)


def test_dbu_in_user_units(tmp_path: Path, pair: PairLayout) -> None:
    # Converting 0.1 µm to metres and back in binary64 loses one ULP.
    layout = replace(pair, dbu=0.1)
    bound = round_trip(layout, tmp_path / "units.gds")
    assert bound.layout == layout


def test_preserve_existing_file(tmp_path: Path, pair: PairLayout) -> None:
    out = tmp_path / "existing.gds"
    out.write_bytes(b"previous evidence")
    with pytest.raises(FileExistsError):
        round_trip(pair, out)
    assert out.read_bytes() == b"previous evidence"
