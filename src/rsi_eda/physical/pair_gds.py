"""Bind two named rectangles to a GDSII file."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from struct import unpack_from
from types import MappingProxyType

import klayout.db as db

from rsi_eda.core.geometry import Rect

# GDSII property numbers are local to the producing application.
_ROLE_PROPERTY = 1
_GDS_HEADER = b"\x00\x06\x00\x02"
_UNITS = 0x0305
_ENDEL = 0x1100


@dataclass(frozen=True)
class PairLayout:
    """One flat layer with two roles. DBU is in µm, coordinates are in DBU."""

    top_cell: str
    dbu: float
    layer: int
    datatype: int
    objects: Mapping[str, Rect]

    def __post_init__(self) -> None:
        if not self.top_cell.strip():
            raise ValueError("expected a named top cell")
        if isinstance(self.dbu, bool) or not isfinite(self.dbu) or self.dbu <= 0:
            raise ValueError("DBU must be finite and positive")
        for value in (self.layer, self.datatype):
            if type(value) is not int or not 0 <= value <= 65535:
                raise ValueError("GDS layer and datatype must be unsigned 16-bit integers")
        objects = dict(self.objects)
        if len(objects) != 2 or any(not role.strip() for role in objects):
            raise ValueError("expected two named objects")
        object.__setattr__(self, "objects", MappingProxyType(objects))


@dataclass(frozen=True)
class BoundGds:
    """The file reference, its byte digest, and the layout decoded from those bytes."""

    path: Path
    sha256: str
    layout: PairLayout


def _encode(layout: PairLayout) -> bytes:
    source = db.Layout()
    source.dbu = layout.dbu
    top = source.create_cell(layout.top_cell)
    layer = source.layer(layout.layer, layout.datatype)
    for role, rect in layout.objects.items():
        box = db.Box(rect.x0, rect.y0, rect.x1, rect.y1)
        top.shapes(layer).insert(box).set_property(_ROLE_PROPERTY, role)

    options = db.SaveLayoutOptions()
    options.format = "GDS2"
    options.gds2_write_timestamps = False
    return source.write_bytes(options)


def _stream_units(raw: bytes) -> bytes:
    """Retain both GDS reals and count even elements skipped by KLayout (NODE)."""
    offset = elements = 0
    units = b""
    while offset + 4 <= len(raw):
        size, tag = unpack_from(">HH", raw, offset)
        if size < 4 or size % 2 or offset + size > len(raw):
            raise ValueError("invalid GDSII record length")
        if tag == _UNITS:
            if units or size != 20:
                raise ValueError("invalid GDS DBU record")
            units = raw[offset + 4 : offset + size]
        elif tag == _ENDEL:
            elements += 1
        offset += size
    if offset != len(raw) or not units:
        raise ValueError("incomplete GDSII stream")
    if elements != 2:
        raise ValueError(f"expected two GDS objects, found {elements}")
    return units


def _readback(raw: bytes, expected: PairLayout, units: bytes) -> PairLayout:
    # KLayout auto-detects multiple formats, including OASIS.
    if not raw.startswith(_GDS_HEADER):
        raise ValueError("missing GDSII HEADER record")
    disk = db.Layout()
    disk.read_bytes(raw)
    # KLayout converts µm to metres on write and back on read. Match that
    # conversion exactly, then check the original UNITS bytes without tolerance.
    if disk.dbu != expected.dbu * 1e-6 * 1e6:
        raise ValueError(f"GDS DBU mismatch: {disk.dbu} != {expected.dbu}")
    if disk.cells() != 1:
        raise ValueError("expected one flat GDS cell")
    cell = disk.top_cell()
    if cell.name != expected.top_cell:
        raise ValueError(f"GDS top cell mismatch: {cell.name!r} != {expected.top_cell!r}")
    layers = [(i.layer, i.datatype) for i in disk.layer_infos()]
    if layers != [(expected.layer, expected.datatype)]:
        raise ValueError(f"GDS layer/datatype mismatch: {layers}")
    layer, datatype = layers[0]

    objects: dict[str, Rect] = {}
    for shape in cell.each_shape(disk.layer_indexes()[0]):
        if not shape.is_box():
            raise ValueError("expected a GDS rectangle")
        properties = disk.properties(shape.prop_id)
        if len(properties) != 1 or properties[0][0] != _ROLE_PROPERTY:
            raise ValueError("expected exactly one GDS role property")
        role = properties[0][1]
        if not isinstance(role, str) or role not in expected.objects:
            raise ValueError(f"missing or unknown GDS role: {role!r}")
        if role in objects:
            raise ValueError(f"duplicate GDS object for {role!r}")
        box = shape.bbox()
        objects[role] = Rect(box.left, box.bottom, box.right, box.top)
    if objects != expected.objects:
        raise ValueError(f"GDS role or geometry mismatch: {objects}")
    if _stream_units(raw) != units:
        raise ValueError("GDS DBU or user unit changed on disk")
    # Both encoded units match. Keep the verified µm value without a second
    # metres-to-µm conversion (e.g. 0.1 would become 0.09999999999999999).
    return PairLayout(cell.name, expected.dbu, layer, datatype, objects)


def round_trip(layout: PairLayout, out: Path) -> BoundGds:
    """Create a new GDSII file. Only a matching readback earns a binding."""
    payload = _encode(layout)
    with out.open("xb") as stream:
        stream.write(payload)

    raw = out.read_bytes()
    actual = _readback(raw, layout, _stream_units(payload))
    return BoundGds(out, sha256(raw).hexdigest(), actual)
