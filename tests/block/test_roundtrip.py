"""D11: calibrate the original image against the unmodified script render."""

import json
import re
import sys
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any

import klayout.db as db

from rsi_eda.block.assets import inventory
from rsi_eda.block.roundtrip import (
    Calibration,
    RoundtripDrc,
    RoundtripPolicy,
    RoundtripProfile,
    calibrate_case,
)
from rsi_eda.block.sanity import ProcessResult

_CASE = "Block2"
_DECK = b"deck-bytes"

SOURCE = """import pya
layout = pya.Layout()
layout.dbu = 0.00025
cell_VIA_V1 = layout.create_cell("VIA_V1")
cell_Block2 = layout.create_cell("Block2")
cell_Block2.name = "Block2"
p0 = pya.Polygon([pya.Point(0, 0), pya.Point(100, 0), pya.Point(100, 20), pya.Point(0, 20)])
cell_Block2.shapes(layout.layer(pya.LayerInfo(20, 0))).insert(p0)
p1 = pya.Polygon([pya.Point(0, 0), pya.Point(20, 0), pya.Point(20, 20), pya.Point(0, 20)])
cell_VIA_V1.shapes(layout.layer(pya.LayerInfo(20, 0))).insert(p1)
cell_Block2.insert(pya.CellInstArray(cell_VIA_V1.cell_index(), pya.Trans(0, False, pya.Vector(50, 0))))
layout.write("../gds/Block2.gds")
"""


def _poly_um(x0: int, y0: int, x1: int, y1: int) -> str:
    def um(value: int) -> str:
        return format(value / 4000, ".10g")

    return (
        f"polygon: ({um(x0)},{um(y0)};{um(x0)},{um(y1)};"
        f"{um(x1)},{um(y1)};{um(x1)},{um(y0)})"
    )


def _raw_xml(items: list[tuple[str, list[str]]]) -> str:
    categories = sorted({rule for rule, _ in items})
    body = []
    for rule, values in items:
        rendered = "".join(f"<value>{value}</value>" for value in values)
        body.append(
            f"    <item><category>'{rule}'</category><values>{rendered}</values></item>"
        )
    cats = "".join(
        f"<category><name>'{rule}'</name><description>{rule}</description></category>"
        for rule in categories
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<report-database><top-cell>Block2</top-cell>"
        f"<categories>{cats}</categories>"
        "<items>\n" + "\n".join(body) + "\n  </items></report-database>\n"
    )


class ControlledParser:
    def parse_lyrpt(self, path: str) -> dict[str, Any]:
        import xml.etree.ElementTree as ET

        root = ET.parse(path).getroot()
        top = root.findtext("top-cell") or ""
        descriptions = {
            (cat.findtext("name") or "").strip("'"): (cat.findtext("description") or "")
            for cat in root.findall("categories/category")
        }
        violations: dict[str, list[dict[str, Any]]] = {}
        for item in root.findall("items/item"):
            rule = (item.findtext("category") or "").strip("'")
            for value in item.findall("values/value"):
                text = (value.text or "").strip()
                match = re.fullmatch(r"polygon:\s*\(([^)]*)\)", text)
                if not match:
                    print(f"WARNING: bad geometry {text!r}", file=sys.stderr)
                    continue
                points = [
                    [int(round(float(tok.split(",")[0]) * 4000)),
                     int(round(float(tok.split(",")[1]) * 4000))]
                    for tok in match.group(1).split(";")
                ]
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                violations.setdefault(rule, []).append(
                    {
                        "type": "polygon",
                        "vertices": points,
                        "bbox": [min(xs), min(ys), max(xs), max(ys)],
                    }
                )
        return {
            "top_cell": top,
            "description_map": descriptions,
            "violations_by_rule": violations,
        }

    def build_drc_json(
        self, parsed: dict[str, Any], case_name: str, design_type: str
    ) -> dict[str, Any]:
        by_rule = parsed["violations_by_rule"]
        descriptions = parsed["description_map"]
        rules: dict[str, Any] = {}
        total = 0
        for rule, violations in by_rule.items():
            total += len(violations)
            rules[rule] = {
                "violation_count": len(violations),
                "description": descriptions.get(rule, ""),
                "violations": violations,
            }
        return {
            "case_name": case_name,
            "design_type": design_type,
            "total_violations": total,
            "total_rules_violated": len(rules),
            "rules": rules,
        }

    def apply_dot_to_polygon_lookup(
        self, data: dict[str, Any], layout_script_path: str
    ) -> int:
        return 0

    def dedupe_violations(self, data: dict[str, Any]) -> int:
        removed = 0
        for info in data["rules"].values():
            seen: set[str] = set()
            kept = []
            for violation in info["violations"]:
                key = self._violation_dedupe_key(violation)
                if key in seen:
                    removed += 1
                    continue
                seen.add(key)
                kept.append(violation)
            info["violations"] = kept
            info["violation_count"] = len(kept)
        data["total_violations"] = sum(
            info["violation_count"] for info in data["rules"].values()
        )
        return removed

    def _violation_dedupe_key(self, violation: dict[str, Any]) -> str:
        if "type" not in violation or "bbox" not in violation:
            raise ValueError("violation has no position key")
        return str(json.dumps(violation, sort_keys=True))


def _original_gds(
    path: Path, *, extra_path: bool = False, mirror: bool = False
) -> str:
    layout = db.Layout()
    layout.dbu = 0.00025
    via = layout.create_cell("VIA_V1")
    top = layout.create_cell("Block2")
    layer = layout.layer(20, 0)
    via.shapes(layer).insert(db.Box(0, 0, 20, 20))
    top.shapes(layer).insert(db.Box(0, 0, 100, 20))
    if extra_path:
        top.shapes(layer).insert(
            db.Path([db.Point(200, 80), db.Point(240, 190)], 4)
        )
    top.insert(db.CellInstArray(via.cell_index(), db.Trans(0, mirror, db.Vector(50, 0))))
    layout.write(str(path))
    raw = bytearray(path.read_bytes())
    marker = raw.find(b"\x00\x1c\x01\x02")
    assert marker >= 0
    raw[marker + 4] ^= 0x01
    path.write_bytes(bytes(raw))
    return sha256(bytes(raw)).hexdigest()


def _bench(
    root: Path,
    *,
    golden_json: str,
    extra_path: bool = False,
    mirror: bool = False,
) -> tuple[Path, str]:
    root.mkdir(parents=True, exist_ok=True)
    original = root / "testcase/asap7/block/gds/Block2.gds"
    original.parent.mkdir(parents=True, exist_ok=True)
    original_digest = _original_gds(
        original, extra_path=extra_path, mirror=mirror
    )
    content = {
        "testcase/asap7/asap7.lydrc": _DECK,
        "testcase/asap7/block/layout_script/Block2.py": SOURCE.encode(),
        "testcase/asap7/block/drc_report/Block2.drc.json": golden_json.encode(),
        "evaluator/process_klayout_reports.py": b"parser-bytes",
        "evaluator/sanity_check.py": b"sanity-bytes",
        "evaluator/score_repair.py": b"score-bytes",
    }
    for name, data in content.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root, original_digest


def _parse_raw_text(parser: ControlledParser, text: str, tmp: Path, name: str) -> str:
    tmp.mkdir(parents=True, exist_ok=True)
    raw = tmp / f"{name}.lyrpt"
    raw.write_text(text)
    parsed = parser.parse_lyrpt(str(raw))
    data = parser.build_drc_json(parsed, _CASE, "block")
    parser.dedupe_violations(data)
    return json.dumps(data)


def _sanity_runner(command: tuple[str, ...]) -> ProcessResult:
    for item in command:
        if item.startswith("sanity_json_out="):
            Path(item.split("=", 1)[1]).write_text(
                '{"passed": true, "connectivity_preserved": true, '
                '"seeds_checked": 3, "details": "ok"}'
            )
    return ProcessResult(0, "sanity log\n")


def _profile(
    tmp: Path,
    parser: ControlledParser,
    *,
    original_raw: str,
    candidate_raw: str,
    original_digest: str,
) -> RoundtripProfile:
    golden_file = tmp / "golden.lyrpt"
    original_file = tmp / "original.lyrpt"
    candidate_file = tmp / "candidate.lyrpt"
    original_file.write_text(original_raw)
    candidate_file.write_text(candidate_raw)

    def drc(gds: Path, script: Path) -> RoundtripDrc:
        digest = sha256(gds.read_bytes()).hexdigest()
        source = original_file if digest == original_digest else candidate_file
        return RoundtripDrc("VERIFIED", source, "")

    return RoundtripProfile(
        case=_CASE,
        top_cell=_CASE,
        dbu_nm=Decimal("0.25"),
        deck_sha256=sha256(_DECK).hexdigest(),
        parser=parser,
        workdir=tmp / "cal",
        drc=drc,
        sanity_runner=_sanity_runner,
    )


def test_dac_roundtrip_bound(tmp_path: Path) -> None:
    parser = ControlledParser()
    raw = _raw_xml([("M1.S.1", [_poly_um(4000, 4000, 8000, 8000)])])
    golden_json = _parse_raw_text(parser, raw, tmp_path, "golden-source")
    bench, original_digest = _bench(tmp_path / "bench", golden_json=golden_json)
    assets = inventory(bench, _CASE)
    profile = _profile(
        tmp_path,
        parser,
        original_raw=raw,
        candidate_raw=raw,
        original_digest=original_digest,
    )
    (tmp_path / "golden.lyrpt").write_text(raw)

    calibration = calibrate_case(
        assets, profile, RoundtripPolicy(required_rules=("M1.S.1",))
    )

    assert isinstance(calibration, Calibration)
    assert calibration.status == "QUALIFIED"
    assert calibration.reason == ""
    assert calibration.calibration_id is not None
    assert calibration.original_gds_sha256 == original_digest
    assert calibration.rendered_gds_sha256 is not None
    assert calibration.rendered_gds_sha256 != calibration.original_gds_sha256
    assert dict(calibration.rule_counts) == {"M1.S.1": 1}
    assert len(calibration.positions) == 1
    record = tmp_path / "cal" / "calibration.json"
    assert calibration.record_path == str(record)
    assert record.is_file()
    payload = json.loads(record.read_text())
    assert payload["calibration_id"] == calibration.calibration_id
    assert payload["original_gds_sha256"] == original_digest
    assert payload["rendered_gds_sha256"] == calibration.rendered_gds_sha256
    assert payload["dependencies"]["deck"] == sha256(_DECK).hexdigest()


def _run_case(
    tmp: Path, *, golden_raw: str, original_raw: str, candidate_raw: str, golden_json: str | None = None
) -> Calibration:
    tmp.mkdir(parents=True, exist_ok=True)
    parser = ControlledParser()
    golden_text = (
        golden_json
        if golden_json is not None
        else _parse_raw_text(parser, golden_raw, tmp, "golden-src")
    )
    bench, original_digest = _bench(tmp / "bench", golden_json=golden_text)
    assets = inventory(bench, _CASE)
    profile = _profile(
        tmp,
        parser,
        original_raw=original_raw,
        candidate_raw=candidate_raw,
        original_digest=original_digest,
    )
    (tmp / "golden.lyrpt").write_text(golden_raw)
    return calibrate_case(
        assets, profile, RoundtripPolicy(required_rules=("M1.S.1",))
    )


def test_dac_roundtrip_shift(tmp_path: Path) -> None:
    p1 = _poly_um(4000, 4000, 8000, 8000)
    p2 = _poly_um(12000, 4000, 16000, 8000)
    golden_raw = _raw_xml([("M1.S.1", [p1, p2])])
    shifted_raw = _raw_xml([("M1.S.1", [p1, _poly_um(12400, 4000, 16400, 8000)])])

    shifted = _run_case(
        tmp_path / "shift",
        golden_raw=golden_raw,
        original_raw=golden_raw,
        candidate_raw=shifted_raw,
    )
    assert shifted.status == "MISMATCH"
    assert shifted.reason == "formal DRC mismatch"
    assert shifted.calibration_id is None
    assert shifted.record_path is None
    assert any("positions differ" in item for item in shifted.differences)
    assert not (tmp_path / "shift" / "cal" / "calibration.json").exists()

    extra_rule = _raw_xml(
        [("M1.S.1", [p1, p2]), ("M2.S.9", [_poly_um(20000, 4000, 24000, 8000)])]
    )
    unmapped = _run_case(
        tmp_path / "unmapped",
        golden_raw=golden_raw,
        original_raw=golden_raw,
        candidate_raw=extra_rule,
    )
    assert unmapped.status == "MISMATCH"
    assert unmapped.calibration_id is None
    assert any("rules differ" in item for item in unmapped.differences)
    assert not (tmp_path / "unmapped" / "cal" / "calibration.json").exists()

    broken_golden = json.dumps(
        {
            "case_name": "Block2",
            "design_type": "block",
            "total_violations": 1,
            "total_rules_violated": 1,
            "rules": {
                "M1.S.1": {
                    "violation_count": 1,
                    "description": "",
                    "violations": [
                        {"type": "polygon", "vertices": [[0, 0], [0, 1], [1, 1], [1, 0]]}
                    ],
                }
            },
        }
    )
    no_key = _run_case(
        tmp_path / "no-key",
        golden_raw=golden_raw,
        original_raw=golden_raw,
        candidate_raw=golden_raw,
        golden_json=broken_golden,
    )
    assert no_key.status == "MISMATCH"
    assert "cannot map" in no_key.reason
    assert not (tmp_path / "no-key" / "cal" / "calibration.json").exists()


def test_dac_roundtrip_structure_extras(tmp_path: Path) -> None:
    parser = ControlledParser()
    raw = _raw_xml([("M1.S.1", [_poly_um(4000, 4000, 8000, 8000)])])
    golden_json = _parse_raw_text(parser, raw, tmp_path, "golden-source")

    for name, extra in (
        ("path", {"extra_path": True}),
        ("mirror", {"mirror": True}),
    ):
        case_dir = tmp_path / name
        case_dir.mkdir()
        bench, original_digest = _bench(
            case_dir / "bench", golden_json=golden_json, **extra
        )
        assets = inventory(bench, _CASE)
        profile = _profile(
            case_dir,
            parser,
            original_raw=raw,
            candidate_raw=raw,
            original_digest=original_digest,
        )
        (case_dir / "golden.lyrpt").write_text(raw)
        calibration = calibrate_case(
            assets, profile, RoundtripPolicy(required_rules=("M1.S.1",))
        )
        assert calibration.status == "MISMATCH", name
        assert calibration.calibration_id is None
        assert any(
            "shapes differ" in item or "instances differ" in item
            for item in calibration.differences
        ), (name, calibration.differences)
        assert not (case_dir / "cal" / "calibration.json").exists()
